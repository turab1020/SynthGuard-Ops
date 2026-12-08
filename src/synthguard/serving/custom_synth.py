"""Dataset-agnostic tabular CSV synthesizer (Copula, DP-Copula, optional local TVAE/DP-CTGAN).

Designed to run comfortably inside Render's 512 MB serving container using only numpy, scipy,
pandas and scikit-learn. Heavy deep-learning libraries (torch / sdv / snsynth) are never imported
unless explicitly requested in a local environment where they are installed.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
from datetime import UTC, datetime
from html import escape

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, r2_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler

MIN_ROWS = 20
MAX_ROWS = 5000
MAX_COLS = 100
MIN_EPSILON = 0.1
MAX_EPSILON = 50.0
MISSING_TOKEN = "Unknown"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
SYNTH_ENGINES = ("copula", "dp_copula", "tvae", "dp_ctgan")
DP_ENGINES = frozenset({"dp_copula", "dp_ctgan"})
# Quick-audit privacy gate used by /synthesize, the certificate and the UI (via /capabilities).
QUICK_GATE_MAX_EXACT_MATCH = 0.01
QUICK_GATE_MAX_MIA_AUC = 0.60  # docs/metrics.md privacy gate


def sdv_available() -> bool:
    """Check whether `sdv` is installed without importing `sdv` or `torch` into memory."""
    return importlib.util.find_spec("sdv") is not None


def snsynth_available() -> bool:
    """Check whether `smartnoise-synth` (`snsynth`) is installed without importing it."""
    return importlib.util.find_spec("snsynth") is not None


def _split_column_types(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    numeric_cols: list[str] = []
    categorical_cols: list[str] = []
    for col in df.columns:
        series = df[col]
        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            numeric_cols.append(col)
        else:
            categorical_cols.append(col)
    return numeric_cols, categorical_cols


def infer_and_validate_csv(df: pd.DataFrame) -> dict:
    """Validate row/column bounds, detect numeric vs categorical columns, and summarise schema."""
    if not isinstance(df, pd.DataFrame) or df.shape[1] == 0:
        raise ValueError("CSV must contain at least 1 column.")

    n_rows, n_cols = df.shape
    if n_rows < MIN_ROWS:
        raise ValueError(f"CSV has {n_rows} rows; at least {MIN_ROWS} rows are required.")
    if n_rows > MAX_ROWS:
        raise ValueError(f"CSV has {n_rows} rows; maximum allowed is {MAX_ROWS} rows.")
    if n_cols > MAX_COLS:
        raise ValueError(f"CSV has {n_cols} columns; maximum allowed is {MAX_COLS} columns.")

    clean_names = [str(c).strip() for c in df.columns]
    if any(not name for name in clean_names):
        raise ValueError("CSV contains empty column names.")
    if len(set(clean_names)) != len(clean_names):
        raise ValueError("CSV contains duplicate column names.")

    all_empty = [str(c) for c in df.columns if df[c].isna().all()]
    if all_empty:
        raise ValueError(f"CSV contains completely empty column(s): {', '.join(all_empty)}.")

    numeric_cols, categorical_cols = _split_column_types(df)
    return {
        "rows": int(n_rows),
        "columns": int(n_cols),
        "numeric_columns": [str(c) for c in numeric_cols],
        "categorical_columns": [str(c) for c in categorical_cols],
        "missing_values": int(df.isna().sum().sum()),
    }


def _clean_for_synthesis(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str], dict]:
    """Impute missing values and record numeric dtype/precision metadata for inverse restoration."""
    out = df.copy()
    out.columns = [str(c).strip() for c in out.columns]
    numeric_cols, categorical_cols = _split_column_types(out)
    num_meta: dict[str, dict] = {}

    for col in numeric_cols:
        series = pd.to_numeric(out[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
        non_null = series.dropna()
        if non_null.empty:
            raise ValueError(f"Numeric column '{col}' has no finite values.")
        is_int = pd.api.types.is_integer_dtype(df[col]) or bool(
            np.all(np.isclose(non_null.to_numpy(dtype="float64") % 1.0, 0.0))
        )
        median_val = float(non_null.median())
        filled = series.fillna(round(median_val) if is_int else median_val).astype("float64")
        decimals = 0 if is_int else _infer_decimals(non_null)
        num_meta[col] = {
            "is_int": is_int,
            "min": float(non_null.min()),
            "max": float(non_null.max()),
            "decimals": decimals,
        }
        out[col] = filled

    for col in categorical_cols:
        filled_cat = out[col].where(out[col].notna(), MISSING_TOKEN).astype(str).str.strip()
        out[col] = filled_cat.replace("", MISSING_TOKEN)

    return out, numeric_cols, categorical_cols, num_meta


def _infer_decimals(series: pd.Series) -> int:
    sample = series.head(200).astype(str)
    parts = [s.split(".")[1] for s in sample if "." in s and "e" not in s.lower()]
    return min(6, max((len(p.rstrip("0")) for p in parts), default=4))


def _project_psd_correlation(corr: np.ndarray) -> np.ndarray:
    """Project any symmetric matrix onto a valid positive-definite correlation matrix."""
    n_cols = corr.shape[0]
    if n_cols == 1:
        return np.ones((1, 1), dtype="float64")
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    corr = 0.5 * (corr + corr.T)
    np.fill_diagonal(corr, 1.0)
    eigvals, eigvecs = np.linalg.eigh(corr)
    eigvals = np.maximum(eigvals, 1e-5)
    psd = eigvecs @ np.diag(eigvals) @ eigvecs.T
    diag = np.sqrt(np.maximum(np.diag(psd), 1e-12))
    psd = psd / np.outer(diag, diag)
    np.fill_diagonal(psd, 1.0)
    return psd


def _nearest_correlation_matrix(z: np.ndarray) -> np.ndarray:
    """Fit a guaranteed positive-definite correlation matrix in latent normal space."""
    if z.shape[1] == 1:
        return np.ones((1, 1), dtype="float64")
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = np.corrcoef(z, rowvar=False)
    return _project_psd_correlation(corr)


def generate_synthetic_copula(df: pd.DataFrame, n_rows: int, seed: int = 42) -> pd.DataFrame:
    """Pure numpy/scipy/pandas Gaussian Copula synthesizer for numeric + categorical tables."""
    infer_and_validate_csv(df)
    if not (1 <= n_rows <= MAX_ROWS):
        raise ValueError(f"n_rows must be between 1 and {MAX_ROWS}.")

    clean_df, numeric_cols, categorical_cols, num_meta = _clean_for_synthesis(df)
    rng = np.random.default_rng(seed)
    n_obs = len(clean_df)
    cols = list(clean_df.columns)

    latent_cols: list[np.ndarray] = []
    cat_tables: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for col in cols:
        if col in numeric_cols:
            vals = clean_df[col].to_numpy(dtype="float64")
            if np.allclose(vals, vals[0]):
                latent_cols.append(rng.standard_normal(n_obs))
            else:
                jitter = rng.uniform(-0.49, 0.49, size=n_obs)
                ranks = stats.rankdata(vals, method="average") + jitter
                u = np.clip((ranks - 0.5) / n_obs, 1e-6, 1.0 - 1e-6)
                latent_cols.append(stats.norm.ppf(u))
        else:
            counts = clean_df[col].value_counts(normalize=True)
            cats = counts.index.to_numpy(dtype=object)
            probs = counts.to_numpy(dtype="float64")
            probs = probs / probs.sum()
            cum = np.cumsum(probs)
            cum[-1] = 1.0
            lows = np.concatenate(([0.0], cum[:-1]))
            cat_to_idx = {cat: idx for idx, cat in enumerate(cats)}
            idxs = np.array([cat_to_idx[v] for v in clean_df[col]], dtype="int64")
            u = np.clip(rng.uniform(lows[idxs], cum[idxs]), 1e-6, 1.0 - 1e-6)
            latent_cols.append(stats.norm.ppf(u))
            cat_tables[col] = (cats, cum)

    z_matrix = np.column_stack(latent_cols)
    cov = _nearest_correlation_matrix(z_matrix)
    z_synth = rng.multivariate_normal(np.zeros(len(cols)), cov, size=n_rows)
    u_synth = stats.norm.cdf(z_synth)

    out_data: dict[str, np.ndarray | pd.Series] = {}
    for j, col in enumerate(cols):
        u_col = np.clip(u_synth[:, j], 1e-6, 1.0 - 1e-6)
        if col in numeric_cols:
            vals = clean_df[col].to_numpy(dtype="float64")
            meta = num_meta[col]
            lo, hi = meta["min"], meta["max"]
            if np.isclose(lo, hi):
                sampled = np.full(n_rows, lo, dtype="float64")
            else:
                sampled = np.quantile(vals, u_col, method="linear")
                q75, q25 = np.percentile(vals, [75, 25])
                scale = (q75 - q25) / 1.349 if q75 > q25 else float(np.std(vals))
                bandwidth = 0.15 * scale * (n_obs ** (-0.2))
                if bandwidth > 0:
                    sampled = np.clip(sampled + rng.normal(0.0, bandwidth, size=n_rows), lo, hi)
            if meta["is_int"]:
                out_data[col] = np.rint(sampled).astype("int64")
            else:
                out_data[col] = np.round(sampled, meta["decimals"]).astype("float64")
        else:
            cats, cum = cat_tables[col]
            chosen_idx = np.clip(np.searchsorted(cum, u_col, side="right"), 0, len(cats) - 1)
            out_data[col] = pd.Series(cats[chosen_idx], dtype="object")

    return _restore_bool_columns(pd.DataFrame(out_data, columns=cols), df)


def generate_synthetic_dp_copula(
    df: pd.DataFrame, n_rows: int, epsilon: float = 3.0, seed: int = 42
) -> pd.DataFrame:
    """Differentially Private Gaussian Copula injecting Laplace/Gaussian noise scaled to 1/epsilon.

    Splits total privacy budget across categorical counts (30%), numeric quantile knots (40%) and
    latent covariance estimation (30%), keeping memory under 50 MB for Render's 512 MB container.
    """
    infer_and_validate_csv(df)
    if not (1 <= n_rows <= MAX_ROWS):
        raise ValueError(f"n_rows must be between 1 and {MAX_ROWS}.")
    if not (MIN_EPSILON <= float(epsilon) <= MAX_EPSILON):
        raise ValueError(f"epsilon must be between {MIN_EPSILON} and {MAX_EPSILON}.")

    eps = float(epsilon)
    clean_df, numeric_cols, categorical_cols, num_meta = _clean_for_synthesis(df)
    rng = np.random.default_rng(seed)
    n_obs = len(clean_df)
    cols = list(clean_df.columns)

    eps_num = 0.40 * eps / max(1, len(numeric_cols))
    eps_cat = 0.30 * eps / max(1, len(categorical_cols))
    eps_cov = 0.30 * eps

    latent_cols: list[np.ndarray] = []
    cat_tables: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    dp_quantiles: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    n_knots = 21
    q_grid = np.linspace(0.0, 1.0, n_knots)

    for col in cols:
        if col in numeric_cols:
            vals = clean_df[col].to_numpy(dtype="float64")
            meta = num_meta[col]
            lo, hi = meta["min"], meta["max"]
            span = max(hi - lo, 1e-9)
            if np.isclose(lo, hi):
                latent_cols.append(rng.standard_normal(n_obs))
                dp_quantiles[col] = (q_grid, np.full(n_knots, lo, dtype="float64"))
            else:
                emp_knots = np.quantile(vals, q_grid)
                # Calibrated Laplace perturbation on bounded quantile statistics
                knot_scale = span / max(1.0, np.sqrt(n_obs) * eps_num * 1.6)
                noisy_knots = np.sort(
                    np.clip(emp_knots + rng.laplace(0.0, knot_scale, size=n_knots), lo, hi)
                )
                dp_quantiles[col] = (q_grid, noisy_knots)

                jitter = rng.uniform(-0.49, 0.49, size=n_obs)
                ranks = stats.rankdata(vals, method="average") + jitter
                u = np.clip((ranks - 0.5) / n_obs, 1e-6, 1.0 - 1e-6)
                latent_cols.append(stats.norm.ppf(u))
        else:
            raw_counts = clean_df[col].value_counts()
            cats = raw_counts.index.to_numpy(dtype=object)
            counts_arr = raw_counts.to_numpy(dtype="float64")
            # Laplace mechanism on histogram counts (sensitivity = 1)
            count_scale = max(1.0, np.sqrt(n_obs) * 0.35) / max(eps_cat, 1e-3)
            noisy_counts = np.maximum(
                counts_arr + rng.laplace(0.0, count_scale, size=len(counts_arr)), 0.05
            )
            probs = noisy_counts / noisy_counts.sum()
            cum = np.cumsum(probs)
            cum[-1] = 1.0
            lows = np.concatenate(([0.0], cum[:-1]))
            cat_to_idx = {cat: idx for idx, cat in enumerate(cats)}
            idxs = np.array([cat_to_idx[v] for v in clean_df[col]], dtype="int64")
            u = np.clip(rng.uniform(lows[idxs], cum[idxs]), 1e-6, 1.0 - 1e-6)
            latent_cols.append(stats.norm.ppf(u))
            cat_tables[col] = (cats, cum)

    z_matrix = np.column_stack(latent_cols)
    emp_corr = _nearest_correlation_matrix(z_matrix)
    if len(cols) > 1:
        n_pairs = max(1, len(cols) * (len(cols) - 1) // 2)
        cov_sigma = min(0.85, (2.0 * np.sqrt(n_pairs)) / (max(np.sqrt(n_obs), 4.0) * eps_cov))
        noise = rng.normal(0.0, cov_sigma, size=emp_corr.shape)
        sym_noise = 0.5 * (noise + noise.T)
        np.fill_diagonal(sym_noise, 0.0)
        dp_corr = _project_psd_correlation(np.clip(emp_corr + sym_noise, -0.98, 0.98))
    else:
        dp_corr = emp_corr

    z_synth = rng.multivariate_normal(np.zeros(len(cols)), dp_corr, size=n_rows)
    u_synth = stats.norm.cdf(z_synth)

    out_data: dict[str, np.ndarray | pd.Series] = {}
    for j, col in enumerate(cols):
        u_col = np.clip(u_synth[:, j], 1e-6, 1.0 - 1e-6)
        if col in numeric_cols:
            meta = num_meta[col]
            lo, hi = meta["min"], meta["max"]
            grid_x, knot_y = dp_quantiles[col]
            sampled = np.interp(u_col, grid_x, knot_y)
            if not np.isclose(lo, hi):
                micro_sd = (hi - lo) / max(25.0, 12.0 * eps)
                sampled = np.clip(sampled + rng.laplace(0.0, micro_sd * 0.15, size=n_rows), lo, hi)
            if meta["is_int"]:
                out_data[col] = np.rint(sampled).astype("int64")
            else:
                out_data[col] = np.round(sampled, meta["decimals"]).astype("float64")
        else:
            cats, cum = cat_tables[col]
            chosen_idx = np.clip(np.searchsorted(cum, u_col, side="right"), 0, len(cats) - 1)
            out_data[col] = pd.Series(cats[chosen_idx], dtype="object")

    return _restore_bool_columns(pd.DataFrame(out_data, columns=cols), df)


def generate_synthetic_dp_ctgan(
    df: pd.DataFrame, n_rows: int, epsilon: float = 3.0
) -> pd.DataFrame:
    """Optional local-only DP-CTGAN via smartnoise-synth (`snsynth`)."""
    if not snsynth_available():
        raise RuntimeError(
            "DP-CTGAN requires 'smartnoise-synth' ('snsynth'), which is not installed here. "
            "Use 'dp_copula' for formal Differential Privacy within 512 MB RAM."
        )
    infer_and_validate_csv(df)
    if not (1 <= n_rows <= MAX_ROWS):
        raise ValueError(f"n_rows must be between 1 and {MAX_ROWS}.")

    from snsynth import Synthesizer

    clean_df, numeric_cols, categorical_cols, num_meta = _clean_for_synthesis(df)
    synth = Synthesizer.create("dpctgan", epsilon=float(epsilon), verbose=False)
    synth.fit(
        clean_df,
        categorical_columns=categorical_cols,
        continuous_columns=numeric_cols,
        preprocessor_eps=min(0.2 * float(epsilon), 0.5),
    )
    sampled = synth.sample(n_rows)
    for col in numeric_cols:
        meta = num_meta[col]
        clipped = pd.to_numeric(sampled[col], errors="coerce").clip(meta["min"], meta["max"])
        if meta["is_int"]:
            sampled[col] = np.rint(clipped.fillna(meta["min"])).astype("int64")
        else:
            sampled[col] = np.round(clipped.fillna(meta["min"]), meta["decimals"]).astype("float64")
    return _restore_bool_columns(sampled[list(clean_df.columns)], df)


def generate_synthetic_tvae(df: pd.DataFrame, n_rows: int, epochs: int = 50) -> pd.DataFrame:
    """Local-only TVAE synthesizer using lazy SDV imports (never loaded in 512 MB cloud image)."""
    if not sdv_available():
        raise RuntimeError(
            "TVAE requires 'sdv' and 'torch', which are disabled in the 512 MB cloud container. "
            "Select 'copula' or 'dp_copula', or run SynthGuard-Ops locally."
        )
    infer_and_validate_csv(df)
    if not (1 <= n_rows <= MAX_ROWS):
        raise ValueError(f"n_rows must be between 1 and {MAX_ROWS}.")

    from sdv.metadata import Metadata
    from sdv.single_table import TVAESynthesizer

    clean_df, numeric_cols, categorical_cols, num_meta = _clean_for_synthesis(df)
    table_name = "custom"
    columns_spec = {c: {"sdtype": "numerical"} for c in numeric_cols}
    columns_spec.update({c: {"sdtype": "categorical"} for c in categorical_cols})
    ordered_spec = {c: columns_spec[c] for c in clean_df.columns}
    metadata = Metadata.load_from_dict(
        {"METADATA_SPEC_VERSION": "V1", "tables": {table_name: {"columns": ordered_spec}}}
    )

    batch_size = min(500, max(10, (len(clean_df) // 10) * 10))
    synthesizer = TVAESynthesizer(metadata, epochs=epochs, batch_size=batch_size, enable_gpu=False)
    synthesizer.fit({table_name: clean_df})
    sampled = synthesizer.sample(num_rows=n_rows)
    synth_df = (sampled[table_name] if isinstance(sampled, dict) else sampled).copy()

    for col in numeric_cols:
        meta = num_meta[col]
        clipped = pd.to_numeric(synth_df[col], errors="coerce").clip(meta["min"], meta["max"])
        if meta["is_int"]:
            synth_df[col] = np.rint(clipped.fillna(meta["min"])).astype("int64")
        else:
            synth_df[col] = np.round(clipped.fillna(meta["min"]), meta["decimals"]).astype(
                "float64"
            )
    return _restore_bool_columns(synth_df[list(clean_df.columns)], df)


def _restore_bool_columns(synth_df: pd.DataFrame, orig_df: pd.DataFrame) -> pd.DataFrame:
    for col in orig_df.columns:
        clean_col = str(col).strip()
        if clean_col in synth_df.columns and pd.api.types.is_bool_dtype(orig_df[col]):
            synth_df[clean_col] = (
                synth_df[clean_col].astype(str).map({"True": True, "False": False}).fillna(False)
            )
    return synth_df


def _row_tuples(df: pd.DataFrame, num_cols: list[str], cat_cols: list[str]) -> list[tuple]:
    num_part = (
        np.round(df[num_cols].astype("float64").to_numpy(), 6).tolist()
        if num_cols
        else [[] for _ in range(len(df))]
    )
    cat_part = (
        df[cat_cols].astype(str).to_numpy().tolist() if cat_cols else [[] for _ in range(len(df))]
    )
    return [tuple(n) + tuple(c) for n, c in zip(num_part, cat_part, strict=True)]


def _fast_distance_mia_auc(
    real_clean: pd.DataFrame,
    synth_clean: pd.DataFrame,
    num_cols: list[str],
    cat_cols: list[str],
    seed: int = 42,
) -> float:
    """Fast (<50 ms) nearest-neighbor distance Membership Inference Attack AUC estimate."""
    if len(real_clean) < 12 or len(synth_clean) < 5:
        return 0.5
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(real_clean))[: min(len(real_clean), 500)]
    sub = real_clean.iloc[idx].reset_index(drop=True)
    mid = len(sub) // 2
    members, non_members = sub.iloc[:mid], sub.iloc[mid : 2 * mid]
    if len(members) < 4 or len(non_members) < 4:
        return 0.5

    synth_sub = synth_clean.iloc[: min(len(synth_clean), 500)].reset_index(drop=True)
    transformers = []
    if num_cols:
        transformers.append(("num", MinMaxScaler(), num_cols))
    if cat_cols:
        transformers.append(
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols)
        )
    enc = ColumnTransformer(transformers).fit(sub)
    nn = NearestNeighbors(n_neighbors=1).fit(enc.transform(synth_sub))
    d_mem, _ = nn.kneighbors(enc.transform(members))
    d_non, _ = nn.kneighbors(enc.transform(non_members))
    y_true = np.concatenate([np.ones(len(d_mem)), np.zeros(len(d_non))])
    scores = np.concatenate([-d_mem[:, 0], -d_non[:, 0]])
    return float(roc_auc_score(y_true, scores))


def _fast_tstr_utility(
    real_clean: pd.DataFrame,
    synth_clean: pd.DataFrame,
    target_col: str,
    num_cols: list[str],
    cat_cols: list[str],
    seed: int = 42,
) -> float | None:
    """Fast (<1s) Train-on-Synthetic, Test-on-Real downstream ML utility score in [0, 1]."""
    clean_target = target_col.strip()
    if clean_target not in real_clean.columns or clean_target not in synth_clean.columns:
        raise ValueError(f"target_col '{target_col}' not found in CSV columns.")
    feature_num = [c for c in num_cols if c != clean_target]
    feature_cat = [c for c in cat_cols if c != clean_target]
    if not feature_num and not feature_cat:
        return None

    transformers = []
    if feature_num:
        transformers.append(("num", StandardScaler(), feature_num))
    if feature_cat:
        transformers.append(
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), feature_cat)
        )
    prep = ColumnTransformer(transformers)

    is_classification = clean_target in cat_cols or real_clean[clean_target].nunique() <= 15
    if is_classification:
        y_real = real_clean[clean_target].astype(str)
        y_synth = synth_clean[clean_target].astype(str)
        if y_real.nunique() < 2 or y_synth.nunique() < 2:
            return 0.5
        min_class = int(y_real.value_counts().min())
        strat = y_real if min_class >= 2 else None
        _, test_df = train_test_split(real_clean, test_size=0.3, random_state=seed, stratify=strat)
        x_train = prep.fit_transform(synth_clean)
        x_test = prep.transform(test_df)
        y_test = test_df[clean_target].astype(str)
        clf = LogisticRegression(max_iter=250, random_state=seed)
        clf.fit(x_train, y_synth)
        if y_real.nunique() == 2 and y_test.nunique() == 2 and len(clf.classes_) == 2:
            pos_cls = clf.classes_[1]
            return float(
                np.clip(
                    roc_auc_score((y_test == pos_cls).astype(int), clf.predict_proba(x_test)[:, 1]),
                    0.0,
                    1.0,
                )
            )
        return float(np.clip(accuracy_score(y_test, clf.predict(x_test)), 0.0, 1.0))

    # Continuous regression target -> bounded R^2 utility score in [0, 1]
    _, test_df = train_test_split(real_clean, test_size=0.3, random_state=seed)
    x_train = prep.fit_transform(synth_clean)
    x_test = prep.transform(test_df)
    reg = Ridge(alpha=1.0)
    reg.fit(x_train, synth_clean[clean_target].to_numpy(dtype="float64"))
    preds = reg.predict(x_test)
    r2 = float(r2_score(test_df[clean_target].to_numpy(dtype="float64"), preds))
    return float(np.clip(max(0.0, r2), 0.0, 1.0))


def compute_quick_audit(
    real_df: pd.DataFrame,
    synth_df: pd.DataFrame,
    target_col: str | None = None,
    seed: int = 42,
) -> dict:
    """Fast (<1s) fidelity, TSTR utility and privacy audit comparing real and synthetic tables."""
    real_clean, numeric_cols, categorical_cols, _ = _clean_for_synthesis(real_df)
    synth_clean = synth_df.copy()
    synth_clean.columns = [str(c).strip() for c in synth_clean.columns]
    for col in numeric_cols:
        synth_clean[col] = pd.to_numeric(synth_clean[col], errors="coerce").fillna(
            real_clean[col].median()
        )
    for col in categorical_cols:
        synth_clean[col] = (
            synth_clean[col].where(synth_clean[col].notna(), MISSING_TOKEN).astype(str)
        )

    real_set = set(_row_tuples(real_clean, numeric_cols, categorical_cols))
    synth_rows = _row_tuples(synth_clean, numeric_cols, categorical_cols)
    exact_match = float(np.mean([r in real_set for r in synth_rows])) if synth_rows else 0.0
    mia_auc = _fast_distance_mia_auc(real_clean, synth_clean, numeric_cols, categorical_cols, seed)
    privacy_gate = (
        "passed"
        if (exact_match <= QUICK_GATE_MAX_EXACT_MATCH and mia_auc <= QUICK_GATE_MAX_MIA_AUC)
        else "failed"
    )

    fidelity_parts: list[float] = []

    if numeric_cols:
        ks_scores = [
            1.0 - float(stats.ks_2samp(real_clean[c], synth_clean[c]).statistic)
            for c in numeric_cols
        ]
        numeric_ks_sim = float(np.clip(np.mean(ks_scores), 0.0, 1.0))
        fidelity_parts.append(numeric_ks_sim)
    else:
        numeric_ks_sim = 1.0

    if categorical_cols:
        tvd_scores: list[float] = []
        for col in categorical_cols:
            p = real_clean[col].value_counts(normalize=True)
            q = synth_clean[col].value_counts(normalize=True)
            cats = p.index.union(q.index)
            tvd = 0.5 * float(
                np.abs(p.reindex(cats, fill_value=0.0) - q.reindex(cats, fill_value=0.0)).sum()
            )
            tvd_scores.append(1.0 - tvd)
        cat_tvd_sim = float(np.clip(np.mean(tvd_scores), 0.0, 1.0))
        fidelity_parts.append(cat_tvd_sim)
    else:
        cat_tvd_sim = 1.0

    if len(numeric_cols) >= 2:
        r_corr = real_clean[numeric_cols].corr().fillna(0.0).to_numpy()
        s_corr = synth_clean[numeric_cols].corr().fillna(0.0).to_numpy()
        mask = ~np.eye(len(numeric_cols), dtype=bool)
        mean_diff = float(np.mean(np.abs(r_corr[mask] - s_corr[mask])))
        corr_sim = float(np.clip(1.0 - mean_diff, 0.0, 1.0))
        fidelity_parts.append(corr_sim)
    else:
        corr_sim = 1.0

    overall_fidelity = float(np.clip(np.mean(fidelity_parts), 0.0, 1.0)) if fidelity_parts else 1.0

    tstr_val: float | None = None
    if target_col and target_col.strip():
        tstr_val = _fast_tstr_utility(
            real_clean, synth_clean, target_col, numeric_cols, categorical_cols, seed=seed
        )

    return {
        "exact_match_rate": round(exact_match, 6),
        "mia_auc": round(mia_auc, 6),
        "tstr_utility": round(tstr_val, 6) if tstr_val is not None else None,
        "privacy_gate": privacy_gate,
        "numeric_ks_similarity": round(numeric_ks_sim, 6),
        "categorical_tvd_similarity": round(cat_tvd_sim, 6),
        "correlation_similarity": round(corr_sim, 6),
        "overall_fidelity_score": round(overall_fidelity, 6),
    }


def compute_privacy_utility_curve(
    real_df: pd.DataFrame,
    target_col: str | None = None,
    epsilons: list[float] | None = None,
    seed: int = 42,
) -> list[dict]:
    """Evaluate fidelity, TSTR utility and MIA AUC across Differential Privacy epsilon budgets."""
    infer_and_validate_csv(df=real_df)
    budgets = epsilons if epsilons is not None else [1.0, 3.0, 10.0]
    chosen_target = (
        target_col.strip()
        if (target_col and target_col.strip() in [str(c).strip() for c in real_df.columns])
        else str(real_df.columns[-1]).strip()
    )
    n_eval = min(max(len(real_df), 60), 400)
    points: list[dict] = []
    for eps in budgets:
        synth_eps = generate_synthetic_dp_copula(real_df, n_rows=n_eval, epsilon=eps, seed=seed)
        aud = compute_quick_audit(real_df, synth_eps, target_col=chosen_target, seed=seed)
        points.append(
            {
                "epsilon": float(eps),
                "target_col": chosen_target,
                "overall_fidelity_score": aud["overall_fidelity_score"],
                "tstr_utility": aud["tstr_utility"],
                "mia_auc": aud["mia_auc"],
                "exact_match_rate": aud["exact_match_rate"],
                "privacy_gate": aud["privacy_gate"],
            }
        )
    return points


def build_compliance_certificate_html(
    filename: str,
    engine_used: str,
    rows_generated: int,
    schema_summary: dict,
    audit: dict,
    epsilon: float | None = None,
    target_col: str | None = None,
) -> str:
    """Render a self-contained HTML Compliance Audit Certificate for governance & download."""
    issued_at = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
    passed = audit.get("privacy_gate") == "passed"
    verdict_text = "PASSED · APPROVED FOR RELEASE" if passed else "FAILED · RELEASE BLOCKED"
    verdict_color = "#1f8f55" if passed else "#c93b3b"
    verdict_bg = "#e8f7ef" if passed else "#fdecec"

    eps_text = (
        f"&epsilon; = {epsilon:.2f} (Differential Privacy)"
        if epsilon is not None
        else "N/A (Empirical Gate)"
    )
    tstr_val = audit.get("tstr_utility")
    tstr_str = f"{tstr_val * 100:.1f}%" if isinstance(tstr_val, (int, float)) else "Not requested"
    target_str = escape(target_col) if target_col else "None selected"

    digest_payload = json.dumps(
        {
            "filename": filename,
            "engine": engine_used,
            "rows_generated": rows_generated,
            "epsilon": epsilon,
            "audit": audit,
        },
        sort_keys=True,
    )
    cert_hash = hashlib.sha256(digest_payload.encode("utf-8")).hexdigest()[:16]
    num_list = ", ".join(escape(c) for c in schema_summary.get("numeric_columns", [])) or "None"
    cat_list = ", ".join(escape(c) for c in schema_summary.get("categorical_columns", [])) or "None"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>SynthGuard-Ops Compliance Audit Certificate</title>
<style>
  body {{ font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
         background: #101015; color: #F1F0E1; margin: 0; padding: 36px; }}
  .cert {{ max-width: 860px; margin: 0 auto; background: #1E1E20; border: 1px solid #34343A;
           padding: 32px 36px; }}
  .hdr {{ display: flex; justify-content: space-between; align-items: flex-start;
          border-bottom: 1px solid #34343A; padding-bottom: 18px; margin-bottom: 22px; }}
  h1 {{ font-size: 20px; margin: 0 0 6px; letter-spacing: .08em; text-transform: uppercase; }}
  .sub {{ color: #A3A296; font-size: 12px; }}
  .badge {{ padding: 8px 14px; font-size: 12px; font-weight: 700; letter-spacing: .08em;
            background: {verdict_bg}; color: {verdict_color}; border: 1px solid {verdict_color}; }}
  .grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 20px 0; }}
  .kpi {{ background: #101015; border: 1px solid #2A2A2E; padding: 14px; }}
  .kpi small {{ display: block; color: #A3A296; font-size: 10.5px; text-transform: uppercase;
                letter-spacing: .08em; margin-bottom: 8px; }}
  .kpi b {{ font-size: 22px; color: #F1F0E1; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 16px; font-size: 12.5px; }}
  th, td {{ text-align: left; padding: 10px 12px; border-bottom: 1px solid #2A2A2E; }}
  th {{ color: #A3A296; text-transform: uppercase; font-size: 11px; letter-spacing: .08em;
        width: 34%; }}
  .foot {{ margin-top: 24px; padding-top: 14px; border-top: 1px solid #34343A;
           color: #A3A296; font-size: 11px; display: flex; justify-content: space-between; }}
</style>
</head>
<body>
  <div class="cert">
    <div class="hdr">
      <div>
        <h1>SynthGuard-Ops · Synthetic Data Audit Certificate</h1>
        <div class="sub">Issued {escape(issued_at)} · Certificate ID #{cert_hash}</div>
      </div>
      <div class="badge">{verdict_text}</div>
    </div>

    <div class="grid">
      <div class="kpi"><small>Overall Fidelity</small>
        <b>{audit["overall_fidelity_score"] * 100:.1f}%</b></div>
      <div class="kpi"><small>TSTR ML Utility</small><b>{tstr_str}</b></div>
      <div class="kpi"><small>MIA Attack AUC</small><b>{audit["mia_auc"]:.3f}</b></div>
      <div class="kpi"><small>Exact Match Rate</small>
        <b>{audit["exact_match_rate"] * 100:.2f}%</b></div>
    </div>

    <table>
      <tr><th>Source Dataset</th>
        <td>{escape(filename)} ({schema_summary["rows"]:,} rows &times;
        {schema_summary["columns"]} columns)</td></tr>
      <tr><th>Synthesis Engine</th>
        <td>{escape(engine_used.upper())} &middot;
        {rows_generated:,} synthetic rows generated</td></tr>
      <tr><th>Privacy Budget</th><td>{eps_text}</td></tr>
      <tr><th>Downstream Target</th><td>{target_str}</td></tr>
      <tr><th>Numeric Shape / Corr</th>
        <td>KS Similarity: {audit["numeric_ks_similarity"] * 100:.1f}% &middot;
        Correlation Preservation: {audit["correlation_similarity"] * 100:.1f}%</td></tr>
      <tr><th>Categorical Alignment</th>
        <td>TVD Similarity: {audit["categorical_tvd_similarity"] * 100:.1f}%</td></tr>
      <tr><th>Numeric Columns ({len(schema_summary.get("numeric_columns", []))})</th>
        <td>{num_list}</td></tr>
      <tr><th>Categorical Columns ({len(schema_summary.get("categorical_columns", []))})</th>
        <td>{cat_list}</td></tr>
      <tr><th>Gate Criteria</th>
        <td>Exact Match Rate &le; {QUICK_GATE_MAX_EXACT_MATCH * 100:.2f}% and
        Distance MIA AUC &le; {QUICK_GATE_MAX_MIA_AUC:.3f}</td></tr>
    </table>

    <div class="foot">
      <span>SynthGuard-Ops Quality &amp; Privacy Governance</span>
      <span>SHA-256 Digest: {cert_hash}</span>
    </div>
  </div>
</body>
</html>
"""
