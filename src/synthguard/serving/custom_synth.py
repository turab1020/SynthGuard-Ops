"""Dataset-agnostic tabular CSV synthesizer (Gaussian Copula + optional local TVAE) and quick audit.

Designed to run comfortably inside Render's 512 MB serving container using only numpy, scipy and
pandas. Heavy deep-learning libraries (torch / sdv) are never imported unless
`generate_synthetic_tvae` is explicitly called in a local environment where `sdv` is installed.
"""

from __future__ import annotations

import importlib.util

import numpy as np
import pandas as pd
from scipy import stats

MIN_ROWS = 20
MAX_ROWS = 5000
MAX_COLS = 30
MISSING_TOKEN = "Unknown"


def sdv_available() -> bool:
    """Check whether `sdv` is installed without importing `sdv` or `torch` into memory."""
    return importlib.util.find_spec("sdv") is not None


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


def _nearest_correlation_matrix(z: np.ndarray) -> np.ndarray:
    """Fit a guaranteed positive-definite correlation matrix in latent normal space."""
    n_cols = z.shape[1]
    if n_cols == 1:
        return np.ones((1, 1), dtype="float64")
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = np.corrcoef(z, rowvar=False)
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
                # Randomized tie-breaking ranks preserve joint correlations on discrete integers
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
            u = rng.uniform(lows[idxs], cum[idxs])
            u = np.clip(u, 1e-6, 1.0 - 1e-6)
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

    synth_df = pd.DataFrame(out_data, columns=cols)
    for col in df.columns:
        clean_col = str(col).strip()
        if pd.api.types.is_bool_dtype(df[col]):
            synth_df[clean_col] = (
                synth_df[clean_col].map({"True": True, "False": False}).fillna(False)
            )
    return synth_df


def generate_synthetic_tvae(df: pd.DataFrame, n_rows: int, epochs: int = 50) -> pd.DataFrame:
    """Local-only TVAE synthesizer using lazy SDV imports (never loaded in 512 MB cloud image)."""
    if not sdv_available():
        raise RuntimeError(
            "TVAE requires 'sdv' and 'torch', which are disabled in the 512 MB cloud container. "
            "Select 'copula' or run SynthGuard-Ops locally."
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
    return synth_df[list(clean_df.columns)]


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


def compute_quick_audit(real_df: pd.DataFrame, synth_df: pd.DataFrame) -> dict:
    """Fast (<1s) fidelity and empirical privacy audit comparing real and synthetic DataFrames."""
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
    privacy_gate = "passed" if exact_match <= 0.01 else "failed"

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

    return {
        "exact_match_rate": round(exact_match, 6),
        "privacy_gate": privacy_gate,
        "numeric_ks_similarity": round(numeric_ks_sim, 6),
        "categorical_tvd_similarity": round(cat_tvd_sim, 6),
        "correlation_similarity": round(corr_sim, 6),
        "overall_fidelity_score": round(overall_fidelity, 6),
    }
