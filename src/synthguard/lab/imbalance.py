"""Class balance of a classification target, and an opt-in balancing helper.

`balance_training` (SMOTE or random oversampling) is used only when the user opts in. Privacy
note: SMOTE rows are interpolations between real minority rows, and oversampling repeats real
rows, so a generator fitted on balanced data sits closer to those few real people. The privacy
gate still audits the result against the real (unbalanced) training rows.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

IMBALANCE_THRESHOLD = 0.20  # minority class share below which the target is flagged
MAX_CLASSES = 20  # above this the column is not treated as a classification target


def class_balance(df: pd.DataFrame, target: str) -> dict[str, Any]:
    """Class counts and shares for `target`; flags a minority share below 20 %.

    Returns {"applicable": False, ...} for numeric targets with many values (regression)."""
    if target not in df.columns:
        raise ValueError("The selected target column is not in the table.")
    y = df[target].dropna()
    n_classes = int(y.nunique())
    if n_classes < 2 or (pd.api.types.is_numeric_dtype(y) and n_classes > MAX_CLASSES):
        return {"target": target, "applicable": False, "classes": [], "imbalanced": False}
    counts = y.astype(str).value_counts()
    shares = counts / counts.sum()
    minority = str(shares.idxmin())
    return {
        "target": target,
        "applicable": n_classes <= MAX_CLASSES,
        "classes": [
            {"label": str(k), "count": int(counts[k]), "share": round(float(shares[k]), 6)}
            for k in counts.index
        ],
        "minority_label": minority,
        "minority_share": round(float(shares.min()), 6),
        "majority_share": round(float(shares.max()), 6),
        "imbalanced": bool(shares.min() < IMBALANCE_THRESHOLD),
        "threshold": IMBALANCE_THRESHOLD,
    }


BALANCE_METHODS = ("smote", "oversample")
SMOTE_NEIGHBOURS = 5


def _is_number(s: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)


def _filled(df: pd.DataFrame) -> pd.DataFrame:
    """Missing values filled (median / "Unknown") so rows can be compared and interpolated."""
    out = df.copy()
    for c in out.columns:
        if _is_number(out[c]):
            out[c] = out[c].fillna(out[c].median())
        else:
            out[c] = out[c].where(out[c].notna(), "Unknown").astype(str)
    return out


def _smote_rows(group: pd.DataFrame, n_new: int, rng: np.random.Generator, k: int) -> pd.DataFrame:
    """n_new SMOTE rows: numeric = random point on the segment to one of the k nearest
    same-class neighbours; categorical = the base row's or the neighbour's value at random."""
    num = [c for c in group.columns if _is_number(group[c])]
    cat = [c for c in group.columns if c not in num]
    parts = []
    if num:
        parts.append(("num", MinMaxScaler(), num))
    if cat:
        parts.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat))
    x = ColumnTransformer(parts).fit_transform(group)
    k_eff = min(k, len(group) - 1)
    neigh = NearestNeighbors(n_neighbors=k_eff + 1).fit(x).kneighbors(x)[1][:, 1:]
    base = rng.integers(0, len(group), n_new)
    other = neigh[base, rng.integers(0, k_eff, n_new)]
    gap = rng.random(n_new)
    a, b = group.iloc[base].reset_index(drop=True), group.iloc[other].reset_index(drop=True)
    new = a.copy()
    for c in num:
        vals = a[c].to_numpy("float64") + gap * (
            b[c].to_numpy("float64") - a[c].to_numpy("float64")
        )
        is_int = pd.api.types.is_integer_dtype(group[c]) or bool(np.allclose(group[c] % 1, 0))
        new[c] = np.rint(vals).astype(group[c].dtype) if is_int else vals
    pick_b = rng.random((n_new, len(cat))) < 0.5
    for j, c in enumerate(cat):
        new[c] = np.where(pick_b[:, j], b[c].to_numpy(), a[c].to_numpy())
    return new


def balance_training(
    df: pd.DataFrame,
    target: str,
    method: str = "smote",
    seed: int = 0,
    k: int = SMOTE_NEIGHBOURS,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Upsample every minority class of `target` to the majority count.

    method="smote" interpolates (falls back to oversampling for classes with < 2 rows);
    "oversample" repeats random rows. Returns (balanced copy, summary of rows added)."""
    if method not in BALANCE_METHODS:
        raise ValueError(f"Unknown balancing method. Choose from {list(BALANCE_METHODS)}.")
    info = class_balance(df, target)
    if not info["applicable"]:
        raise ValueError("Balancing needs a classification target.")
    rng = np.random.default_rng(seed)
    data = _filled(df.dropna(subset=[target]))
    labels = data[target].astype(str)
    majority = int(labels.value_counts().max())
    added: dict[str, int] = {}
    frames = [data]
    for label, count in labels.value_counts().items():
        n_new = majority - int(count)
        if n_new <= 0:
            continue
        group = data[labels == label].reset_index(drop=True)
        if method == "smote" and len(group) >= 2:
            feats = group.drop(columns=[target])
            new = _smote_rows(feats, n_new, rng, k)
            new[target] = group[target].iloc[0]
            new = new[list(data.columns)]
        else:
            new = group.iloc[rng.integers(0, len(group), n_new)]
        frames.append(new)
        added[str(label)] = n_new
    out = pd.concat(frames, ignore_index=True)
    out = out.iloc[rng.permutation(len(out))].reset_index(drop=True)
    return out, {
        "method": method,
        "rows_before": int(len(data)),
        "rows_after": int(len(out)),
        "rows_added": added,
    }
