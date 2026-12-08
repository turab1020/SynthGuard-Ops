"""Class balance of a classification target."""

from __future__ import annotations

from typing import Any

import pandas as pd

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
