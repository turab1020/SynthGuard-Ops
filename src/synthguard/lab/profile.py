"""Per-column profile of an uploaded table: type, missingness, uniqueness, stats and flags."""

from __future__ import annotations

import re
import warnings
from typing import Any

import numpy as np
import pandas as pd

# Column kinds, in the order they are tested.
CONSTANT, IDENTIFIER, BOOLEAN, DATETIME, NUMERIC, CATEGORICAL = (
    "constant",
    "identifier",
    "boolean",
    "datetime",
    "numeric",
    "categorical",
)
ID_UNIQUE_RATIO = 0.95  # unique share above which a non-float column looks like an identifier
ID_MIN_ROWS = 20  # below this, uniqueness says nothing
HIGH_CARDINALITY = 50  # categorical columns with more levels than this are flagged
DATETIME_PARSE_SHARE = 0.9  # share of sampled text values that must parse as dates
DATETIME_SAMPLE = 200
RARE_LEVEL_ROWS = 5  # a category with fewer rows than this is "rare"
TOP_VALUES = 5
BOOL_TOKENS = {"true", "false", "yes", "no", "y", "n", "t", "f", "0", "1"}
ID_NAME_TOKENS = {"id", "uuid", "guid", "key", "code", "number", "no", "num"}


def _is_float_column(s: pd.Series) -> bool:
    """True for float columns that hold non-integer values (prices, ratios), not ints with NaNs."""
    if not pd.api.types.is_float_dtype(s):
        return False
    v = s.dropna()
    return bool(len(v)) and not np.allclose(v, np.round(v))


def _name_tokens(name: str) -> set[str]:
    """Lower-case word tokens of a column name: "customerID" -> {"customer", "id"}."""
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", str(name))
    return {t for t in "".join(ch if ch.isalnum() else " " for ch in spaced).lower().split() if t}


def _looks_identifier(s: pd.Series, n_rows: int) -> bool:
    """Unique-per-row keys. Text: unique ratio > 0.95. Integers: also an id-like name or a
    near-consecutive range, so unique measurements (e.g. incomes) are not mistaken for keys."""
    v = s.dropna()
    if n_rows < ID_MIN_ROWS or v.nunique() / max(len(v), 1) <= ID_UNIQUE_RATIO:
        return False
    if _is_float_column(s):
        return False
    if not pd.api.types.is_numeric_dtype(s):
        return True
    if _name_tokens(str(s.name)) & ID_NAME_TOKENS:
        return True
    span = float(v.max()) - float(v.min()) + 1
    return span <= 1.5 * v.nunique()


def _looks_boolean(s: pd.Series) -> bool:
    if pd.api.types.is_bool_dtype(s):
        return True
    v = s.dropna()
    if v.nunique() != 2:
        return False
    tokens = {str(x).strip().lower() for x in v.unique()}
    return tokens <= BOOL_TOKENS


def _looks_datetime(s: pd.Series) -> bool:
    if pd.api.types.is_datetime64_any_dtype(s):
        return True
    if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
        return False
    sample = s.dropna().astype(str).str.strip()
    sample = sample[sample != ""].head(DATETIME_SAMPLE)
    if sample.empty or not sample.str.contains(r"\d[-/.:]\d", regex=True).all():
        return False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
    return float(parsed.notna().mean()) >= DATETIME_PARSE_SHARE


def column_kind(s: pd.Series, n_rows: int) -> str:
    """Classify one column as constant, identifier, boolean, datetime, numeric or categorical."""
    v = s.dropna()
    n_unique = int(v.nunique())
    if n_unique <= 1:
        return CONSTANT
    if _looks_boolean(s):
        return BOOLEAN
    if _looks_datetime(s):
        return DATETIME
    if _looks_identifier(s, n_rows):
        return IDENTIFIER
    if pd.api.types.is_numeric_dtype(s):
        return NUMERIC
    return CATEGORICAL


def iqr_bounds(v: pd.Series) -> tuple[float, float]:
    """Tukey fences: [Q1 - 1.5 IQR, Q3 + 1.5 IQR]."""
    q1, q3 = float(v.quantile(0.25)), float(v.quantile(0.75))
    iqr = q3 - q1
    return q1 - 1.5 * iqr, q3 + 1.5 * iqr


def _plain(x: Any) -> Any:
    """numpy scalars -> Python scalars so the profile is JSON-serialisable."""
    if isinstance(x, np.generic):
        return x.item()
    return x


def _numeric_stats(s: pd.Series) -> dict[str, Any]:
    v = pd.to_numeric(s, errors="coerce").dropna()
    if v.empty:
        return {}
    lo, hi = iqr_bounds(v)
    outliers = int(((v < lo) | (v > hi)).sum()) if hi > lo else 0
    skew = float(v.skew()) if len(v) > 2 else 0.0
    return {
        "min": _plain(v.min()),
        "max": _plain(v.max()),
        "mean": round(float(v.mean()), 6),
        "std": round(float(v.std(ddof=0)), 6),
        "skew": round(skew if np.isfinite(skew) else 0.0, 6),
        "outliers": outliers,
        "outlier_bounds": [round(lo, 6), round(hi, 6)],
    }


def _category_stats(s: pd.Series) -> dict[str, Any]:
    counts = s.dropna().astype(str).value_counts()
    rare = int((counts < RARE_LEVEL_ROWS).sum())
    stripped = s.dropna().astype(str).str.strip().str.lower()
    inconsistent = int(s.dropna().astype(str).nunique() - stripped.nunique())
    return {
        "top_values": [{"value": k, "count": int(c)} for k, c in counts.head(TOP_VALUES).items()],
        "rare_levels": rare,
        "inconsistent_levels": inconsistent,
    }


def profile_column(s: pd.Series, n_rows: int) -> dict[str, Any]:
    """Profile one column: kind, missing share, unique count, stats and data-quality flags."""
    kind = column_kind(s, n_rows)
    missing = int(s.isna().sum())
    n_unique = int(s.nunique(dropna=True))
    info: dict[str, Any] = {
        "name": str(s.name),
        "kind": kind,
        "dtype": str(s.dtype),
        "missing": missing,
        "missing_pct": round(100.0 * missing / max(n_rows, 1), 3),
        "unique": n_unique,
        "unique_ratio": round(n_unique / max(n_rows - missing, 1), 6),
        "flags": [],
    }
    if kind == NUMERIC:
        info.update(_numeric_stats(s))
        if info.get("outliers"):
            info["flags"].append("outliers")
    elif kind in {CATEGORICAL, BOOLEAN}:
        info.update(_category_stats(s))
        if kind == CATEGORICAL and n_unique > HIGH_CARDINALITY:
            info["flags"].append("high_cardinality")
        if info["rare_levels"]:
            info["flags"].append("rare_levels")
        if info["inconsistent_levels"]:
            info["flags"].append("inconsistent_levels")
    elif kind == DATETIME:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            parsed = pd.to_datetime(s, errors="coerce", format="mixed")
        if parsed.notna().any():
            info["min"] = parsed.min().isoformat()
            info["max"] = parsed.max().isoformat()
    if missing:
        info["flags"].append("missing")
    if kind in {CONSTANT, IDENTIFIER}:
        info["flags"].append(kind)
    return info


def profile_dataframe(df: pd.DataFrame) -> dict[str, Any]:
    """Profile a whole table: shape, duplicate rows, missing cells and one entry per column."""
    n_rows, n_cols = df.shape
    columns = [profile_column(df[c], n_rows) for c in df.columns]
    missing_cells = int(df.isna().sum().sum())
    duplicates = int(df.duplicated().sum())
    kinds: dict[str, int] = {}
    for col in columns:
        kinds[col["kind"]] = kinds.get(col["kind"], 0) + 1
    return {
        "rows": int(n_rows),
        "columns": int(n_cols),
        "duplicate_rows": duplicates,
        "duplicate_pct": round(100.0 * duplicates / max(n_rows, 1), 3),
        "missing_cells": missing_cells,
        "missing_cells_pct": round(100.0 * missing_cells / max(n_rows * n_cols, 1), 3),
        "kinds": kinds,
        "column_profiles": columns,
    }
