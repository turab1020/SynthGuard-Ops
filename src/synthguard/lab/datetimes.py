"""Date/time columns for synthesis: encode as numbers, generate, decode back to dates.

Without this a date like "2023-04-17" is just one of ~1,400 category labels: the generator
copies labels by frequency, loses ordering and any link to other columns, and the TSTR model
one-hot encodes noise. Encoded as days (or seconds) since 1970, a date is a numeric column that
keeps its range, order and correlations, and comes back as a date in the original format.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd

from synthguard.lab.profile import DATETIME, column_kind

DAY_SECONDS = 86_400
DATE_FORMAT = "%Y-%m-%d"
DATETIME_FORMAT = "%Y-%m-%d %H:%M:%S"


def datetime_columns(df: pd.DataFrame) -> list[str]:
    """Columns the Dataset Lab profile classifies as dates or timestamps."""
    return [str(c) for c in df.columns if column_kind(df[c], len(df)) == DATETIME]


def _parse(s: pd.Series) -> pd.Series:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parsed = pd.to_datetime(s, errors="coerce", format="mixed")
    if getattr(parsed.dt, "tz", None) is not None:
        parsed = parsed.dt.tz_convert(None)
    return parsed


def encode_datetimes(df: pd.DataFrame, columns: list[str]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Replace each date column by whole days (date-only values) or seconds since 1970.

    Unparseable values become missing (the generator's imputation fills them). Returns the
    encoded copy and the metadata `decode_datetimes` needs."""
    out = df.copy()
    meta: dict[str, Any] = {}
    for col in columns:
        parsed = _parse(df[col])
        valid = parsed.dropna()
        date_only = bool(len(valid)) and bool((valid == valid.dt.normalize()).all())
        seconds = (parsed - pd.Timestamp("1970-01-01")) / pd.Timedelta(seconds=1)
        if date_only:
            out[col] = (seconds / DAY_SECONDS).round()
        else:
            out[col] = seconds.round().astype("float64")
        meta[col] = {
            "unit": "D" if date_only else "s",
            "format": DATE_FORMAT if date_only else DATETIME_FORMAT,
        }
    return out, meta


def decode_datetimes(df: pd.DataFrame, meta: dict[str, Any]) -> pd.DataFrame:
    """Turn encoded numeric columns back into date strings in their original granularity."""
    out = df.copy()
    for col, info in meta.items():
        if col not in out.columns:
            continue
        num = pd.to_numeric(out[col], errors="coerce")
        scale = DAY_SECONDS if info["unit"] == "D" else 1
        stamps = pd.Timestamp("1970-01-01") + pd.to_timedelta(np.rint(num) * scale, unit="s")
        out[col] = pd.Series(stamps, index=out.index).dt.strftime(info["format"])
    return out
