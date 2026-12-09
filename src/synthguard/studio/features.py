"""Feature engineering and selection assistant.

`suggest_features` inspects a table (optionally against a target) and returns suggestions that
are plain data: each has an `op` that `apply_features` can run. Nothing is applied until the
user accepts it. Messages never quote cell values.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from sklearn.model_selection import train_test_split

from synthguard.lab.target import task_for

HIGH_CARDINALITY = 15
SKEW_LIMIT = 1.5
REDUNDANT_CORR = 0.95
CORR_REPORT = 0.8
DOMINANT_SHARE = 0.99
ID_RATIO = 0.95
LOW_VALUE_SHARE = 0.02  # importance below 2 % of the strongest feature
MI_SAMPLE = 2000
MAX_RATIOS = 3

OPS = ("datetime_parts", "log1p", "ratio", "freq_encode", "drop")


def _is_number(s: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)


def _datetime_columns(df: pd.DataFrame) -> list[str]:
    found = []
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_datetime64_any_dtype(s):
            found.append(str(c))
        elif s.dtype == object:
            sample = s.dropna().astype(str).head(200)
            if len(sample) < 5:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                parsed = pd.to_datetime(sample, errors="coerce")
            if (
                parsed.notna().mean() >= 0.9
                and sample.str.contains(r"[-/:]", regex=True).mean() > 0.9
            ):
                found.append(str(c))
    return found


def _encoded(df: pd.DataFrame, exclude: str | None = None) -> pd.DataFrame:
    """Numeric matrix of all columns (categories -> codes, NaN -> median/-1) for scoring."""
    out = {}
    for c in df.columns:
        if c == exclude:
            continue
        s = df[c]
        if _is_number(s):
            out[c] = s.fillna(s.median() if s.notna().any() else 0.0).astype(float)
        elif pd.api.types.is_datetime64_any_dtype(s):
            out[c] = s.astype("int64").astype(float)
        else:
            out[c] = s.astype("category").cat.codes.astype(float)
    return pd.DataFrame(out)


def _importance(df: pd.DataFrame, target: str, task: str) -> dict[str, float]:
    data = df.dropna(subset=[target])
    if len(data) > MI_SAMPLE:
        data = data.sample(MI_SAMPLE, random_state=0)
    x = _encoded(data, exclude=target)
    if x.shape[1] == 0:
        return {}
    discrete = [not _is_number(data[c]) for c in x.columns]
    if task == "classification":
        y = data[target].astype(str).astype("category").cat.codes
        scores = mutual_info_classif(x, y, discrete_features=discrete, random_state=0)
    else:
        scores = mutual_info_regression(
            x, data[target].astype(float), discrete_features=discrete, random_state=0
        )
    return {str(c): float(v) for c, v in zip(x.columns, scores, strict=True)}


def _split_advice(df: pd.DataFrame, target: str | None, dt_cols: list[str]) -> dict[str, Any]:
    n = len(df)
    test_share = 0.3 if n < 1000 else 0.2
    if dt_cols:
        return {
            "strategy": "time_based",
            "test_share": test_share,
            "reason": "The table has a date column: split by time so the model is tested on "
            "later rows than it was trained on.",
        }
    task = task_for(df[target]) if target and target in df.columns else None
    if task == "classification":
        counts = df[target].astype(str).value_counts()
        if int(counts.min()) >= 2:
            return {
                "strategy": "stratified",
                "test_share": test_share,
                "reason": "Stratified split keeps each class's share the same in train and "
                "test, which matters most for rare classes.",
            }
    return {
        "strategy": "random",
        "test_share": test_share,
        "reason": f"A random {int(test_share * 100)}% hold-out is a sound default for this size.",
    }


def suggest_features(df: pd.DataFrame, target: str | None = None) -> dict[str, Any]:
    """Suggestions for new features, columns to drop, encoding/scaling and a split strategy."""
    if target is not None and target not in df.columns:
        raise ValueError("The selected target column is not in the table.")
    cols = [str(c) for c in df.columns if c != target]
    dt_cols = [c for c in _datetime_columns(df) if c != target]
    numeric = [c for c in cols if _is_number(df[c]) and c not in dt_cols]
    categorical = [c for c in cols if c not in numeric and c not in dt_cols]
    task = task_for(df[target]) if target else None

    new_features: list[dict[str, Any]] = []
    for c in dt_cols:
        new_features.append(
            {
                "op": "datetime_parts",
                "columns": [c],
                "reason": "Split the date into year, month, weekday and hour so a model can use "
                "seasonality.",
            }
        )
    for c in numeric:
        s = df[c].dropna()
        if len(s) > 10 and s.min() >= 0 and abs(float(s.skew())) > SKEW_LIMIT:
            new_features.append(
                {
                    "op": "log1p",
                    "columns": [c],
                    "reason": f"Strongly skewed (skew {float(s.skew()):.1f}); a log transform "
                    "makes it easier for linear and distance-based models.",
                }
            )
    for c in categorical:
        if int(df[c].nunique()) > HIGH_CARDINALITY:
            new_features.append(
                {
                    "op": "freq_encode",
                    "columns": [c],
                    "reason": f"{int(df[c].nunique())} distinct values: one-hot would add too "
                    "many columns, so use how often each value appears instead.",
                }
            )

    importance = _importance(df, target, task) if target and task else {}
    ranked = sorted(importance, key=importance.get, reverse=True)
    positive = [c for c in numeric if df[c].dropna().gt(0).all() and df[c].notna().sum() > 10]
    pool = [c for c in ranked if c in positive] or positive
    for i, a in enumerate(pool[: MAX_RATIOS + 1]):
        for b in pool[i + 1 : MAX_RATIOS + 1]:
            if len([f for f in new_features if f["op"] == "ratio"]) >= MAX_RATIOS:
                break
            new_features.append(
                {
                    "op": "ratio",
                    "columns": [a, b],
                    "reason": "Ratio of two influential positive columns; ratios often capture "
                    "relationships the raw columns hide.",
                }
            )

    drop: list[dict[str, Any]] = []
    for c in cols:
        s = df[c]
        n_unique = int(s.nunique(dropna=True))
        non_null = int(s.notna().sum())
        if n_unique <= 1:
            drop.append({"column": c, "reason": "constant: carries no information"})
        elif non_null and s.value_counts(dropna=True).iloc[0] / non_null >= DOMINANT_SHARE:
            drop.append({"column": c, "reason": "one value in ≥ 99% of rows"})
        elif non_null and n_unique / non_null >= ID_RATIO and (not _is_number(s) or n_unique > 50):
            drop.append({"column": c, "reason": "looks like an identifier (almost all unique)"})

    corr_pairs: list[dict[str, Any]] = []
    if len(numeric) >= 2:
        corr = df[numeric].corr().abs()
        for i, a in enumerate(numeric):
            for b in numeric[i + 1 :]:
                v = corr.loc[a, b]
                if pd.notna(v) and v >= CORR_REPORT:
                    corr_pairs.append({"a": a, "b": b, "abs_corr": round(float(v), 3)})
        corr_pairs.sort(key=lambda p: -p["abs_corr"])
        dropped = {d["column"] for d in drop}
        for p in corr_pairs:
            if p["abs_corr"] >= REDUNDANT_CORR and p["a"] not in dropped and p["b"] not in dropped:
                weaker = min((p["a"], p["b"]), key=lambda c: importance.get(c, 0.0))
                drop.append(
                    {
                        "column": weaker,
                        "reason": f"redundant: |r| = {p['abs_corr']} with another column",
                    }
                )
                dropped.add(weaker)

    selection = []
    if importance:
        top = max(importance.values()) or 1.0
        dropped = {d["column"] for d in drop}
        for c in ranked:
            share = importance[c] / top
            selection.append(
                {
                    "column": c,
                    "importance": round(importance[c], 4),
                    "relative": round(share, 3),
                    "verdict": "low value" if share < LOW_VALUE_SHARE else "keep",
                }
            )
            if share < LOW_VALUE_SHARE and c not in dropped:
                drop.append({"column": c, "reason": "almost no relationship with the target"})
                dropped.add(c)

    encoding = [
        {
            "column": c,
            "method": "one-hot" if int(df[c].nunique()) <= 10 else "frequency / ordinal",
        }
        for c in categorical
    ]
    scaling = []
    for c in numeric:
        s = df[c].dropna()
        skewed = len(s) > 10 and abs(float(s.skew())) > SKEW_LIMIT
        scaling.append(
            {"column": c, "method": "log1p then standardize" if skewed else "standardize"}
        )

    return {
        "target": target,
        "task": task,
        "datetime_columns": dt_cols,
        "new_features": new_features,
        "drop": drop,
        "selection": selection,
        "encoding": encoding,
        "scaling": scaling,
        "correlated_pairs": corr_pairs[:10],
        "split": _split_advice(df, target, dt_cols),
    }


def _unique_name(df: pd.DataFrame, name: str) -> str:
    out, i = name, 2
    while out in df.columns:
        out, i = f"{name}_{i}", i + 1
    return out


def apply_features(df: pd.DataFrame, ops: list[dict[str, Any]]) -> tuple[pd.DataFrame, list[str]]:
    """Run the accepted suggestions in order; returns (new table, plain-language change log)."""
    out = df.copy()
    log: list[str] = []
    for op in ops:
        kind = op.get("op")
        cols = [str(c) for c in op.get("columns", [])]
        if kind not in OPS:
            raise ValueError(f"Unknown operation. Choose from {list(OPS)}.")
        missing = [c for c in cols if c not in out.columns]
        if missing:
            raise ValueError("An operation refers to a column that is not in the table.")
        if kind == "datetime_parts":
            ts = pd.to_datetime(out[cols[0]], errors="coerce")
            for part in ("year", "month", "dayofweek", "hour"):
                vals = getattr(ts.dt, part)
                if part == "hour" and vals.dropna().nunique() <= 1:
                    continue
                out[_unique_name(out, f"{cols[0]}_{part}")] = vals
            out = out.drop(columns=cols)
            log.append(
                f"Split {cols[0]} into year / month / weekday / hour and removed the original."
            )
        elif kind == "log1p":
            out[_unique_name(out, f"{cols[0]}_log")] = np.log1p(out[cols[0]].clip(lower=0))
            log.append(f"Added log(1 + {cols[0]}).")
        elif kind == "ratio":
            den = out[cols[1]].replace(0, np.nan)
            out[_unique_name(out, f"{cols[0]}_per_{cols[1]}")] = out[cols[0]] / den
            log.append(f"Added {cols[0]} divided by {cols[1]}.")
        elif kind == "freq_encode":
            freq = out[cols[0]].map(out[cols[0]].value_counts(normalize=True))
            out[_unique_name(out, f"{cols[0]}_freq")] = freq.astype(float)
            log.append(f"Added how often each {cols[0]} value appears.")
        else:  # drop
            out = out.drop(columns=cols)
            log.append(f"Dropped {len(cols)} column(s): {', '.join(cols)}.")
    return out, log


def split_for(
    df: pd.DataFrame, target: str, strategy: str, test_share: float, seed: int = 0
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train/test split using the advised strategy (time_based keeps row order)."""
    if strategy == "time_based":
        cut = int(len(df) * (1 - test_share))
        return df.iloc[:cut].reset_index(drop=True), df.iloc[cut:].reset_index(drop=True)
    strat = None
    if strategy == "stratified":
        strat = df[target].astype(str)
    train, test = train_test_split(df, test_size=test_share, random_state=seed, stratify=strat)
    return train.reset_index(drop=True), test.reset_index(drop=True)
