"""Suggest and apply cleaning actions. Nothing is applied silently: every action is listed by
suggest_cleaning() and reported in the change log returned by apply_cleaning()."""

from __future__ import annotations

from typing import Any

import pandas as pd

from synthguard.lab.profile import iqr_bounds

ACTION_TYPES = (
    "drop_column",
    "standardize_categories",
    "drop_duplicates",
    "impute",
    "clip_outliers",
)
# apply_cleaning runs actions in this order, whatever order they arrive in: dropped columns
# first, then spellings are unified (which can create new duplicates), then duplicates, then
# imputation and clipping on the remaining rows.
APPLY_ORDER = {t: i for i, t in enumerate(ACTION_TYPES)}
IMPUTE_STRATEGIES = ("median", "mode", "unknown")
UNKNOWN = "Unknown"
Action = dict[str, Any]


def _action(type_: str, column: str | None, reason: str, selected: bool, **extra: Any) -> Action:
    key = f"{type_}:{column}" if column is not None else type_
    if "strategy" in extra:
        key += f":{extra['strategy']}"
    return {
        "id": key,
        "type": type_,
        "column": column,
        "reason": reason,
        "selected": selected,
        **extra,
    }


def suggest_cleaning(
    df: pd.DataFrame, profile: dict[str, Any], pii: list[dict[str, Any]] | None = None
) -> list[Action]:
    """Recommended actions for a profiled table. `selected` marks the ones on by default
    (clipping outliers is offered but off, because outliers can be real)."""
    actions: list[Action] = []
    dropped: set[str] = set()
    for col in profile["column_profiles"]:
        if col["kind"] in {"constant", "identifier"}:
            reason = "single value" if col["kind"] == "constant" else "identifier column"
            actions.append(_action("drop_column", col["name"], reason, True))
            dropped.add(col["name"])
    for finding in pii or []:
        name = finding["column"]
        if name in dropped:
            continue
        drop = finding["recommendation"] == "drop"
        reason = f"personal data ({finding['kind'].replace('_', ' ')})"
        actions.append(_action("drop_column", name, reason, drop))
        dropped.add(name)
    if profile["duplicate_rows"]:
        actions.append(
            _action("drop_duplicates", None, f"{profile['duplicate_rows']} duplicate rows", True)
        )
    for col in profile["column_profiles"]:
        name, kind = col["name"], col["kind"]
        if name in dropped:
            continue
        if "inconsistent_levels" in col["flags"]:
            actions.append(_action("standardize_categories", name, "inconsistent spellings", True))
        if col["missing"] and kind in {"numeric", "categorical", "boolean"}:
            strategy = "median" if kind == "numeric" else "mode" if kind == "boolean" else "unknown"
            actions.append(
                _action("impute", name, f"{col['missing']} missing values", True, strategy=strategy)
            )
        if "outliers" in col["flags"]:
            actions.append(_action("clip_outliers", name, f"{col['outliers']} outliers", False))
    return actions


def validate_actions(df: pd.DataFrame, actions: list[Action]) -> list[Action]:
    """Check action types, strategies and columns. Errors name the action by position only,
    so no column name or value ends up in an error message."""
    if not isinstance(actions, list):
        raise ValueError("actions must be a JSON list.")
    columns = {str(c) for c in df.columns}
    for i, act in enumerate(actions, start=1):
        if not isinstance(act, dict) or act.get("type") not in ACTION_TYPES:
            raise ValueError(f"Action {i}: unknown type. Expected one of {list(ACTION_TYPES)}.")
        if act["type"] != "drop_duplicates":
            if str(act.get("column")) not in columns:
                raise ValueError(f"Action {i}: the column is not in the uploaded table.")
        if act["type"] == "impute" and act.get("strategy") not in IMPUTE_STRATEGIES:
            raise ValueError(f"Action {i}: strategy must be one of {list(IMPUTE_STRATEGIES)}.")
    return sorted(actions, key=lambda a: APPLY_ORDER[a["type"]])


def _standardize(s: pd.Series) -> tuple[pd.Series, int]:
    """Trim spaces and unify case variants to the most frequent spelling."""
    present = s.notna()
    stripped = s[present].astype(str).str.strip()
    canon = stripped.groupby(stripped.str.lower()).agg(lambda v: v.value_counts().index[0])
    fixed = stripped.str.lower().map(canon)
    changed = int((fixed != s[present].astype(str)).sum())
    out = s.astype(object).copy()
    out[present] = fixed
    return out, changed


def _impute(s: pd.Series, strategy: str) -> tuple[pd.Series, Any]:
    if strategy == "median":
        num = pd.to_numeric(s, errors="coerce")
        fill: Any = float(num.median())
        present = num.dropna()
        if (present == present.round()).all():  # whole numbers stay whole (no "34.0" in the CSV)
            fill = round(fill)
            return num.fillna(fill).round().astype("int64"), fill
        return num.fillna(fill), fill
    if strategy == "mode":
        fill = s.mode(dropna=True).iloc[0]
        return s.fillna(fill), fill
    return s.astype(object).where(s.notna(), UNKNOWN), UNKNOWN


def apply_cleaning(df: pd.DataFrame, actions: list[Action]) -> tuple[pd.DataFrame, list[dict]]:
    """Apply the given actions to a copy of `df`. Returns (cleaned frame, change log); each log
    entry says how many rows and cells the action touched."""
    ordered = validate_actions(df, actions)
    out = df.copy()
    log: list[dict[str, Any]] = []
    for act in ordered:
        type_, col = act["type"], act.get("column")
        rows = cells = 0
        if type_ == "drop_column":
            if col in out.columns:
                cells = int(out[col].notna().sum())
                out = out.drop(columns=[col])
            message = "Column removed."
        elif type_ == "drop_duplicates":
            before = len(out)
            out = out.drop_duplicates().reset_index(drop=True)
            rows = before - len(out)
            cells = rows * out.shape[1]
            message = f"Removed {rows} duplicate rows."
        elif col not in out.columns:
            message = "Skipped: column was removed by an earlier action."
        elif type_ == "standardize_categories":
            out[col], cells = _standardize(out[col])
            rows = cells
            message = f"Unified spelling in {cells} cells."
        elif type_ == "impute":
            missing = out[col].isna()
            rows = cells = int(missing.sum())
            out[col], _ = _impute(out[col], act["strategy"])
            message = f"Filled {cells} missing values ({act['strategy']})."
        else:  # clip_outliers
            num = pd.to_numeric(out[col], errors="coerce")
            lo, hi = iqr_bounds(num.dropna())
            outside = (num < lo) | (num > hi)
            rows = cells = int(outside.sum())
            out[col] = num.clip(lower=lo, upper=hi).where(num.notna(), out[col])
            message = f"Clipped {cells} values to the IQR fences."
        log.append(
            {
                "id": act.get("id", type_),
                "type": type_,
                "column": col,
                "rows_affected": rows,
                "cells_affected": cells,
                "message": message,
            }
        )
    return out, log
