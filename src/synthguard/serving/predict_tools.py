"""Prediction conveniences for the income model: batch scoring, what-if and a counterfactual hint.

Pure functions over the serving pipeline (one-hot + XGBoost) and the exact TreeSHAP explainer.
- batch: validate each row against the /predict schema, score the valid ones in one call, and
  report bad rows by row number and column (never echoing the value).
- what-if: score a base person and a changed copy; return the probability delta and how each
  feature's SHAP contribution moved. Deterministic.
- counterfactual: greedy search over one or two changes to features a person could change
  (education, occupation, workclass, hours, capital gain) within the schema's ranges. Age, sex,
  race, country, marital status and relationship are never suggested. Illustrative, not advice.
"""

from __future__ import annotations

import io
import time
from datetime import UTC, datetime
from itertools import product
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ValidationError
from sklearn.pipeline import Pipeline

from synthguard.data.schema import CATEGORIES, MISSING_CLEAN, RANGES
from synthguard.serving.explain import FEATURES, explain

MAX_BATCH_ROWS = 1000
BATCH_REASONS = 3
COUNTERFACTUAL_BUDGET_S = 3.0
MAX_SUGGESTIONS = 3
PAIR_SEEDS = 6  # best single changes combined with every other feature's options

# Adult's education levels and their education_num (the two always change together).
EDUCATION_NUM = {
    "Preschool": 1, "1st-4th": 2, "5th-6th": 3, "7th-8th": 4, "9th": 5, "10th": 6, "11th": 7,
    "12th": 8, "HS-grad": 9, "Some-college": 10, "Assoc-voc": 11, "Assoc-acdm": 12,
    "Bachelors": 13, "Masters": 14, "Prof-school": 15, "Doctorate": 16,
}  # fmt: skip
HOURS = (20, 30, 40, 45, 50, 60)
CAPITAL_GAIN = (0, 3000, 7500, 15000)
ACTIONABLE = ("education", "occupation", "workclass", "hours_per_week", "capital_gain")
NEVER_CHANGED = ("age", "sex", "race", "native_country", "marital_status", "relationship")
COUNTERFACTUAL_NOTE = (
    "Illustrative only: these are the smallest changes that flip this model's prediction, not "
    "advice. The model learned from synthetic data and can be wrong. Age, sex, race, country, "
    "marital status and relationship are never suggested."
)


def label_of(p: float) -> str:
    return ">50K" if p >= 0.5 else "<=50K"


def _plain(v: Any) -> Any:
    return v.item() if hasattr(v, "item") else v


def probabilities(pipeline: Pipeline, x: pd.DataFrame) -> np.ndarray:
    """P(income > 50K) for every row."""
    return pipeline.predict_proba(x[FEATURES])[:, 1]


# ------------------------------------------------------------------ batch
def _row_error(err: dict[str, Any]) -> tuple[str, str]:
    """(column, message) for one pydantic error, without the offending value."""
    column = str(err["loc"][0]) if err.get("loc") else "row"
    kind = err.get("type", "")
    if kind == "literal_error":
        return column, "not an allowed category"
    if kind == "missing":
        return column, "missing value"
    if kind.startswith(("int_", "float_")) and "parsing" in kind:
        return column, "must be a whole number"
    return column, str(err.get("msg", "invalid value"))


def read_batch(raw: bytes) -> pd.DataFrame:
    """CSV bytes -> DataFrame with the 14 feature columns (extra columns are ignored)."""
    if not raw or not raw.strip():
        raise ValueError("Uploaded CSV file is empty.")
    try:
        df = pd.read_csv(io.BytesIO(raw), skipinitialspace=True)
    except Exception as exc:  # parser messages can quote file content
        raise ValueError("Could not parse the file as CSV.") from exc
    df.columns = [str(c).strip() for c in df.columns]
    missing = [f for f in FEATURES if f not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing required columns: {', '.join(missing)}.")
    if len(df) == 0:
        raise ValueError("CSV has no rows.")
    if len(df) > MAX_BATCH_ROWS:
        raise ValueError(f"CSV has {len(df)} rows; at most {MAX_BATCH_ROWS} are allowed.")
    return df[FEATURES]


def validate_rows(
    df: pd.DataFrame, schema: type[BaseModel]
) -> tuple[pd.DataFrame, list[int], list[dict[str, Any]]]:
    """(valid rows as a frame, their 1-based row numbers, errors per bad row)."""
    good, numbers, errors = [], [], []
    for i, rec in enumerate(df.to_dict(orient="records"), start=1):
        clean = {}
        for k, v in rec.items():
            if isinstance(v, float) and np.isnan(v):
                continue  # reported as "missing value"
            if isinstance(v, str):
                v = v.strip()
                v = MISSING_CLEAN if v == "?" else v
            elif isinstance(v, float) and v.is_integer():
                v = int(v)
            clean[k] = _plain(v)
        try:
            good.append(schema(**clean).model_dump())
            numbers.append(i)
        except ValidationError as exc:
            for err in exc.errors():
                column, message = _row_error(err)
                errors.append({"row": i, "column": column, "message": message})
    return pd.DataFrame(good, columns=FEATURES), numbers, errors


def batch_predict(
    pipeline: Pipeline, df: pd.DataFrame, schema: type[BaseModel], top_k: int = BATCH_REASONS
) -> dict[str, Any]:
    """Predictions, probabilities and the top-k SHAP reasons for every valid row."""
    valid, numbers, errors = validate_rows(df, schema)
    predictions = []
    if len(valid):
        for row, e in zip(numbers, explain(pipeline, valid, top_k=top_k), strict=True):
            p = e["probability"]
            predictions.append(
                {
                    "row": row,
                    "label": label_of(p),
                    "probability_gt_50k": round(p, 6),
                    "confidence": round(max(p, 1 - p), 6),
                    "reasons": [
                        {**r, "contribution": round(r["contribution"], 6)}
                        for r in e["top_features"]
                    ],
                }
            )
    return {
        "rows": int(len(df)),
        "predicted": len(predictions),
        "invalid_rows": len({e["row"] for e in errors}),
        "predictions": predictions,
        "errors": errors,
    }


def reason_text(r: dict[str, Any]) -> str:
    return f"{r['feature']} = {r['value']} ({r['contribution']:+.2f})"


def batch_csv(result: dict[str, Any]) -> str:
    """The batch result as CSV: one line per input row, errors in their own column."""
    by_row: dict[int, list[str]] = {}
    for e in result["errors"]:
        by_row.setdefault(e["row"], []).append(f"{e['column']}: {e['message']}")
    preds = {p["row"]: p for p in result["predictions"]}
    lines = []
    for row in range(1, result["rows"] + 1):
        p = preds.get(row)
        reasons = [reason_text(r) for r in p["reasons"]] if p else []
        reasons += [""] * (BATCH_REASONS - len(reasons))
        lines.append(
            {
                "row": row,
                "label": p["label"] if p else "",
                "probability_gt_50k": p["probability_gt_50k"] if p else "",
                **{f"reason_{i + 1}": reasons[i] for i in range(BATCH_REASONS)},
                "error": "; ".join(by_row.get(row, [])),
            }
        )
    return pd.DataFrame(lines).to_csv(index=False)


# ------------------------------------------------------------------ what-if
def what_if(
    pipeline: Pipeline, base: dict[str, Any], scenario: dict[str, Any], top_k: int = 5
) -> dict[str, Any]:
    """Score base and scenario (both already validated); the delta and per-feature SHAP moves."""
    x = pd.DataFrame([base, scenario])[FEATURES]
    before, after = explain(pipeline, x, top_k=top_k)
    changed = [f for f in FEATURES if base[f] != scenario[f]]
    moves = sorted(
        (
            {
                "feature": f,
                "before": round(before["all_contributions"][f], 6),
                "after": round(after["all_contributions"][f], 6),
                "delta": round(after["all_contributions"][f] - before["all_contributions"][f], 6),
            }
            for f in FEATURES
        ),
        key=lambda m: -abs(m["delta"]),
    )

    def summary(e: dict[str, Any]) -> dict[str, Any]:
        p = e["probability"]
        return {
            "label": label_of(p),
            "probability_gt_50k": p,
            "confidence": max(p, 1 - p),
            "explanation": {
                k: e[k] for k in ("base_value", "logit", "top_features", "other_features")
            },  # fmt: skip
        }

    b, a = summary(before), summary(after)
    return {
        "base": b,
        "scenario": a,
        "delta_probability": a["probability_gt_50k"] - b["probability_gt_50k"],
        "flipped": a["label"] != b["label"],
        "changed": [{"feature": f, "from": base[f], "to": scenario[f]} for f in changed],
        "contribution_moves": moves[:top_k],
    }


# ------------------------------------------------------------------ counterfactual
def candidate_changes(person: dict[str, Any]) -> list[dict[str, Any]]:
    """Single-feature edits within sane ranges, each a dict of the fields it sets."""
    out: list[dict[str, Any]] = []
    for edu, num in EDUCATION_NUM.items():
        if edu != person["education"]:
            out.append({"education": edu, "education_num": num})
    for f in ("occupation", "workclass"):
        out += [{f: v} for v in CATEGORIES[f] if v != person[f]]
    lo, hi = RANGES["hours_per_week"]
    out += [{"hours_per_week": h} for h in HOURS if lo <= h <= hi and h != person["hours_per_week"]]
    out += [{"capital_gain": g} for g in CAPITAL_GAIN if g != person["capital_gain"]]
    return out


def _cost(person: dict[str, Any], change: dict[str, Any]) -> float:
    """How big a change is: numbers by relative size, a category switch counts 0.5."""
    cost = 0.0
    for f, v in change.items():
        if f == "education_num":
            continue
        if f == "education":
            cost += abs(EDUCATION_NUM[v] - person["education_num"]) / 15
        elif f == "hours_per_week":
            cost += abs(v - person[f]) / 40
        elif f == "capital_gain":
            cost += abs(v - person[f]) / 15000
        else:
            cost += 0.5
    return cost


def _features(change: dict[str, Any]) -> set[str]:
    return {f for f in change if f != "education_num"}


def counterfactual(
    pipeline: Pipeline,
    person: dict[str, Any],
    budget_s: float = COUNTERFACTUAL_BUDGET_S,
    clock=time.perf_counter,
) -> dict[str, Any]:
    """The smallest one- or two-feature changes that flip the predicted class."""
    start = clock()
    p0 = float(probabilities(pipeline, pd.DataFrame([person]))[0])
    goal_high = p0 < 0.5  # flip towards >50K if currently <=50K
    singles = candidate_changes(person)

    def score(changes: list[dict[str, Any]]) -> np.ndarray:
        rows = pd.DataFrame([{**person, **c} for c in changes])
        return probabilities(pipeline, rows)

    def flips(p: float) -> bool:
        return (p >= 0.5) if goal_high else (p < 0.5)

    found: list[tuple[int, float, dict[str, Any], float]] = []
    p1 = score(singles) if singles else np.array([])
    found += [(1, _cost(person, c), c, float(p)) for c, p in zip(singles, p1, strict=True)
              if flips(p)]  # fmt: skip
    searched = len(singles)
    complete = True
    if len({next(iter(_features(c[2]))) for c in found}) < MAX_SUGGESTIONS and singles:
        toward = np.argsort(-p1 if goal_high else p1)[:PAIR_SEEDS]
        pairs = []
        for i, c in product(toward, singles):
            seed = singles[i]
            if _features(seed) & _features(c):
                continue
            pairs.append({**seed, **c})
        if clock() - start < budget_s:
            p2 = score(pairs) if pairs else np.array([])
            searched += len(pairs)
            found += [(2, _cost(person, c), c, float(p)) for c, p in zip(pairs, p2, strict=True)
                      if flips(p)]  # fmt: skip
        else:
            complete = False

    suggestions, seen = [], set()
    for n, _size, change, p in sorted(found, key=lambda t: (t[0], t[1])):
        key = frozenset(_features(change))
        if key in seen or any(s <= key for s in seen):
            continue  # keep the simplest change per feature set
        seen.add(key)
        suggestions.append(
            {
                "changes": [
                    {"feature": f, "from": person[f], "to": _plain(v)} for f, v in change.items()
                ],  # fmt: skip
                "probability_gt_50k": p,
                "label": label_of(p),
                "n_features": n,
            }
        )
        if len(suggestions) == MAX_SUGGESTIONS:
            break
    return {
        "current_label": label_of(p0),
        "current_probability": p0,
        "target_label": ">50K" if goal_high else "<=50K",
        "suggestions": suggestions,
        "searched": searched,
        "complete": complete,
        "seconds": round(clock() - start, 3),
        "message": None
        if suggestions
        else "No change to one or two of the changeable features flips this prediction.",
        "changeable": list(ACTIONABLE),
        "never_changed": list(NEVER_CHANGED),
        "note": COUNTERFACTUAL_NOTE,
    }


# ------------------------------------------------------------------ freshness
def freshness(
    meta: dict[str, Any],
    deployed_commit: str | None,
    model_date: str | None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Model version, training data, commits and age for the top-bar chip.

    The age comes from meta.json (`exported_at`) when the export recorded it, otherwise from
    `model_date` (the commit date of deploy/model, passed in by `make demo`); else unknown."""
    clf = meta.get("classifier", {})
    stamp, source = meta.get("exported_at"), "meta.json"
    if not stamp and model_date:
        stamp, source = model_date, "git"
    age_days = None
    if stamp:
        try:
            when = datetime.fromisoformat(str(stamp).replace("Z", "+00:00"))
            when = when if when.tzinfo else when.replace(tzinfo=UTC)
            age_days = max(0.0, ((now or datetime.now(UTC)) - when).total_seconds() / 86400)
        except ValueError:
            stamp, source = None, None
    return {
        "model_version": str(clf.get("version", "?")),
        "model_name": clf.get("name"),
        "trained_on": clf.get("trained_on"),
        "model_commit": meta.get("git_commit"),
        "deployed_commit": deployed_commit or None,
        "model_date": stamp,
        "age_days": None if age_days is None else round(age_days, 1),
        "age_source": source if stamp else None,
    }
