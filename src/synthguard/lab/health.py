"""Deterministic 0-100 data health score with a per-category breakdown and an issue list.

Score = 100 - sum of penalties. Each category has a fixed maximum penalty (the weights below,
which add up to 100) reached when the problem is "severe" (the saturation point):

| category          | max | saturates at                                    |
|-------------------|-----|-------------------------------------------------|
| missing           | 25  | 20 % of all cells missing                       |
| duplicates        | 15  | 10 % of rows are exact duplicates               |
| outliers          | 15  | 5 % of numeric cells outside the IQR fences     |
| identifiers       | 15  | 2 identifier columns (7.5 each)                 |
| constants         | 10  | 2 constant columns (5 each)                     |
| rare_categories   | 10  | 4 categorical columns with rare (< 5 rows) levels |
| high_cardinality  | 10  | 2 categorical columns with > 50 levels          |

Penalties grow linearly up to the saturation point, so the score is reproducible and explainable.
"""

from __future__ import annotations

from typing import Any

WEIGHTS: dict[str, float] = {
    "missing": 25.0,
    "duplicates": 15.0,
    "outliers": 15.0,
    "identifiers": 15.0,
    "constants": 10.0,
    "rare_categories": 10.0,
    "high_cardinality": 10.0,
}
SATURATION: dict[str, float] = {
    "missing": 0.20,
    "duplicates": 0.10,
    "outliers": 0.05,
    "identifiers": 2,
    "constants": 2,
    "rare_categories": 4,
    "high_cardinality": 2,
}
HIGH, MEDIUM, LOW = "high", "medium", "low"


def _penalty(category: str, amount: float) -> float:
    return round(WEIGHTS[category] * min(1.0, amount / SATURATION[category]), 3)


def _issue(severity: str, column: str | None, message: str, fix: str | None) -> dict[str, Any]:
    return {"severity": severity, "column": column, "message": message, "suggested_fix": fix}


def _column_issues(col: dict[str, Any]) -> list[dict[str, Any]]:
    name, kind, flags = col["name"], col["kind"], col["flags"]
    issues: list[dict[str, Any]] = []
    if kind == "identifier":
        issues.append(
            _issue(HIGH, name, "Looks like an identifier (unique per row).", "drop_column")
        )
    if kind == "constant":
        issues.append(
            _issue(MEDIUM, name, "Has a single value; it carries no information.", "drop_column")
        )
    if "missing" in flags and kind not in {"constant", "identifier"}:
        sev = HIGH if col["missing_pct"] >= 20 else MEDIUM if col["missing_pct"] >= 5 else LOW
        issues.append(
            _issue(sev, name, f"{col['missing_pct']:.1f}% of values are missing.", "impute")
        )
    if "outliers" in flags:
        issues.append(
            _issue(
                LOW, name, f"{col['outliers']} values fall outside the IQR fences.", "clip_outliers"
            )
        )
    if "inconsistent_levels" in flags:
        issues.append(
            _issue(
                MEDIUM,
                name,
                f"{col['inconsistent_levels']} category spellings differ only in case or spaces.",
                "standardize_categories",
            )
        )
    if "high_cardinality" in flags:
        issues.append(
            _issue(LOW, name, f"{col['unique']} distinct categories (high cardinality).", None)
        )
    if "rare_levels" in flags and kind == "categorical":
        issues.append(
            _issue(LOW, name, f"{col['rare_levels']} categories have fewer than 5 rows.", None)
        )
    return issues


def health_score(profile: dict[str, Any]) -> dict[str, Any]:
    """Score a profile from profile_dataframe(): {score, grade, breakdown, issues}."""
    cols = profile["column_profiles"]
    rows = max(profile["rows"], 1)
    numeric = [c for c in cols if c["kind"] == "numeric"]
    numeric_cells = max(sum(rows - c["missing"] for c in numeric), 1)
    amounts = {
        "missing": profile["missing_cells_pct"] / 100.0,
        "duplicates": profile["duplicate_rows"] / rows,
        "outliers": sum(c.get("outliers", 0) for c in numeric) / numeric_cells,
        "identifiers": sum(c["kind"] == "identifier" for c in cols),
        "constants": sum(c["kind"] == "constant" for c in cols),
        "rare_categories": sum(
            "rare_levels" in c["flags"] and c["kind"] == "categorical" for c in cols
        ),
        "high_cardinality": sum("high_cardinality" in c["flags"] for c in cols),
    }
    breakdown = {
        cat: {"penalty": _penalty(cat, amt), "max": WEIGHTS[cat], "amount": round(float(amt), 6)}
        for cat, amt in amounts.items()
    }
    score = max(0.0, 100.0 - sum(b["penalty"] for b in breakdown.values()))

    issues: list[dict[str, Any]] = []
    if profile["duplicate_rows"]:
        sev = HIGH if amounts["duplicates"] >= 0.05 else MEDIUM
        issues.append(
            _issue(
                sev,
                None,
                f"{profile['duplicate_rows']} rows are exact duplicates.",
                "drop_duplicates",
            )
        )
    for col in cols:
        issues.extend(_column_issues(col))
    order = {HIGH: 0, MEDIUM: 1, LOW: 2}
    issues.sort(key=lambda i: order[i["severity"]])
    grade = "good" if score >= 85 else "fair" if score >= 65 else "poor"
    return {"score": round(score, 1), "grade": grade, "breakdown": breakdown, "issues": issues}
