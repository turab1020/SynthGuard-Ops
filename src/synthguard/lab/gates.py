"""Privacy and utility gates for synthetic candidates, with ONE thresholds dict.

The privacy gate decides only from privacy evidence (membership-inference AUC, exact-match rate,
distance-to-closest-record ratio, the epsilon of DP engines, and whether direct identifiers are
still in the table). The utility gate is separate and can never override a privacy failure.

Defaults follow docs/metrics.md: MIA AUC <= 0.60, exact-match rate <= 1 %, DCR ratio >= 0.9.
"""

from __future__ import annotations

import copy
from typing import Any

from synthguard.serving.custom_synth import (
    DP_ENGINES,
    MIN_EPSILON,
    QUICK_GATE_MAX_EXACT_MATCH,
    QUICK_GATE_MAX_MIA_AUC,
)

MAX_GATE_EPSILON = 10.0  # above this a DP guarantee is too weak to count as protection

THRESHOLDS: dict[str, dict[str, Any]] = {
    "privacy": {
        "max_mia_auc": QUICK_GATE_MAX_MIA_AUC,
        "max_exact_match_rate": QUICK_GATE_MAX_EXACT_MATCH,
        "min_dcr_ratio": 0.9,
        "epsilon_range": [MIN_EPSILON, MAX_GATE_EPSILON],
        "max_identifier_columns": 0,
    },
    "utility": {
        "min_utility_ratio": 0.85,  # TSTR / TRTR, only when a target is given
        "min_fidelity": 0.75,
        "min_trtr": 0.6,  # below this the target is barely learnable, so the ratio is not judged
    },
}

LABELS = {
    "max_mia_auc": "Membership-inference AUC",
    "max_exact_match_rate": "Exact copies of real rows",
    "min_dcr_ratio": "Distance-to-closest-record ratio",
    "epsilon_range": "Privacy budget ε (DP engines)",
    "max_identifier_columns": "Direct identifiers left in the table",
    "min_utility_ratio": "TSTR / TRTR utility ratio",
    "min_fidelity": "Fidelity score",
}


def merged_thresholds(overrides: dict[str, dict[str, Any]] | None = None) -> dict:
    """THRESHOLDS with per-gate overrides applied (a deep copy; THRESHOLDS is never mutated)."""
    out = copy.deepcopy(THRESHOLDS)
    for gate, values in (overrides or {}).items():
        if gate not in out:
            raise ValueError(f"Unknown gate '{gate}'.")
        unknown = set(values) - set(out[gate])
        if unknown:
            raise ValueError(f"Unknown {gate} threshold(s): {sorted(unknown)}.")
        out[gate].update(values)
    return out


def _check(key: str, value: Any, threshold: Any, rule: str, passed: bool, **extra) -> dict:
    return {
        "check": key,
        "label": LABELS[key],
        "value": value,
        "threshold": threshold,
        "rule": rule,
        "passed": bool(passed),
        "applicable": extra.pop("applicable", True),
        **extra,
    }


def privacy_gate(
    metrics: dict[str, Any],
    engine: str,
    epsilon: float | None,
    identifier_columns: int,
    thresholds: dict | None = None,
) -> dict[str, Any]:
    """Pass iff every privacy check passes. `metrics` needs mia_auc, exact_match_rate, dcr_ratio.

    Epsilon is checked only for DP engines; for other engines the check is marked not
    applicable (it neither passes nor fails the gate on its own)."""
    t = (thresholds or THRESHOLDS)["privacy"]
    lo, hi = t["epsilon_range"]
    checks = [
        _check(
            "max_mia_auc",
            metrics["mia_auc"],
            t["max_mia_auc"],
            "≤",
            metrics["mia_auc"] <= t["max_mia_auc"],
        ),
        _check(
            "max_exact_match_rate",
            metrics["exact_match_rate"],
            t["max_exact_match_rate"],
            "≤",
            metrics["exact_match_rate"] <= t["max_exact_match_rate"],
        ),
        _check(
            "min_dcr_ratio",
            metrics["dcr_ratio"],
            t["min_dcr_ratio"],
            "≥",
            metrics["dcr_ratio"] >= t["min_dcr_ratio"],
        ),
        _check(
            "max_identifier_columns",
            identifier_columns,
            t["max_identifier_columns"],
            "≤",
            identifier_columns <= t["max_identifier_columns"],
        ),
    ]
    if engine in DP_ENGINES:
        ok = epsilon is not None and lo <= float(epsilon) <= hi
        checks.append(_check("epsilon_range", epsilon, [lo, hi], "in", ok))
    else:
        checks.append(
            _check(
                "epsilon_range",
                None,
                [lo, hi],
                "in",
                True,
                applicable=False,
                note="not a differentially private engine",
            )
        )
    return {"gate": "privacy", "passed": all(c["passed"] for c in checks), "checks": checks}


def utility_gate(metrics: dict[str, Any], thresholds: dict | None = None) -> dict[str, Any]:
    """Pass iff fidelity and (when a target is given and learnable) TSTR/TRTR pass.

    `metrics` needs overall_fidelity_score, and utility_ratio / trtr (None without a target)."""
    t = (thresholds or THRESHOLDS)["utility"]
    fid = metrics["overall_fidelity_score"]
    checks = [_check("min_fidelity", fid, t["min_fidelity"], "≥", fid >= t["min_fidelity"])]
    ratio, trtr = metrics.get("utility_ratio"), metrics.get("trtr")
    if ratio is None:
        checks.append(
            _check(
                "min_utility_ratio",
                None,
                t["min_utility_ratio"],
                "≥",
                True,
                applicable=False,
                note="no target selected",
            )
        )
    elif trtr is not None and trtr < t["min_trtr"]:
        checks.append(
            _check(
                "min_utility_ratio",
                ratio,
                t["min_utility_ratio"],
                "≥",
                True,
                applicable=False,
                note=f"target is hard to predict even from real data "
                f"(TRTR {trtr:.2f} < {t['min_trtr']})",
            )
        )
    else:
        checks.append(
            _check(
                "min_utility_ratio",
                ratio,
                t["min_utility_ratio"],
                "≥",
                ratio >= t["min_utility_ratio"],
            )
        )
    return {"gate": "utility", "passed": all(c["passed"] for c in checks), "checks": checks}
