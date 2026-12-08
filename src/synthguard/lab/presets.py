"""The Safer / Balanced / More accurate control: ONE config mapping each position to the
candidate engines, their epsilons and fixed seeds, and the gate thresholds.

Privacy thresholds are only ever tightened (Safer), never relaxed below docs/metrics.md.
"""

from __future__ import annotations

from typing import Any

from synthguard.lab.gates import merged_thresholds

DEFAULT_PRESET = "balanced"

PRESETS: dict[str, dict[str, Any]] = {
    "safer": {
        "label": "Safer",
        "summary": "Strongest privacy: every candidate is differentially private with a small ε.",
        "epsilon": 1.0,
        "candidates": [
            {"engine": "dp_copula", "epsilon": 1.0, "seed": 0},
            {"engine": "dp_copula", "epsilon": 0.5, "seed": 1},
            {"engine": "dp_copula", "epsilon": 2.0, "seed": 2},
        ],
        "thresholds": {
            "privacy": {"max_mia_auc": 0.55, "max_exact_match_rate": 0.005, "min_dcr_ratio": 0.95},
            "utility": {"min_utility_ratio": 0.75, "min_fidelity": 0.70},
        },
    },
    "balanced": {
        "label": "Balanced",
        "summary": "Differential privacy at ε = 3, compared with a lower ε and a plain copula.",
        "epsilon": 3.0,
        "candidates": [
            {"engine": "dp_copula", "epsilon": 3.0, "seed": 0},
            {"engine": "dp_copula", "epsilon": 1.0, "seed": 1},
            {"engine": "copula", "epsilon": None, "seed": 2},
        ],
        "thresholds": {},
    },
    "accurate": {
        "label": "More accurate",
        "summary": "Keeps the most detail: plain copula and DP copula at a large ε.",
        "epsilon": 10.0,
        "candidates": [
            {"engine": "copula", "epsilon": None, "seed": 0},
            {"engine": "dp_copula", "epsilon": 10.0, "seed": 1},
            {"engine": "dp_copula", "epsilon": 5.0, "seed": 2},
        ],
        "thresholds": {"utility": {"min_utility_ratio": 0.90, "min_fidelity": 0.80}},
    },
}


def preset(name: str) -> dict[str, Any]:
    """A preset with its fully merged thresholds; raises ValueError for unknown names."""
    if name not in PRESETS:
        raise ValueError(f"Unknown preset. Choose from {list(PRESETS)}.")
    p = PRESETS[name]
    return {**p, "name": name, "thresholds": merged_thresholds(p["thresholds"])}


def preset_table() -> list[dict[str, Any]]:
    """All presets with merged thresholds, in slider order (for /capabilities and the UI)."""
    return [preset(name) for name in PRESETS]
