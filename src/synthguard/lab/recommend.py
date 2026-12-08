"""Rule-based engine recommendation with plain-language reasons.

Only the fast in-process engines (copula, dp_copula) are recommended for the interactive flow;
TVAE / DP-CTGAN train for minutes, so they are mentioned but not chosen here.
"""

from __future__ import annotations

from typing import Any

from synthguard.lab.presets import DEFAULT_PRESET, preset

INTERACTIVE_ENGINES = ("dp_copula", "copula")
SMALL_TABLE = 500
NEURAL_MIN_ROWS = 2000


def sensitive_columns(profile: dict[str, Any], pii: list[dict[str, Any]]) -> list[str]:
    """Identifier columns and columns with PII findings, in table order, without repeats."""
    flagged = {c["name"] for c in profile["column_profiles"] if c["kind"] == "identifier"}
    flagged |= {f["column"] for f in pii}
    return [c["name"] for c in profile["column_profiles"] if c["name"] in flagged]


def recommend_engine(
    profile: dict[str, Any],
    capabilities: dict[str, Any],
    pii: list[dict[str, Any]] | None = None,
    preset_name: str = DEFAULT_PRESET,
) -> dict[str, Any]:
    """{engine, epsilon, preset, reasons[]} for a profiled table and the available engines."""
    p = preset(preset_name)
    available = [e for e in INTERACTIVE_ENGINES if e in capabilities.get("engines", [])]
    if not available:
        raise ValueError("No interactive synthesis engine is available on this server.")
    rows, kinds = profile["rows"], profile["kinds"]
    n_cols = max(profile["columns"], 1)
    sensitive = sensitive_columns(profile, pii or [])
    reasons: list[str] = []

    wants_dp = preset_name != "accurate" or bool(sensitive)
    preferred = "dp_copula" if wants_dp else "copula"
    engine = preferred if preferred in available else available[0]
    epsilon = p["epsilon"] if engine == "dp_copula" else None

    if sensitive:
        reasons.append(
            f"{len(sensitive)} column(s) hold identifiers or personal data, so a differentially "
            "private engine is used. Drop them in step 2 if you have not: the privacy gate "
            "rejects tables that still contain them."
        )
    if engine == "dp_copula":
        reasons.append(
            f"'{p['label']}' uses ε = {p['epsilon']:g}. ε is the privacy budget: smaller means "
            "more noise and a stronger mathematical guarantee, larger keeps more detail."
        )
    else:
        reasons.append(
            "'More accurate' and no personal data found: the plain Gaussian copula keeps the "
            "most detail. Its privacy is checked empirically by the gate (no formal guarantee)."
        )
    if rows < SMALL_TABLE:
        reasons.append(
            f"Small table ({rows:,} rows): copula engines estimate a few statistics per column, "
            "which works with little data."
        )
    if capabilities.get("tvae_available") and rows >= NEURAL_MIN_ROWS:
        reasons.append(
            "TVAE is installed and the table is large enough, but it trains for minutes; the "
            "interactive flow uses the copula engines."
        )
    cat_share = (kinds.get("categorical", 0) + kinds.get("boolean", 0)) / n_cols
    if cat_share > 0.5:
        reasons.append(
            "Mostly categorical columns: the copula maps each category to a slice of a normal "
            "distribution, so category frequencies and links between columns are kept."
        )
    if kinds.get("datetime"):
        reasons.append(
            f"{kinds['datetime']} date column(s) are generated as dates: converted to day "
            "numbers, synthesized like numbers, and turned back into dates."
        )
    return {"engine": engine, "epsilon": epsilon, "preset": preset_name, "reasons": reasons}
