"""Rule-based explainer (no LLM): turns the audit, gate results and fidelity into plain-language
statements. Every failure path has a fixed text: what failed, why it matters, what to try next.
Deterministic, so the same results always produce the same explanation.
"""

from __future__ import annotations

from typing import Any

CORR_WARN = 0.10  # mean absolute correlation difference worth mentioning
PAIR_WARN = 0.30  # one pair whose correlation moved this much is worth naming
COLUMN_WARN = 0.80  # column similarity below this is called out
CLASS_WARN = 0.05  # class share moved by more than 5 points

# check -> (what failed, why it matters, what to try next)
FAILURES: dict[str, tuple[str, str, str]] = {
    "max_mia_auc": (
        "Membership inference: an attacker can tell which real people were used "
        "({value} > {threshold}).",
        "That reveals who is in your data set, which can itself be sensitive.",
        "Choose 'Safer' (lower ε), and drop or group rare, high-cardinality columns.",
    ),
    "max_exact_match_rate": (
        "Exact copies: {value} of synthetic rows equal a real row (limit {threshold}).",
        "A copied row is a real person's record released as if it were synthetic.",
        "Lower ε ('Safer') or add varied columns; tables with few distinct combinations repeat "
        "real rows by chance.",
    ),
    "min_dcr_ratio": (
        "Distance to closest record: synthetic rows sit closer to the training rows than unseen "
        "real rows do (ratio {value}, needs ≥ {threshold}).",
        "Rows that hug real records are near-copies and can be linked back to people.",
        "Use a differentially private engine with a lower ε ('Safer').",
    ),
    "max_identifier_columns": (
        "{value} column(s) are direct identifiers or personal data.",
        "The engines reuse category values, so real names, emails or IDs would be published.",
        "Drop those columns in step 2 (Profile & Clean) and generate again.",
    ),
    "epsilon_range": (
        "The privacy budget ε = {value} is outside the allowed range {threshold}.",
        "Outside this range the differential-privacy guarantee is either meaningless or unusable.",
        "Pick a preset; each uses an ε inside the range.",
    ),
    "min_fidelity": (
        "Fidelity is {value} (needs ≥ {threshold}): column distributions differ from the data.",
        "Analyses on the synthetic data would give different answers than on the real data.",
        "Choose 'More accurate' (higher ε) and clip extreme outliers in step 2.",
    ),
    "min_utility_ratio": (
        "Utility: a model trained on synthetic data reaches {value} of the real-data model "
        "(needs ≥ {threshold}).",
        "Models trained on this data would underperform in production.",
        "Choose 'More accurate', remove leaky or ID-like columns, or balance the classes.",
    ),
}
NOT_APPLICABLE = {
    "no target selected": "No target was selected, so downstream utility (TSTR vs TRTR) was "
    "not measured. Pick a target in step 3 to test it.",
}


def fmt_value(check: str, value: Any) -> str:
    """A metric or threshold formatted for text (percent, ratio, count or range)."""
    if value is None:
        return "—"
    if check in {"max_exact_match_rate", "min_fidelity", "min_utility_ratio"}:
        return f"{float(value):.1%}"
    if check == "epsilon_range":
        if isinstance(value, list | tuple):
            return f"{value[0]:g}–{value[1]:g}"
        return f"{float(value):g}"
    if check == "max_identifier_columns":
        return str(int(value))
    return f"{float(value):.2f}" if check == "min_dcr_ratio" else f"{float(value):.3f}"


def explain_check(check: dict[str, Any]) -> list[str]:
    """Statements for one gate check: empty when it passed and was applicable."""
    key = check["check"]
    if not check.get("applicable", True):
        note = check.get("note", "")
        if note in NOT_APPLICABLE:
            return [NOT_APPLICABLE[note]]
        return [f"{check['label']} was not judged: {note}."] if note else []
    if check["passed"]:
        return []
    what, why, nxt = FAILURES[key]
    vals = {
        "value": fmt_value(key, check["value"]),
        "threshold": fmt_value(key, check["threshold"]),
    }
    return [f"{what.format(**vals)} Why it matters: {why} Try next: {nxt}"]


def _fidelity_statements(fidelity: dict[str, Any] | None) -> list[str]:
    if not fidelity:
        return []
    out = []
    weak = [c for c in fidelity["worst_columns"] if c["similarity"] < COLUMN_WARN]
    if weak:
        names = ", ".join(f"'{c['column']}' ({c['similarity']:.0%})" for c in weak)
        out.append(
            f"Least faithful columns: {names}. Why it matters: statistics on these columns will "
            "differ most. Try next: check them for outliers or rare levels in step 2."
        )
    corr = fidelity.get("correlation")
    if corr and (corr["mean_abs_difference"] > CORR_WARN or corr["max_abs_difference"] > PAIR_WARN):
        a, b = corr["worst_pair"]
        out.append(
            f"Relationships drifted: correlations differ by {corr['mean_abs_difference']:.2f} on "
            f"average, most between '{a}' and '{b}' ({corr['max_abs_difference']:.2f}). Why it "
            "matters: models learn from these links. Try next: a higher ε keeps them better."
        )
    cls = fidelity.get("class_distribution")
    if cls and cls["max_share_difference"] > CLASS_WARN:
        out.append(
            f"The class mix of '{cls['target']}' moved by up to "
            f"{cls['max_share_difference']:.0%} points. Why it matters: a model trained on it "
            "sees the wrong base rate. Try next: 'More accurate', or balance on purpose in step 3."
        )
    return out


def explain_results(
    audit: dict[str, Any] | None, gates: dict[str, Any], fidelity: dict[str, Any] | None
) -> list[str]:
    """Plain-language statements for one candidate.

    audit: its metrics (or None); gates: {"privacy_gate": ..., "utility_gate": ...};
    fidelity: lab.fidelity.compare output (or None)."""
    privacy, utility = gates["privacy_gate"], gates["utility_gate"]
    out: list[str] = []
    for check in privacy["checks"]:
        out += explain_check(check)
    if privacy["passed"]:
        out.insert(
            0,
            "Privacy gate passed: no single check found a way to link synthetic rows back to "
            "real people. This is empirical evidence, not a guarantee.",
        )
    for check in utility["checks"]:
        out += explain_check(check)
    if utility["passed"] and audit and audit.get("utility_ratio") is not None:
        out.append(
            f"Utility gate passed: the synthetic-trained model scores {audit['tstr']:.3f} vs "
            f"{audit['trtr']:.3f} for the real-trained one ({audit['utility_ratio']:.0%})."
        )
    out += _fidelity_statements(fidelity)
    if not privacy["passed"]:
        out.append("Because privacy failed, nothing is released, whatever the utility scores.")
    return out
