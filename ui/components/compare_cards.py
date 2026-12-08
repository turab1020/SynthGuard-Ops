"""HTML for CSV studio step 5 (Compare & Report): fidelity summary, per-column stats, the worst
columns, the explained verdict and the download note. Built from the /lab fidelity JSON (binned
shares and aggregates), never from rows. Pure functions (no Streamlit), unit-tested directly."""

from __future__ import annotations

from html import escape

from components.gen_cards import verdict_banner
from components.html import label

METRIC_TEXT = {"ks": "1 − KS", "tvd": "1 − TVD"}
DOWNLOAD_NOTE = (
    "The bundle is a zip built in memory: the synthetic CSV, the HTML report (open it and use "
    "the browser's Save as PDF) and provenance.json with SHA-256 hashes. No real rows are in it."
)


def pct(x: float | None) -> str:
    return "—" if x is None else f"{x:.1%}"


def tier(similarity: float | None) -> str:
    """CSS class for a similarity: pass ≥ 90%, warn ≥ 80%, else fail."""
    if similarity is None:
        return "info"
    return "pass" if similarity >= 0.9 else "warn" if similarity >= 0.8 else "fail"


def fidelity_summary(fid: dict) -> str:
    """Overall, numbers & dates, categories and correlations as chips."""
    s = fid["summary"]
    items = (
        ("OVERALL", s["overall"]),
        ("NUMBERS & DATES · 1−KS", s["numeric_ks_similarity"]),
        ("CATEGORIES · 1−TVD", s["categorical_tvd_similarity"]),
        ("CORRELATIONS", s["correlation_similarity"]),
    )
    chips = "".join(
        f'<span class="sg-sim {tier(v)}"><small>{name}</small>{pct(v)}</span>' for name, v in items
    )
    skipped = s.get("columns_skipped") or 0
    foot = f"{s['columns_compared']} columns compared" + (
        f" · {skipped} identifier/constant skipped" if skipped else ""
    )
    return (
        label("Fidelity", "REAL VS CHOSEN SYNTHETIC")
        + f'<div class="sg-chips">{chips}</div><div class="sg-note">{escape(foot)}</div>'
    )


def column_stats(col: dict) -> str:
    """Similarity and missing shares for the selected column."""
    metric = METRIC_TEXT.get(col["metric"], col["metric"])
    return (
        '<div class="sg-chips sg-tight">'
        f'<span class="sg-sim {tier(col["similarity"])}"><small>{metric}</small>'
        f"{pct(col['similarity'])}</span>"
        f"<span><small>MISSING REAL</small>{pct(col['missing_real'])}</span>"
        f"<span><small>MISSING SYNTH</small>{pct(col['missing_synthetic'])}</span>"
        f"<span><small>TYPE</small>{escape(col['kind'])}</span></div>"
    )


def worst_columns(fid: dict) -> str:
    """The least faithful columns with a similarity bar each."""
    rows = []
    for w in fid["worst_columns"]:
        width = max(0.0, min(1.0, w["similarity"])) * 100
        metric = METRIC_TEXT.get(w["metric"], w["metric"])
        rows.append(
            f"<tr><td>{escape(w['column'])}</td><td>{metric}</td>"
            f'<td><div class="sg-simbar {tier(w["similarity"])}">'
            f'<i style="width:{width:.0f}%"></i></div></td><td>{pct(w["similarity"])}</td></tr>'
        )
    if not rows:
        return label("Worst columns") + '<div class="sg-note">No columns were compared.</div>'
    return (
        label("Worst columns", "LOWEST SIMILARITY FIRST")
        + '<div class="sg-table-wrap"><table class="sg-table"><thead><tr><th>Column</th>'
        "<th>Metric</th><th>Similarity</th><th></th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table></div>"
    )


def explained_verdict(verdict: dict, explanation: list[str], preset_label: str) -> str:
    """The verdict banner followed by the rule-based explainer's plain-language statements."""
    items = "".join(f"<li>{escape(x)}</li>" for x in explanation)
    return verdict_banner(verdict, preset_label) + (
        f'<div class="sg-verdict-explain"><div class="sg-label">What this means</div>'
        f'<ul class="sg-list">{items}</ul></div>'
        if items
        else ""
    )


def correlation_note(corr: dict | None) -> str:
    """One line under the heatmap: mean and largest difference, and truncation."""
    if not corr:
        return '<div class="sg-note">Fewer than two numeric or date columns: no correlations.</div>'
    a, b = corr["worst_pair"]
    text = (
        f"Mean absolute difference {corr['mean_abs_difference']:.3f}; largest "
        f"{corr['max_abs_difference']:.3f} ({a} × {b})."
    )
    if corr.get("truncated"):
        text += f" Showing the first {len(corr['columns'])} numeric/date columns."
    return f'<div class="sg-note">{escape(text)}</div>'
