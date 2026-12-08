"""HTML for the CSV studio stepper and the Dataset Lab cards (pure functions, no Streamlit)."""

from __future__ import annotations

from html import escape

from components.html import label, ring
from components.theme import GREEN_ACCENT, RED_ACCENT

STEPS = ("Upload", "Profile & Clean", "Configure", "Generate & Audit", "Compare & Report")
IN_MEMORY_NOTE = "Files are processed in memory and not stored."
AMBER = "#E8C27A"
SEVERITY_CLASS = {"high": "fail", "medium": "warn", "low": "info"}


def stepper(active: int, reached: int) -> str:
    """Numbered progress bar: steps before `active` are done, steps after `reached` are locked."""
    items = []
    for i, name in enumerate(STEPS, start=1):
        state = (
            "active" if i == active else "done" if i < active else "open" if i <= reached else ""
        )
        items.append(
            f'<div class="sg-step {state}"><b>{i:02d}</b><span>{escape(name)}</span></div>'
        )
    return f'<div class="sg-stepper" role="list">{"".join(items)}</div>'


def health_color(score: float) -> str:
    """Ring colour by grade: green >= 85, amber >= 65, red below."""
    return GREEN_ACCENT if score >= 85 else AMBER if score >= 65 else RED_ACCENT


def health_card(health: dict, after: dict | None = None) -> str:
    """Health ring, grade and the three largest penalties; with `after`, a before -> after foot."""
    shown = after or health
    score = float(shown["score"])
    top = sorted(shown["breakdown"].items(), key=lambda kv: -kv[1]["penalty"])[:3]
    chips = "".join(
        f"<span><small>{escape(k.replace('_', ' ').upper())}</small>−{v['penalty']:.1f}</span>"
        for k, v in top
        if v["penalty"] > 0
    )
    foot = (
        f'<div class="sg-foot"><span>before {float(health["score"]):.1f}</span>'
        f"<span>after {score:.1f}</span></div>"
        if after
        else f'<div class="sg-foot"><span>grade</span><span>{escape(shown["grade"])}</span></div>'
    )
    gauge = ring(score / 100, caption="health score", color=health_color(score))
    return (
        f'<div class="sg-card">{label("Data health", "0–100 · HIGHER IS BETTER")}'
        f'<div class="sg-ring">{gauge}'
        f'</div><div class="sg-chips sg-tight">{chips or "<span>no penalties</span>"}</div>'
        f"{foot}</div>"
    )


def summary_card(profile: dict) -> str:
    """Rows, columns, duplicates, missing cells and the column-kind mix."""
    kinds = "".join(
        f"<span><small>{escape(k.upper())}</small>{n}</span>"
        for k, n in sorted(profile["kinds"].items())
    )
    return (
        f'<div class="sg-card">{label("Dataset profile", "IN MEMORY")}'
        f'<div class="sg-big">{profile["rows"]:,}<small>ROWS × {profile["columns"]} COLS</small>'
        f'</div><div class="sg-chips sg-tight">{kinds}</div>'
        f'<div class="sg-foot"><span>duplicates {profile["duplicate_rows"]:,} '
        f"({profile['duplicate_pct']:.1f}%)</span>"
        f"<span>missing cells {profile['missing_cells_pct']:.1f}%</span></div></div>"
    )


def issues_list(issues: list[dict], limit: int = 12) -> str:
    """Severity-tagged issue rows (column, message)."""
    if not issues:
        return '<div class="sg-note">No data-quality issues found.</div>'
    rows = []
    for issue in issues[:limit]:
        sev = issue["severity"]
        col = escape(issue["column"]) if issue["column"] else "all rows"
        rows.append(
            f'<div class="sg-issue"><span class="sg-badge {SEVERITY_CLASS[sev]}">{sev}</span>'
            f"<b>{col}</b><span>{escape(issue['message'])}</span></div>"
        )
    more = len(issues) - limit
    if more > 0:
        rows.append(f'<div class="sg-issue more">+ {more} more</div>')
    return f'<div class="sg-issues">{"".join(rows)}</div>'


def action_label(action: dict) -> str:
    """Checkbox text for a suggested cleaning action."""
    col = action.get("column")
    verb = {
        "drop_column": "Drop column",
        "drop_duplicates": "Drop duplicate rows",
        "impute": f"Fill missing ({action.get('strategy', '')})",
        "clip_outliers": "Clip outliers",
        "standardize_categories": "Unify spellings",
    }[action["type"]]
    target = f" · {col}" if col else ""
    return f"{verb}{target} — {action['reason']}"


def pii_card(findings: list[dict]) -> str:
    """Personal-data warnings: column, kind, confidence and matching row count (no values)."""
    if not findings:
        body = '<div class="sg-note">No personal data patterns found.</div>'
    else:
        body = "".join(
            f'<div class="sg-issue"><span class="sg-badge fail">PII</span>'
            f"<b>{escape(f['column'])}</b><span>{escape(f['kind'].replace('_', ' '))} · "
            f"{f['confidence'] * 100:.0f}% confidence · {f['matching_rows']:,} rows · "
            f"{escape(f['recommendation'])}</span></div>"
            for f in findings
        )
    return (
        f'<div class="sg-card sg-auto">{label("Personal data (PII)", f"{len(findings)} COLUMNS")}'
        f'<div class="sg-issues">{body}</div>'
        '<div class="sg-foot"><span>only counts are shown, never the values</span></div></div>'
    )


def target_warnings_card(target: str | None, imbalance: dict | None, leakage: list[dict]) -> str:
    """Leakage and class-imbalance warnings for the chosen target."""
    rows = []
    for leak in leakage:
        rows.append(
            f'<div class="sg-issue"><span class="sg-badge fail">LEAK</span>'
            f"<b>{escape(leak['column'])}</b><span>{escape(leak['message'])} "
            f"({escape(leak['metric'])} {leak['score']:.3f})</span></div>"
        )
    if imbalance and imbalance.get("applicable"):
        share = imbalance["minority_share"] * 100
        badge = "warn" if imbalance["imbalanced"] else "pass"
        text = f"minority class '{escape(imbalance['minority_label'])}' is {share:.1f}% of rows" + (
            " (below 20%)" if imbalance["imbalanced"] else ""
        )
        rows.append(
            f'<div class="sg-issue"><span class="sg-badge {badge}">BALANCE</span>'
            f"<b>{escape(str(target))}</b><span>{text}</span></div>"
        )
    body = "".join(rows) or '<div class="sg-note">No leakage or imbalance warnings.</div>'
    right = f"TARGET · {escape(str(target))}" if target else "NO TARGET"
    return (
        f'<div class="sg-card sg-auto">{label("Leakage & class balance", right)}'
        f'<div class="sg-issues">{body}</div></div>'
    )


def change_log(log: list[dict]) -> str:
    """One row per applied action with the rows/cells it touched."""
    rows = "".join(
        f'<div class="sg-issue"><span class="sg-badge info">{escape(e["type"].replace("_", " "))}'
        f"</span><b>{escape(e['column'] or 'all rows')}</b><span>{escape(e['message'])}</span>"
        "</div>"
        for e in log
    )
    return f'<div class="sg-issues">{rows or "<span>No changes.</span>"}</div>'
