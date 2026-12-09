"""HTML for the Income Predictor's what-if, counterfactual, batch and freshness pieces.
Pure functions (no Streamlit), unit-tested directly."""

from __future__ import annotations

from html import escape

from components.html import label

COUNTERFACTUAL_WARNING = (
    "Illustrative, not advice: the smallest changes that flip this model's prediction. "
    "Age, sex, race, country, marital status and relationship are never suggested."
)


def fmt_age(days: float | None) -> str:
    """'today' / '3 d' / '5 mo' / '2.1 y' / 'unknown'."""
    if days is None:
        return "unknown"
    if days < 1:
        return "today"
    if days < 60:
        return f"{days:.0f} d"
    if days < 730:
        return f"{days / 30.4:.0f} mo"
    return f"{days / 365.25:.1f} y"


def freshness_value(fresh: dict | None) -> str:
    """Top-bar cell: 'v1 · 12 d'."""
    if not fresh:
        return "—"
    return f"v{escape(str(fresh.get('model_version', '?')))} · {fmt_age(fresh.get('age_days'))}"


def freshness_title(fresh: dict | None) -> str:
    """Tooltip text for the freshness cell (plain text, escaped by the caller)."""
    if not fresh:
        return "Model freshness unavailable"
    parts = [
        f"model {fresh.get('model_name') or 'classifier'} v{fresh.get('model_version', '?')}",
        f"trained on {fresh.get('trained_on') or '?'}",
        f"model commit {str(fresh.get('model_commit') or '?')[:7]}",
        f"deployed commit {str(fresh.get('deployed_commit') or '?')[:7]}",
    ]
    if fresh.get("model_date"):
        parts.append(f"model date {fresh['model_date']} ({fresh.get('age_source')})")
    return " · ".join(parts)


def _pct(p: float) -> str:
    return f"{p * 100:.1f}%"


def what_if_summary(res: dict) -> str:
    """Base vs scenario probability, the delta and whether the class flipped."""
    b, a = res["base"], res["scenario"]
    delta = res["delta_probability"]
    cls = "pass" if res["flipped"] else "info"
    flip = (
        f'<span class="sg-badge warn">CLASS FLIPPED · {escape(b["label"])} → '
        f"{escape(a['label'])}</span>"
        if res["flipped"]
        else f'<span class="sg-badge {cls}">SAME CLASS · {escape(a["label"])}</span>'
    )
    changed = "".join(
        f"<span><small>{escape(c['feature'].upper())}</small>{escape(str(c['from']))} → "
        f"{escape(str(c['to']))}</span>"
        for c in res["changed"]
    )
    return (
        label("What-if result", "SAME MODEL · DETERMINISTIC")
        + '<div class="sg-chips">'
        + f"<span><small>BEFORE</small>{_pct(b['probability_gt_50k'])}</span>"
        + f"<span><small>AFTER</small>{_pct(a['probability_gt_50k'])}</span>"
        + f'<span class="sg-delta {"up" if delta >= 0 else "down"}"><small>Δ P(&gt;50K)</small>'
        + f"{delta * 100:+.1f} pts</span></div>"
        + f'<div style="margin-top:10px">{flip}</div>'
        + (f'<div class="sg-chips sg-tight">{changed}</div>' if changed else "")
    )


def counterfactual_card(res: dict) -> str:
    """The suggested changes, each with its new probability, plus the warning."""
    head = label(
        f"What would need to change → {escape(res['target_label'])}",
        f"{res['searched']} OPTIONS TRIED · {res['seconds']:.2f} S",
    )
    if not res["suggestions"]:
        msg = res.get("message") or "No small change flips this prediction."
        return (
            f'<div class="sg-card">{head}<div class="sg-note">{escape(msg)}</div>'
            f'<div class="sg-note">{COUNTERFACTUAL_WARNING}</div></div>'
        )
    items = []
    for s in res["suggestions"]:
        changes = " and ".join(
            f"<b>{escape(c['feature'])}</b> {escape(str(c['from']))} → {escape(str(c['to']))}"
            for c in s["changes"]
            if c["feature"] != "education_num"
        )
        items.append(
            f"<li>{changes} <span class='sg-muted'>→ P(&gt;50K) "
            f"{_pct(s['probability_gt_50k'])} ({escape(s['label'])})</span></li>"
        )
    return (
        f'<div class="sg-card">{head}<ul class="sg-list">{"".join(items)}</ul>'
        f'<div class="sg-note">{COUNTERFACTUAL_WARNING}</div></div>'
    )


def batch_summary(res: dict) -> str:
    """Rows, predicted, invalid and the share predicted >50K."""
    preds = res["predictions"]
    high = sum(p["label"] == ">50K" for p in preds)
    share = f"{high / len(preds):.0%}" if preds else "—"
    cls = "fail" if res["invalid_rows"] else "pass"
    return (
        label("Batch result", f"MODEL v{escape(str(res.get('model_version', '?')))}")
        + '<div class="sg-chips">'
        + f"<span><small>ROWS</small>{res['rows']:,}</span>"
        + f"<span><small>SCORED</small>{res['predicted']:,}</span>"
        + f'<span class="sg-flag {cls}"><small>INVALID ROWS</small>{res["invalid_rows"]:,}</span>'
        + f"<span><small>PREDICTED &gt;50K</small>{share}</span></div>"
    )


def batch_rows(res: dict) -> list[dict]:
    """Table rows for the UI: row, label, probability and the reasons as text."""
    out = []
    for p in res["predictions"]:
        out.append(
            {
                "row": p["row"],
                "label": p["label"],
                "P(>50K)": round(p["probability_gt_50k"], 3),
                **{
                    f"reason {i + 1}": f"{r['feature']} = {r['value']} ({r['contribution']:+.2f})"
                    for i, r in enumerate(p["reasons"])
                },
            }
        )
    return out


def moves_table(moves: list[dict]) -> str:
    """How each feature's SHAP contribution moved (log-odds), largest first."""
    rows = "".join(
        f"<tr><td>{escape(m['feature'])}</td><td>{m['before']:+.2f}</td><td>{m['after']:+.2f}</td>"
        f'<td class="{"ok" if m["delta"] >= 0 else "bad"}">{m["delta"]:+.2f}</td></tr>'
        for m in moves
    )
    return (
        '<div class="sg-table-wrap"><table class="sg-table"><thead><tr><th>Feature</th>'
        "<th>Before</th><th>After</th><th>Δ log-odds</th></tr></thead>"
        f"<tbody>{rows}</tbody></table></div>"
    )
