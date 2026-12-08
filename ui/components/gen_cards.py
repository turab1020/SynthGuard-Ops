"""HTML for CSV studio steps 3-4 with the lab API: the Safer / Balanced / More accurate
mapping, the recommendation, candidates side by side, the gates table and the verdict banner.
Pure functions (no Streamlit), so they are unit-tested directly."""

from __future__ import annotations

from html import escape

from components.html import label

VERDICT_CLASS = {"APPROVED": "pass", "APPROVED_WITH_WARNINGS": "warn", "REJECTED": "fail"}
VERDICT_TEXT = {
    "APPROVED": "APPROVED",
    "APPROVED_WITH_WARNINGS": "APPROVED WITH WARNINGS",
    "REJECTED": "REJECTED",
}
PERCENT_CHECKS = {"max_exact_match_rate", "min_utility_ratio", "min_fidelity"}
BALANCE_NOTE = (
    "Balancing builds extra minority rows from the few real ones (SMOTE interpolates between "
    "them), so the synthetic data sits closer to those people. The privacy gate still checks it."
)


def candidate_name(spec: dict) -> str:
    """'dp_copula ε=3' / 'copula'."""
    eps = spec.get("epsilon")
    return f"{spec['engine']}" + (f" ε={eps:g}" if eps is not None else "")


def fmt_value(check: str, value) -> str:
    """A metric or threshold as the gates table shows it."""
    if value is None:
        return "—"
    if check == "epsilon_range":
        if isinstance(value, list | tuple):
            return f"{value[0]:g}–{value[1]:g}"
        return f"{float(value):g}"
    if check == "max_identifier_columns":
        return str(int(value))
    if check in PERCENT_CHECKS:
        return f"{float(value) * 100:.1f}%"
    return f"{float(value):.3f}"


def preset_mapping_table(presets: list[dict], active: str) -> str:
    """One column per preset: candidates, ε and every gate threshold; the active one lit."""
    head = "".join(
        f'<th class="{"sg-col-active" if p["name"] == active else ""}">{escape(p["label"])}</th>'
        for p in presets
    )

    def row(title: str, cells: list[str]) -> str:
        tds = "".join(
            f'<td class="{"sg-col-active" if p["name"] == active else ""}">{c}</td>'
            for p, c in zip(presets, cells, strict=True)
        )
        return f"<tr><th>{escape(title)}</th>{tds}</tr>"

    def thr(gate: str, key: str) -> list[str]:
        return [escape(fmt_value(key, p["thresholds"][gate][key])) for p in presets]

    rows = [
        row(
            "Candidates",
            ["<br>".join(escape(candidate_name(c)) for c in p["candidates"]) for p in presets],
        ),
        row("Privacy budget ε", [f"{p['epsilon']:g}" for p in presets]),
        row("MIA AUC ≤", thr("privacy", "max_mia_auc")),
        row("Exact copies ≤", thr("privacy", "max_exact_match_rate")),
        row("Distance ratio ≥", thr("privacy", "min_dcr_ratio")),
        row("TSTR / TRTR ≥", thr("utility", "min_utility_ratio")),
        row("Fidelity ≥", thr("utility", "min_fidelity")),
    ]
    return (
        '<div class="sg-table-wrap"><table class="sg-table">'
        f"<thead><tr><th></th>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
    )


def recommendation_card(rec: dict, preset_label: str) -> str:
    """Recommended engine and ε with the plain-language reasons."""
    eps = f"ε = {rec['epsilon']:g}" if rec.get("epsilon") is not None else "no ε (not DP)"
    reasons = "".join(f"<li>{escape(r)}</li>" for r in rec["reasons"])
    return (
        f'<div class="sg-card sg-auto">{label("Recommendation", escape(preset_label.upper()))}'
        f'<div class="sg-big">{escape(rec["engine"])}<small>{escape(eps)}</small></div>'
        f'<ul class="sg-list">{reasons}</ul>'
        '<div class="sg-foot"><span>rule-based</span><span>runs first</span></div></div>'
    )


def verdict_banner(verdict: dict, preset_label: str) -> str:
    """The decision: status badge, reasons and, when needed, how to fix it."""
    status = verdict["status"]
    cls = VERDICT_CLASS.get(status, "info")
    reasons = "".join(f"<li>{escape(r)}</li>" for r in verdict["reasons"])
    fixes = "".join(f"<li>{escape(f)}</li>" for f in verdict.get("fixes", []))
    fix_html = (
        f'<div class="sg-label">How to fix</div><ul class="sg-list">{fixes}</ul>' if fixes else ""
    )
    return (
        f'<div class="sg-verdict {cls}" role="status">'
        f'<div class="sg-verdict-head"><span class="sg-badge {cls}">'
        f"{escape(VERDICT_TEXT.get(status, status))}</span>"
        f'<span class="sg-label">{escape(preset_label)} preset</span></div>'
        f'<ul class="sg-list">{reasons}</ul>{fix_html}</div>'
    )


def candidate_card(c: dict, chosen: str | None) -> str:
    """One candidate: status, rank, score and the headline metrics."""
    title = escape(c["label"])
    if c["status"] != "ok":
        return (
            f'<div class="sg-card sg-auto">{label(title, c["status"].upper())}'
            f'<div class="sg-note">{escape(c.get("message", ""))}</div></div>'
        )
    m = c["metrics"]
    if c["id"] == chosen:
        badge = '<span class="sg-badge pass">CHOSEN</span>'
    elif c["eligible"]:
        badge = f'<span class="sg-badge info">RANK {c["rank"]}</span>'
    else:
        badge = '<span class="sg-badge fail">PRIVACY FAIL · NOT RANKED</span>'
    ratio = m.get("utility_ratio")
    ratio_txt = f"{ratio * 100:.0f}%" if ratio is not None else "—"
    tags = ' <span class="sg-badge info">RECOMMENDED</span>' if c.get("recommended") else ""
    seed = f"SEED {c['seed']}"
    return (
        f'<div class="sg-card sg-auto">{label(title, seed)}'
        f'<div class="sg-cand-badges">{badge}{tags}</div>'
        f'<div class="sg-big">{c["score"]:.3f}<small>SCORE</small></div>'
        '<div class="sg-chips sg-tight">'
        f"<span><small>FIDELITY</small>{m['overall_fidelity_score'] * 100:.1f}%</span>"
        f"<span><small>TSTR/TRTR</small>{ratio_txt}</span>"
        f"<span><small>MIA AUC</small>{m['mia_auc']:.3f}</span>"
        f"<span><small>DIST RATIO</small>{m['dcr_ratio']:.2f}</span>"
        f"<span><small>EXACT</small>{m['exact_match_rate'] * 100:.1f}%</span></div>"
        f'<div class="sg-foot"><span>privacy {"pass" if c["privacy_gate"]["passed"] else "fail"}'
        f" · utility {'pass' if c['utility_gate']['passed'] else 'fail'}</span>"
        f"<span>{c['seconds']:.2f} s</span></div></div>"
    )


def gates_table(candidates: list[dict]) -> str:
    """Rows = gate checks (with rule and threshold), columns = candidates, cells = pass/fail."""
    ran = [c for c in candidates if c["status"] == "ok"]
    if not ran:
        return '<div class="sg-note">No candidate finished, so there is nothing to gate.</div>'
    head = "".join(f"<th>{escape(c['label'])}</th>" for c in ran)
    rows = []
    for gate in ("privacy_gate", "utility_gate"):
        name = "Privacy gate" if gate == "privacy_gate" else "Utility gate"
        verdicts = "".join(
            f'<td class="{"ok" if c[gate]["passed"] else "bad"}">'
            f"{'PASS' if c[gate]['passed'] else 'FAIL'}</td>"
            for c in ran
        )
        rows.append(f'<tr class="sg-gate-row"><th>{name}</th>{verdicts}</tr>')
        for i, check in enumerate(ran[0][gate]["checks"]):
            key = check["check"]
            rule = f"{check['rule']} {fmt_value(key, check['threshold'])}"
            cells = []
            for c in ran:
                k = c[gate]["checks"][i]
                if not k["applicable"]:
                    cells.append(f'<td class="na" title="{escape(k.get("note", ""))}">n/a</td>')
                else:
                    mark = "✓" if k["passed"] else "✗"
                    cells.append(
                        f'<td class="{"ok" if k["passed"] else "bad"}">{mark} '
                        f"{escape(fmt_value(key, k['value']))}</td>"
                    )
            rows.append(
                f"<tr><th>{escape(check['label'])} <small>{escape(rule)}</small></th>"
                f"{''.join(cells)}</tr>"
            )
    return (
        '<div class="sg-table-wrap"><table class="sg-table">'
        f"<thead><tr><th>Check · threshold</th>{head}</tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table></div>"
    )


def notes_card(notes: list[str]) -> str:
    """How the candidates were produced (hold-out, dates, balancing, time budget)."""
    items = "".join(f"<li>{escape(n)}</li>" for n in notes)
    return f'<div class="sg-note"><ul class="sg-list">{items}</ul></div>'
