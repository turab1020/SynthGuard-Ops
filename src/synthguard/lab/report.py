"""Report, provenance and download bundle for one /lab/generate run, all built in memory.

- provenance.json: SHA-256 of the input and output CSV, engine, parameters, seeds, ε, gate
  results, library versions, UTC time and the service's git commit. No dataset values.
- report.html: verdict first, three reasons, gates table, fidelity highlights, utility numbers,
  the explainer, honest limits and the provenance summary. Self-contained, print-friendly (the
  browser's "Save as PDF" works), no rows and no category values.
- bundle.zip: synthetic CSV + report.html + provenance.json, zipped in a BytesIO.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import platform
import zipfile
from datetime import UTC, datetime
from html import escape
from importlib import metadata
from typing import Any

import pandas as pd

from synthguard.lab.evaluate import HOLDOUT_SHARE
from synthguard.lab.explain import explain_results, fmt_value
from synthguard.lab.fidelity import compare

SCHEMA = "synthguard.provenance/1"
LIBRARIES = ("numpy", "pandas", "scipy", "scikit-learn", "fastapi")
BUNDLE_FILES = ("synthetic_data.csv", "report.html", "provenance.json")
LIMITS = (
    "Synthetic data reduces but does not remove privacy risk.",
    "The privacy checks measure specific attacks on a sample of rows: they are evidence, not a "
    "guarantee. Only the differentially private engines carry a mathematical ε guarantee.",
    f"Utility is measured with one simple model on a {HOLDOUT_SHARE:.0%} hold-out of the uploaded "
    "table; other models and other data can behave differently.",
    "Rare categories and extreme values are grouped in this report and may be under-represented "
    "in the synthetic data.",
    "The uploaded data were processed in memory and were not stored by the service.",
)


def sha256(data: bytes | str) -> str:
    """Hex SHA-256 of bytes (str is encoded as UTF-8)."""
    return hashlib.sha256(data.encode() if isinstance(data, str) else data).hexdigest()


def git_commit() -> str | None:
    """The service's commit, from the same variables /health reads."""
    return os.environ.get("RENDER_GIT_COMMIT") or os.environ.get("GIT_COMMIT") or None


def library_versions() -> dict[str, str]:
    out = {"python": platform.python_version()}
    for lib in LIBRARIES:
        try:
            out[lib] = metadata.version(lib)
        except metadata.PackageNotFoundError:
            out[lib] = "not installed"
    return out


def explained_candidate(result: dict[str, Any]) -> dict[str, Any] | None:
    """The chosen candidate, or the one the verdict called closest when nothing passed."""
    cid = result["verdict"].get("candidate_id")
    return next((c for c in result["candidates"] if c["id"] == cid), None)


def build_provenance(
    result: dict[str, Any],
    input_bytes: bytes,
    input_shape: tuple[int, int],
    created: datetime | None = None,
) -> dict[str, Any]:
    """provenance.json content. Hashes are stable for the same input bytes and seeds."""
    cand = explained_candidate(result)
    output = result.get("csv_content")
    candidates = [
        {
            "id": c["id"],
            "engine": c["engine"],
            "epsilon": c["epsilon"],
            "seed": c["seed"],
            "status": c["status"],
            "privacy_passed": c.get("privacy_gate", {}).get("passed"),
            "utility_passed": c.get("utility_gate", {}).get("passed"),
            "score": c.get("score"),
            "rank": c.get("rank"),
        }
        for c in result["candidates"]
    ]
    return {
        "schema": SCHEMA,
        "created_utc": (created or datetime.now(UTC)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "service": {"name": "synthguard-lab", "git_commit": git_commit()},
        "input": {
            "sha256": sha256(input_bytes),
            "bytes": len(input_bytes),
            "rows": int(input_shape[0]),
            "columns": int(input_shape[1]),
        },
        "output": {
            "sha256": sha256(output) if output else None,
            "rows": result["rows_generated"] if output else 0,
            "released": bool(output),
        },
        "generation": {
            "preset": result["preset"]["name"],
            "chosen_candidate": result["chosen"],
            "engine": cand["engine"] if cand else None,
            "epsilon": cand["epsilon"] if cand else None,
            "seed": cand["seed"] if cand else None,
            "split_seed": result.get("split_seed", 0),
            "holdout_share": HOLDOUT_SHARE,
            "rows_requested": result["rows_generated"],
            "target": result["target"],
            "balance": (result.get("balance") or {}).get("method"),
        },
        "verdict": result["verdict"]["status"],
        "gates": {
            "thresholds": result["thresholds"],
            "privacy": cand.get("privacy_gate") if cand else None,
            "utility": cand.get("utility_gate") if cand else None,
        },
        "candidates": candidates,
        "libraries": library_versions(),
    }


# ------------------------------------------------------------------ HTML report
CSS = """
:root { --ink:#111; --muted:#555; --line:#d9d9d4; --ok:#1f7a4a; --bad:#b3362c; --warn:#9a6a00; }
* { box-sizing: border-box; }
body { font: 13px/1.55 "JetBrains Mono", ui-monospace, Menlo, Consolas, monospace;
  color: var(--ink);
  max-width: 920px; margin: 32px auto; padding: 0 24px; background: #fff; }
h1 { font-size: 20px; letter-spacing: .06em; margin: 0 0 4px; }
h2 { font-size: 13px; text-transform: uppercase; letter-spacing: .1em; color: var(--muted);
  border-bottom: 1px solid var(--line); padding-bottom: 4px; margin: 26px 0 10px; }
.meta { color: var(--muted); font-size: 12px; }
.verdict { border: 2px solid; border-left-width: 8px; padding: 14px 18px; margin: 18px 0; }
.verdict b { font-size: 18px; letter-spacing: .1em; }
.APPROVED { border-color: var(--ok); } .APPROVED b { color: var(--ok); }
.APPROVED_WITH_WARNINGS { border-color: var(--warn); }
.APPROVED_WITH_WARNINGS b { color: var(--warn); }
.REJECTED { border-color: var(--bad); } .REJECTED b { color: var(--bad); }
table { width: 100%; border-collapse: collapse; margin: 6px 0; }
th, td { border-bottom: 1px solid var(--line); padding: 5px 8px; text-align: left;
  vertical-align: top; }
th { font-weight: 600; } td.ok { color: var(--ok); } td.bad { color: var(--bad); }
td.na { color: var(--muted); }
code { word-break: break-all; }
ul { padding-left: 20px; margin: 6px 0; }
@media print {
  body { margin: 0; max-width: none; font-size: 11px; }
  h2 { break-after: avoid; } table, .verdict, li { break-inside: avoid; }
  a { color: inherit; text-decoration: none; }
}
@page { size: A4; margin: 16mm; }
"""


def _pct(x: float | None) -> str:
    return "—" if x is None else f"{x:.1%}"


def _num(x: float | None, digits: int = 3) -> str:
    return "—" if x is None else f"{x:.{digits}f}"


def _cell(check: dict[str, Any]) -> str:
    if not check["applicable"]:
        return '<td class="na">n/a</td>'
    cls = "ok" if check["passed"] else "bad"
    mark = "PASS" if check["passed"] else "FAIL"
    return f'<td class="{cls}">{mark} · {escape(fmt_value(check["check"], check["value"]))}</td>'


def _gates_table(result: dict[str, Any]) -> str:
    ran = [c for c in result["candidates"] if c["status"] == "ok"]
    if not ran:
        return "<p>No candidate finished.</p>"
    head = "".join(
        f"<th>{escape(c['label'])}{' (chosen)' if c['id'] == result['chosen'] else ''}</th>"
        for c in ran
    )
    rows = []
    for gate in ("privacy_gate", "utility_gate"):
        title = "Privacy gate" if gate == "privacy_gate" else "Utility gate"
        cells = "".join(
            f'<td class="{"ok" if c[gate]["passed"] else "bad"}">'
            f"<b>{'PASS' if c[gate]['passed'] else 'FAIL'}</b></td>"
            for c in ran
        )
        rows.append(f"<tr><th>{title}</th>{cells}</tr>")
        for i, check in enumerate(ran[0][gate]["checks"]):
            rule = f"{check['rule']} {fmt_value(check['check'], check['threshold'])}"
            cells = "".join(_cell(c[gate]["checks"][i]) for c in ran)
            rows.append(
                f"<tr><td>{escape(check['label'])} <span class='meta'>{escape(rule)}</span></td>"
                f"{cells}</tr>"
            )
    return f"<table><tr><th>Check · threshold</th>{head}</tr>{''.join(rows)}</table>"


def build_report_html(
    result: dict[str, Any],
    fidelity: dict[str, Any] | None,
    explanation: list[str],
    provenance: dict[str, Any],
) -> str:
    """Self-contained, print-friendly HTML report. Contains no rows and no category values."""
    v = result["verdict"]
    cand = explained_candidate(result)
    m = (cand or {}).get("metrics", {})
    reasons = "".join(f"<li>{escape(r)}</li>" for r in v["reasons"][:3])
    fixes = "".join(f"<li>{escape(f)}</li>" for f in v.get("fixes", []))
    fixes_html = f"<p><b>How to fix</b></p><ul>{fixes}</ul>" if fixes else ""
    gen = provenance["generation"]
    eps = "—" if gen["epsilon"] is None else f"{gen['epsilon']:g}"

    if fidelity:
        s = fidelity["summary"]
        worst = "".join(
            f"<tr><td>{escape(w['column'])}</td><td>{w['metric'].upper()}</td>"
            f"<td>{_pct(w['similarity'])}</td></tr>"
            for w in fidelity["worst_columns"]
        )
        corr = fidelity.get("correlation")
        corr_txt = (
            f"<p>Correlations: mean absolute difference {corr['mean_abs_difference']:.3f}, largest "
            f"{corr['max_abs_difference']:.3f} ({escape(corr['worst_pair'][0])} × "
            f"{escape(corr['worst_pair'][1])}).</p>"
            if corr
            else ""
        )
        fid_html = (
            "<table><tr><th>Overall</th><th>Numbers &amp; dates (1 − KS)</th>"
            "<th>Categories (1 − TVD)</th><th>Correlations</th><th>Columns compared</th></tr>"
            f"<tr><td>{_pct(s['overall'])}</td><td>{_pct(s['numeric_ks_similarity'])}</td>"
            f"<td>{_pct(s['categorical_tvd_similarity'])}</td><td>{_pct(s['correlation_similarity'])}</td>"
            f"<td>{s['columns_compared']}</td></tr></table>{corr_txt}"
            "<p><b>Least faithful columns</b></p><table><tr><th>Column</th><th>Metric</th>"
            f"<th>Similarity</th></tr>{worst}</table>"
        )
    else:
        fid_html = "<p>No synthetic table was released, so there is no fidelity comparison.</p>"

    if m.get("utility_ratio") is not None:
        util_html = (
            "<table><tr><th>Task</th><th>Metric</th><th>TRTR (real → real)</th>"
            "<th>TSTR (synthetic → real)</th><th>Ratio</th></tr>"
            f"<tr><td>{escape(str(m['task']))}</td><td>{escape(str(m['metric']))}</td>"
            f"<td>{_num(m['trtr'])}</td><td>{_num(m['tstr'])}</td><td>{_pct(m['utility_ratio'])}</td>"
            "</tr></table><p class='meta'>Both models are the same logistic/ridge model, tested on "
            "the same real hold-out rows the generators never saw.</p>"
        )
    else:
        util_html = "<p>No target was selected, so downstream utility was not measured.</p>"

    explain_html = "".join(f"<li>{escape(x)}</li>" for x in explanation)
    limits = "".join(f"<li>{escape(x)}</li>" for x in LIMITS)
    p_in, p_out = provenance["input"], provenance["output"]
    libs = ", ".join(f"{k} {escape(v)}" for k, v in provenance["libraries"].items())
    notes = "".join(f"<li>{escape(n)}</li>" for n in result.get("notes", []))
    commit = escape(str(provenance["service"]["git_commit"] or "unknown"))
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>SynthGuard synthetic data report</title>
<style>{CSS}</style></head><body>
<h1>SYNTHGUARD · SYNTHETIC DATA REPORT</h1>
<div class="meta">{escape(provenance["created_utc"])} · preset {escape(result["preset"]["label"])}
 · target {escape(str(result["target"] or "none"))}</div>
<div class="verdict {escape(v["status"])}"><b>{escape(v["status"].replace("_", " "))}</b>
<ul>{reasons}</ul>{fixes_html}</div>
<h2>Gates</h2>{_gates_table(result)}
<h2>Fidelity highlights</h2>{fid_html}
<h2>Utility (training on synthetic vs real)</h2>{util_html}
<h2>What this means</h2><ul>{explain_html}</ul>
<h2>How it was made</h2>
<table><tr><th>Engine</th><th>ε</th><th>Seed</th><th>Rows</th><th>Hold-out</th></tr>
<tr><td>{escape(str(gen["engine"]))}</td><td>{eps}</td><td>{gen["seed"]}</td>
<td>{gen["rows_requested"]:,}</td><td>{gen["holdout_share"]:.0%}</td></tr></table><ul>{notes}</ul>
<h2>Limits</h2><ul>{limits}</ul>
<h2>Provenance</h2>
<table><tr><th>Input SHA-256</th><td><code>{p_in["sha256"]}</code>
 ({p_in["rows"]:,} × {p_in["columns"]})</td></tr>
<tr><th>Output SHA-256</th><td><code>{p_out["sha256"] or "not released"}</code></td></tr>
<tr><th>Service commit</th><td><code>{commit}</code></td></tr>
<tr><th>Libraries</th><td>{libs}</td></tr></table>
<p class="meta">Print this page or use “Save as PDF” in the browser for a PDF copy.</p>
</body></html>"""


def build_bundle(csv_content: str, report_html: str, provenance: dict[str, Any]) -> bytes:
    """Zip (in memory) with the synthetic CSV, the report and provenance.json."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in zip(
            BUNDLE_FILES, (csv_content, report_html, json.dumps(provenance, indent=2)), strict=True
        ):
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(info, data)
    return buf.getvalue()


def attach_outputs(
    result: dict[str, Any],
    real: pd.DataFrame,
    input_bytes: bytes,
    created: datetime | None = None,
) -> dict[str, Any]:
    """Add fidelity, explanation, provenance and report_html to a run_generation result."""
    cand = explained_candidate(result)
    fidelity = None
    if result.get("csv_content"):
        synth = pd.read_csv(io.StringIO(result["csv_content"]))
        fidelity = compare(real, synth, result["target"])
    explanation = (
        explain_results(cand.get("metrics"), cand, fidelity)
        if cand and cand.get("status") == "ok"
        else list(result["verdict"]["reasons"])
    )
    provenance = build_provenance(result, input_bytes, real.shape, created)
    result.update(
        fidelity=fidelity,
        explanation=explanation,
        provenance=provenance,
        report_html=build_report_html(result, fidelity, explanation, provenance),
    )
    return result
