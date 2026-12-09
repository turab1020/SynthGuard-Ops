"""Exports: PDF report and a runnable ML project (scripts, notebook, requirements, model).

The project export contains only the *synthetic* table, never the user's real rows.
"""

from __future__ import annotations

import io
import json
import zipfile
from datetime import UTC, datetime
from typing import Any

import joblib
import pandas as pd

from synthguard.studio.automl import LABELS, fit_final

PDF_TABLE_ROWS = 40


def pdf_available() -> bool:
    try:
        import reportlab  # noqa: F401
    except Exception:
        return False
    return True


def build_pdf(payload: dict[str, Any]) -> bytes:
    """Render a generic report payload to PDF.

    payload = {title, subtitle?, verdict?, facts: [[k, v]], tables: [{title, columns, rows}],
    paragraphs: [{title?, text}]}. Everything is plain text; nothing is read from disk.
    """
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    def esc(x: Any) -> str:
        return str(x).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    styles = getSampleStyleSheet()
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf, pagesize=A4, leftMargin=16 * mm, rightMargin=16 * mm, topMargin=14 * mm,
        bottomMargin=14 * mm, title=str(payload.get("title", "SynthGuard-Ops report")),
    )  # fmt: skip
    story: list[Any] = [
        Paragraph(esc(payload.get("title", "SynthGuard-Ops report")), styles["Title"])
    ]
    if payload.get("subtitle"):
        story.append(Paragraph(esc(payload["subtitle"]), styles["Normal"]))
    if payload.get("verdict"):
        story += [
            Spacer(1, 6),
            Paragraph(f"<b>Verdict: {esc(payload['verdict'])}</b>", styles["Heading2"]),
        ]
    if payload.get("facts"):
        data = [[esc(k), esc(v)] for k, v in payload["facts"]]
        t = Table(data, colWidths=[55 * mm, 115 * mm])
        t.setStyle(
            TableStyle(
                [
                    ("FONTSIZE", (0, 0), (-1, -1), 9),
                    ("TEXTCOLOR", (0, 0), (0, -1), colors.grey),
                    ("LINEBELOW", (0, 0), (-1, -1), 0.25, colors.lightgrey),
                ]
            )
        )
        story += [Spacer(1, 6), t]
    for block in payload.get("paragraphs", []):
        if block.get("title"):
            story.append(Paragraph(esc(block["title"]), styles["Heading3"]))
        story.append(Paragraph(esc(block.get("text", "")), styles["Normal"]))
        story.append(Spacer(1, 4))
    for tbl in payload.get("tables", []):
        story += [Spacer(1, 6), Paragraph(esc(tbl.get("title", "")), styles["Heading3"])]
        cols = [esc(c) for c in tbl.get("columns", [])]
        rows = [[esc(v) for v in r] for r in tbl.get("rows", [])[:PDF_TABLE_ROWS]]
        if not cols:
            continue
        width = 178 * mm / len(cols)
        t = Table([cols, *rows], colWidths=[width] * len(cols), repeatRows=1)
        t.setStyle(
            TableStyle(
                [
                    ("FONTSIZE", (0, 0), (-1, -1), 8),
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f2937")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("GRID", (0, 0), (-1, -1), 0.25, colors.lightgrey),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ]
            )
        )
        story.append(t)
    story += [
        Spacer(1, 10),
        Paragraph(
            f"Generated {datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')} by SynthGuard-Ops. "
            "Privacy checks are empirical risk estimates, not guarantees.",
            styles["Italic"],
        ),
    ]
    doc.build(story)
    return buf.getvalue()


_TRAIN_PY = '''"""Train {label} on the synthetic table and (optionally) test on your own real CSV.

    python train.py                       # fit on data/synthetic.csv, save model.joblib
    python train.py --real my_real.csv    # also report held-out scores on real rows
"""

import argparse
import json

import joblib
import pandas as pd
{imports}

TARGET = {target!r}
TASK = {task!r}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", help="optional real CSV with the same columns to evaluate on")
    args = ap.parse_args()
    synth = pd.read_csv("data/synthetic.csv")
    model = joblib.load("model.joblib")
    print("Loaded the model trained on synthetic data:", type(model.named_steps["model"]).__name__)
    if args.real:
        real = pd.read_csv(args.real).dropna(subset=[TARGET])
        x = real.drop(columns=[TARGET])
        classes = json.load(open("metrics.json"))["classes"]
        pred = model.predict(x)
        if TASK == "classification":
            from sklearn.metrics import accuracy_score, f1_score
            y = real[TARGET].astype(str)
            labels = [classes[int(i)] for i in pred]
            print("accuracy", round(accuracy_score(y, labels), 4))
            print("f1 (weighted)", round(f1_score(y, labels, average="weighted"), 4))
        else:
            from sklearn.metrics import r2_score
            print("R2", round(r2_score(real[TARGET].astype(float), pred), 4))


if __name__ == "__main__":
    main()
'''

_PREDICT_PY = '''"""Predict: python predict.py new_rows.csv > predictions.csv"""

import json
import sys

import joblib
import pandas as pd

TASK = {task!r}


def main() -> None:
    model = joblib.load("model.joblib")
    meta = json.load(open("metrics.json"))
    rows = pd.read_csv(sys.argv[1])[meta["features"]]
    pred = model.predict(rows)
    out = rows.copy()
    if TASK == "classification":
        proba = model.predict_proba(rows)
        out["prediction"] = [meta["classes"][int(i)] for i in pred]
        out["confidence"] = proba.max(axis=1).round(4)
    else:
        out["prediction"] = pred
    out.to_csv(sys.stdout, index=False)


if __name__ == "__main__":
    main()
'''


def _notebook(target: str, task: str, label: str) -> dict[str, Any]:
    def code(src: str) -> dict[str, Any]:
        return {
            "cell_type": "code",
            "metadata": {},
            "execution_count": None,
            "outputs": [],
            "source": src.splitlines(True),
        }

    def md(src: str) -> dict[str, Any]:
        return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(True)}

    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}
        },
        "cells": [
            md(
                f"# SynthGuard-Ops project\nTarget `{target}` ({task}). Model: **{label}**, trained on synthetic data."  # noqa: E501
            ),
            code(
                "import json, joblib, pandas as pd\nsynth = pd.read_csv('data/synthetic.csv')\nsynth.head()"  # noqa: E501
            ),
            code("meta = json.load(open('metrics.json'))\nmeta['scores']"),
            code("model = joblib.load('model.joblib')\nmodel"),
            code("rows = synth[meta['features']].head(10)\nmodel.predict(rows)"),
            md(
                "To test on your own real data, load it with the same columns and compare predictions to the target."  # noqa: E501
            ),
        ],
    }


def build_project_zip(
    synthetic: pd.DataFrame,
    target: str,
    model_name: str,
    result: dict[str, Any] | None = None,
    params: dict[str, Any] | None = None,
) -> bytes:
    """Zip: data/synthetic.csv, model.joblib, train.py, predict.py, requirements.txt,
    project.ipynb, metrics.json, README.md. No real rows."""
    pipe, info = fit_final(synthetic, target, model_name, params)
    label = LABELS.get(model_name, model_name)
    meta = {
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "target": target,
        "task": info["task"],
        "model": model_name,
        "features": info["features"],
        "classes": info["classes"],
        "params": params or {},
        "scores": (result or {}).get("best"),
        "models": (result or {}).get("models"),
    }
    imports = (
        "import xgboost  # noqa: F401  (needed to load the model)"
        if model_name == "xgboost"
        else ""
    )
    req = ["scikit-learn", "pandas", "numpy", "joblib"] + (
        ["xgboost"] if model_name == "xgboost" else []
    )
    readme = (
        f"# SynthGuard-Ops exported project\n\nModel: **{label}** ({info['task']}), target `{target}`.\n"  # noqa: E501
        "Trained only on the synthetic table in `data/synthetic.csv`.\n\n"
        "```\npip install -r requirements.txt\npython train.py --real your_real.csv\n"
        "python predict.py new_rows.csv > predictions.csv\n```\n\n"
        "Synthetic data lowers privacy risk but does not remove it; the privacy checks are "
        "empirical estimates, not guarantees.\n"
    )
    mem = io.BytesIO()
    model_bytes = io.BytesIO()
    joblib.dump(pipe, model_bytes)
    with zipfile.ZipFile(mem, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("data/synthetic.csv", synthetic.to_csv(index=False))
        z.writestr("model.joblib", model_bytes.getvalue())
        z.writestr(
            "train.py",
            _TRAIN_PY.format(label=label, imports=imports, target=target, task=info["task"]),
        )
        z.writestr("predict.py", _PREDICT_PY.format(task=info["task"]))
        z.writestr("requirements.txt", "\n".join(req) + "\n")
        z.writestr("project.ipynb", json.dumps(_notebook(target, info["task"], label), indent=1))
        z.writestr("metrics.json", json.dumps(meta, indent=2, default=str))
        z.writestr("README.md", readme)
    return mem.getvalue()
