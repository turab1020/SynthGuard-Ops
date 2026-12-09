"""ML Studio tab: feature engineering -> AutoML (real vs synthetic) -> explain -> export.

Works on the table from CSV Studio (`custom_real_df`, `custom_csv_bytes`, target `cfg_target`) and
the synthetic table CSV Studio produced (`gen_result` or `custom_synth_result`). Privacy approval
stays in CSV Studio; this tab only measures usefulness and exports results.
"""

from __future__ import annotations

import io
from pathlib import Path

import altair as alt
import pandas as pd
import requests
import streamlit as st
from components.charts import CREAM, GREEN_ACCENT, MUTED, RED_ACCENT, STEEL_LIGHT
from components.connection import get_api
from components.html import label

from views import csv_studio, dataset_lab, generation

SS = st.session_state
TAB_NAME = "ML Studio (Features · AutoML · Explain)"
RESULT_KEYS = ("studio_suggest", "studio_result", "studio_error", "studio_pdf", "studio_zip")
SERIES_COLORS = alt.Scale(
    domain=["Real-trained", "Synthetic-trained"], range=[STEEL_LIGHT, GREEN_ACCENT]
)


def available(caps: dict) -> bool:
    return bool(caps.get("studio"))


def _synthetic_csv() -> str | None:
    if SS.get("studio_uploaded_synth_csv"):
        return SS["studio_uploaded_synth_csv"]
    # only results generated from the table that is active now (a stale one would compare
    # synthetic rows of one table against the real rows of another)
    for res in (generation.current_result(), SS.get("custom_synth_result")):
        if res and res.get("csv_content"):
            return res["csv_content"]
    return None


def _note(text: str) -> None:
    st.html(f'<div class="sg-note">{text}</div>')


def _empty(text: str) -> None:
    st.html(f'<div class="sg-card empty">{text}</div>')


def _target_picker(df: pd.DataFrame, key: str) -> str | None:
    options = [str(c) for c in df.columns]
    wanted = SS.get("cfg_target") or (SS.get("lab_profile") or {}).get("target")
    idx = options.index(wanted) if wanted in options else len(options) - 1
    return st.selectbox("Target column", options=options, index=idx, key=key)


# ------------------------------------------------------------------ 1 · feature engineering
def _features(base: str, df: pd.DataFrame) -> None:
    with st.container(key="card_studio_fe"):
        st.html(
            label(
                "Feature engineering & selection", "SUGGESTIONS · NOTHING APPLIED UNTIL YOU ACCEPT"
            )
        )
        target = _target_picker(df, key="studio_target_fe")
        if st.button("Analyse features", type="primary", key="studio_fe_run"):
            try:
                with st.spinner("Scoring columns …"):
                    SS["studio_suggest"] = get_api(base).studio_suggest(
                        SS["custom_csv_bytes"], target, SS.get("custom_csv_name", "dataset.csv")
                    )
                SS["studio_suggest_target"] = target
            except (ValueError, requests.RequestException) as exc:
                st.error(f"Could not analyse the table: {exc}")
    sug = SS.get("studio_suggest")
    if not sug:
        _empty(
            "PRESS ANALYSE FEATURES · new feature ideas, columns to drop, encoding and split advice"
        )
        return
    task = sug.get("task") or "no target"
    split = sug["split"]
    _note(
        f"<b>Task:</b> {task} · <b>Recommended split:</b> {split['strategy'].replace('_', ' ')} "
        f"({int(split['test_share'] * 100)}% test). {split['reason']}"
    )
    left, right = st.columns(2)
    chosen_ops: list[dict] = []
    with left, st.container(key="card_studio_new"):
        st.html(label("New features", f"{len(sug['new_features'])} SUGGESTED"))
        if not sug["new_features"]:
            st.caption("No useful new features found.")
        for i, f in enumerate(sug["new_features"]):
            name = f"{f['op'].replace('_', ' ')}: {' / '.join(f['columns'])}"
            if st.checkbox(name, value=True, key=f"fe_new_{i}", help=f["reason"]):
                chosen_ops.append({"op": f["op"], "columns": f["columns"]})
    with right, st.container(key="card_studio_drop"):
        st.html(label("Columns to drop", f"{len(sug['drop'])} SUGGESTED"))
        if not sug["drop"]:
            st.caption("Nothing looks redundant or low-value.")
        drops = [
            d["column"]
            for i, d in enumerate(sug["drop"])
            if st.checkbox(f"{d['column']} — {d['reason']}", value=True, key=f"fe_drop_{i}")
        ]
        if drops:
            chosen_ops.append({"op": "drop", "columns": drops})

    if sug["selection"]:
        with st.container(key="card_studio_importance"):
            st.html(label("Feature importance", "MUTUAL INFORMATION WITH THE TARGET"))
            data = pd.DataFrame(sug["selection"])
            chart = (
                alt.Chart(data)
                .mark_bar()
                .encode(
                    x=alt.X("importance:Q", title="mutual information"),
                    y=alt.Y("column:N", sort="-x", title=None),
                    color=alt.Color(
                        "verdict:N",
                        scale=alt.Scale(
                            domain=["keep", "low value"], range=[GREEN_ACCENT, RED_ACCENT]
                        ),
                        legend=alt.Legend(title=None),
                    ),
                    tooltip=["column", "importance", "relative", "verdict"],
                )
                .properties(height=max(120, 24 * len(data)))
            )
            st.altair_chart(chart, width="stretch")
    c1, c2, c3 = st.columns(3)
    with c1, st.container(key="card_studio_enc"):
        st.html(label("Encoding", "AUTOMATIC IN AUTOML"))
        st.dataframe(pd.DataFrame(sug["encoding"]), width="stretch", hide_index=True)
    with c2, st.container(key="card_studio_scale"):
        st.html(label("Scaling", "AUTOMATIC IN AUTOML"))
        st.dataframe(pd.DataFrame(sug["scaling"]), width="stretch", hide_index=True)
    with c3, st.container(key="card_studio_corr"):
        st.html(label("Highly correlated", "|r| ≥ 0.80"))
        if sug["correlated_pairs"]:
            st.dataframe(pd.DataFrame(sug["correlated_pairs"]), width="stretch", hide_index=True)
        else:
            st.caption("No strongly correlated pairs.")

    a, b = st.columns(2)
    if a.button(
        f"Apply {len(chosen_ops)} change(s) to the active table",
        disabled=not chosen_ops,
        width="stretch",
        key="studio_fe_apply",
    ):
        try:
            out = get_api(base).studio_apply(
                SS["custom_csv_bytes"], chosen_ops, SS.get("custom_csv_name", "dataset.csv")
            )
            dataset_lab._set_active(
                out["csv_content"].encode(), SS.get("custom_csv_name", "dataset.csv")
            )
            for key in RESULT_KEYS:
                SS.pop(key, None)
            SS["studio_fe_log"] = out["change_log"]
            st.rerun()
        except (ValueError, requests.RequestException) as exc:
            st.error(f"Could not apply the changes: {exc}")
    original = SS.get("studio_original")
    if b.button(
        "Undo (restore the uploaded table)",
        disabled=original is None,
        width="stretch",
        key="studio_fe_undo",
    ):
        dataset_lab._set_active(original["bytes"], original["name"])
        for key in ("studio_fe_log", *RESULT_KEYS):
            SS.pop(key, None)
        st.rerun()
    if SS.get("studio_fe_log"):
        _note(
            "Applied: "
            + " ".join(SS["studio_fe_log"])
            + " <b>Regenerate the synthetic data in CSV Studio.</b>"
        )


# ------------------------------------------------------------------ 2 · AutoML
def _curve_chart(curves: dict, kind: str) -> alt.Chart:
    rows = []
    for who, name in (("real", "Real-trained"), ("synthetic", "Synthetic-trained")):
        for x, y in curves[kind][who]:
            rows.append({"x": x, "y": y, "Model": name})
    xt, yt = (
        ("False positive rate", "True positive rate") if kind == "roc" else ("Recall", "Precision")
    )
    chart = (
        alt.Chart(pd.DataFrame(rows))
        .mark_line(interpolate="step-after")
        .encode(
            x=alt.X("x:Q", title=xt, scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("y:Q", title=yt, scale=alt.Scale(domain=[0, 1])),
            color=alt.Color(
                "Model:N", scale=SERIES_COLORS, legend=alt.Legend(title=None, orient="bottom")
            ),
        )
        .properties(height=260)
    )
    if kind == "roc":
        diag = (
            alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]}))
            .mark_line(strokeDash=[4, 4], color=MUTED)
            .encode(x="x:Q", y="y:Q")
        )
        return chart + diag
    return chart


def _confusion(labels: list[str], real: list[list[int]], synth: list[list[int]]) -> None:
    for col, title, m in zip(
        st.columns(2), ("Real-trained", "Synthetic-trained"), (real, synth), strict=True
    ):
        rows = [
            {"Actual": labels[i], "Predicted": labels[j], "Count": m[i][j]}
            for i in range(len(labels))
            for j in range(len(labels))
        ]
        base = alt.Chart(pd.DataFrame(rows)).encode(
            x=alt.X("Predicted:N", sort=labels), y=alt.Y("Actual:N", sort=labels)
        )
        heat = base.mark_rect().encode(
            color=alt.Color("Count:Q", scale=alt.Scale(scheme="blues"), legend=None)
        )
        # dark text on the light cells, light text on the dark ones (readable at both ends)
        half = max(max(r) for r in m) / 2 if m else 0
        text = base.mark_text().encode(
            text="Count:Q",
            color=alt.condition(alt.datum.Count > half, alt.value(CREAM), alt.value("#1b1f24")),
        )
        col.caption(title)
        col.altair_chart((heat + text).properties(height=200), width="stretch")


def _scores_table(res: dict) -> pd.DataFrame:
    pm = res["primary_metric"]
    rows = []
    for m in res["models"]:
        row = {"Model": m["label"] + (" ★ tuned" if m["tuned"] else "")}
        for k, v in m["real"].items():
            row[f"Real {k}"] = v
        row[f"Synthetic {pm}"] = m["synthetic"].get(pm)
        row["Retained"] = f"{m['retained'] * 100:.0f}%"
        rows.append(row)
    return pd.DataFrame(rows)


def _automl(base: str, df: pd.DataFrame, synth_csv: str | None) -> None:
    if synth_csv is None:
        _empty("GENERATE SYNTHETIC DATA FIRST · open CSV Studio, run Generate & Audit, then return")
        return
    with st.container(key="card_studio_automl"):
        st.html(label("AutoML · real vs synthetic training", "SAME MODELS · SAME REAL HOLD-OUT"))
        target = _target_picker(df, key="studio_target_automl")
        tune = st.checkbox(
            "Also search better hyperparameters for the best model (slower)", key="studio_tune"
        )
        _note(
            "Each model is trained on real rows and, with identical settings, on the synthetic "
            "table, then both are tested on real rows neither saw. The gap is what synthesis cost."
        )
        if st.button("Train & compare models", type="primary", key="studio_train_run"):
            try:
                with st.spinner("Training models on real and synthetic data …"):
                    SS["studio_result"] = get_api(base).studio_train(
                        SS["custom_csv_bytes"], synth_csv.encode(), target or "", tune=tune
                    )
                SS.pop("studio_error", None)
                for k in ("studio_pdf", "studio_zip"):
                    SS.pop(k, None)
            except (ValueError, requests.RequestException) as exc:
                SS["studio_error"] = f"Training failed: {exc}"
    if SS.get("studio_error"):
        st.error(SS["studio_error"])
    res = SS.get("studio_result")
    if not res:
        _empty("NO MODELS YET · press TRAIN & COMPARE")
        return
    best = res["best"]
    pm = res["primary_metric"].upper().replace("_", "-")
    k1, k2, k3, k4 = st.columns(4)
    for col, name, val, sub in (
        (k1, "Best model", best["label"], res["task"]),
        (k2, f"Real-trained {pm}", f"{best['real_score']:.3f}", "real hold-out"),
        (k3, f"Synthetic-trained {pm}", f"{best['synthetic_score']:.3f}", "same hold-out"),
        (k4, "Retained utility", f"{best['retained'] * 100:.0f}%", best["rating"]),
    ):
        col.html(
            f'<div class="sg-kpi">{label(name)}<div class="sg-kpi-val" style="font-size:1.4rem">{val}</div>'  # noqa: E501
            f'<div class="sg-foot"><span>{sub}</span></div></div>'
        )
    with st.container(key="card_studio_models"):
        st.html(
            label("Model comparison", f"{len(res['models'])} MODELS · SORTED BY REAL-TRAINED {pm}")
        )
        st.dataframe(_scores_table(res), width="stretch", hide_index=True)
        chart_df = pd.DataFrame(
            [
                {
                    "Model": m["label"],
                    "Model data": "Real-trained",
                    "score": m["real"].get(res["primary_metric"]),
                }
                for m in res["models"]
            ]
            + [
                {
                    "Model": m["label"],
                    "Model data": "Synthetic-trained",
                    "score": m["synthetic"].get(res["primary_metric"]),
                }
                for m in res["models"]
            ]
        )
        st.altair_chart(
            alt.Chart(chart_df)
            .mark_bar()
            .encode(
                x=alt.X("Model:N", title=None, axis=alt.Axis(labelAngle=-20)),
                xOffset="Model data:N",
                y=alt.Y("score:Q", title=pm),
                color=alt.Color(
                    "Model data:N",
                    scale=alt.Scale(
                        domain=["Real-trained", "Synthetic-trained"],
                        range=[STEEL_LIGHT, GREEN_ACCENT],
                    ),
                    legend=alt.Legend(title=None, orient="bottom"),
                ),
                tooltip=["Model", "Model data", "score"],
            )
            .properties(height=280),
            width="stretch",
        )
    if res.get("tuning"):
        t = res["tuning"]
        _note(
            f"<b>Hyperparameter search</b> on {t['model']}: {t['params']} · real {pm} "
            f"{t['real_before']} → {t['real_after']}"
            + ("" if t.get("applied") else " (not better, kept the defaults)")
        )
    if res.get("curves"):
        a, b = st.columns(2)
        with a, st.container(key="card_studio_roc"):
            st.html(label("ROC curve", "REAL HOLD-OUT"))
            st.altair_chart(_curve_chart(res["curves"], "roc"), width="stretch")
        with b, st.container(key="card_studio_pr"):
            st.html(label("Precision–recall curve", "REAL HOLD-OUT"))
            st.altair_chart(_curve_chart(res["curves"], "pr"), width="stretch")
    if res.get("confusion"):
        with st.container(key="card_studio_cm"):
            st.html(label("Confusion matrices", "BEST MODEL · REAL HOLD-OUT"))
            _confusion(
                res["confusion"]["labels"], res["confusion"]["real"], res["confusion"]["synthetic"]
            )
    if res.get("regression_scatter"):
        sc = res["regression_scatter"]
        data = pd.DataFrame(
            {"Actual": sc["actual"] * 2, "Predicted": sc["real"] + sc["synthetic"],
             "Model": ["Real-trained"] * len(sc["actual"]) + ["Synthetic-trained"] * len(sc["actual"])}  # noqa: E501
        )  # fmt: skip
        with st.container(key="card_studio_scatter"):
            st.html(label("Predicted vs actual", "REAL HOLD-OUT"))
            st.altair_chart(
                alt.Chart(data)
                .mark_circle(opacity=0.5)
                .encode(
                    x="Actual:Q",
                    y="Predicted:Q",
                    color=alt.Color(
                        "Model:N",
                        scale=SERIES_COLORS,
                        legend=alt.Legend(title=None, orient="bottom"),
                    ),
                )
                .properties(height=300),
                width="stretch",
            )


# ------------------------------------------------------------------ 3 · explain
def _explain() -> None:
    res = SS.get("studio_result")
    if not res:
        _empty("TRAIN MODELS FIRST · explanations are built from the AutoML result")
        return
    with st.container(key="card_studio_explainer"):
        st.html(label("In plain language", "AI PERFORMANCE EXPLAINER · RULE-BASED, OFFLINE"))
        for line in res["explanation"]:
            st.markdown(f"- {line}")
    with st.container(key="card_studio_recs"):
        st.html(label("Which model should I use?", "FROM THE MEASURED SCORES"))
        for r in res["recommendation"]:
            st.markdown(f"**{r['model']}** — {r['why']}")
    left, right = st.columns(2)
    with left, st.container(key="card_studio_shap"):
        shap = res.get("shap")
        st.html(label("SHAP · what drives predictions", shap["model"].upper() if shap else "N/A"))
        if shap:
            data = pd.DataFrame(shap["rows"])
            st.altair_chart(
                alt.Chart(data)
                .mark_bar(color=STEEL_LIGHT)
                .encode(
                    x=alt.X("mean_abs_shap:Q", title="mean |SHAP value|"),
                    y=alt.Y("feature:N", sort="-x", title=None),
                    tooltip=["feature", "mean_abs_shap"],
                )
                .properties(height=max(120, 26 * len(data))),
                width="stretch",
            )
        else:
            st.caption("SHAP is available for tree and linear models; see permutation importance.")
    with right, st.container(key="card_studio_perm"):
        imp = res.get("importance")
        st.html(label("Feature importance", "PERMUTATION · REAL VS SYNTHETIC-TRAINED"))
        if imp and imp["rows"]:
            long = pd.DataFrame(imp["rows"]).melt(
                "feature", var_name="Model", value_name="drop in score"
            )
            long["Model"] = long["Model"].map(
                {"real": "Real-trained", "synthetic": "Synthetic-trained"}
            )
            st.altair_chart(
                alt.Chart(long)
                .mark_bar()
                .encode(
                    y=alt.Y("feature:N", sort="-x", title=None),
                    x=alt.X("drop in score:Q"),
                    yOffset="Model:N",
                    color=alt.Color(
                        "Model:N",
                        scale=SERIES_COLORS,
                        legend=alt.Legend(title=None, orient="bottom"),
                    ),
                )
                .properties(height=max(160, 40 * len(imp["rows"]))),
                width="stretch",
            )
            _note(
                "If both models rank features alike, the synthetic data kept the same relationships."  # noqa: E501
            )


# ------------------------------------------------------------------ 4 · export
def _pdf_payload(res: dict) -> dict:
    gen = SS.get("gen_result") or {}
    pm = res["primary_metric"]
    facts = [
        ["Dataset", str(SS.get("custom_csv_name", "dataset.csv"))],
        ["Target", f"{res['target']} ({res['task']})"],
        ["Best model", res["best"]["label"]],
        [f"Real-trained {pm}", str(res["best"]["real_score"])],
        [f"Synthetic-trained {pm}", str(res["best"]["synthetic_score"])],
        ["Retained utility", f"{res['best']['retained'] * 100:.0f}% ({res['best']['rating']})"],
    ]
    if gen.get("chosen"):
        facts.append(["Chosen generator", str(gen["chosen"])])
    tables = [
        {
            "title": "Model comparison",
            "columns": ["Model", f"Real {pm}", f"Synthetic {pm}", "Retained"],
            "rows": [
                [
                    m["label"],
                    m["real"].get(pm),
                    m["synthetic"].get(pm),
                    f"{m['retained'] * 100:.0f}%",
                ]
                for m in res["models"]
            ],
        }
    ]
    if (res.get("shap") or {}).get("rows"):
        tables.append(
            {
                "title": "Top features (mean |SHAP|)",
                "columns": ["Feature", "Mean |SHAP|"],
                "rows": [[r["feature"], r["mean_abs_shap"]] for r in res["shap"]["rows"]],
            }
        )
    verdict = gen.get("verdict")
    verdict_text = verdict.get("status") if isinstance(verdict, dict) else verdict
    return {
        "title": "SynthGuard-Ops · Synthetic data & ML report",
        "subtitle": "Usefulness of the synthetic data for machine learning",
        "verdict": str(verdict_text) if verdict_text else None,
        "facts": facts,
        "tables": tables,
        "paragraphs": [{"title": "In plain language", "text": " ".join(res["explanation"])}]
        + [
            {"title": "Notes", "text": n}
            for n in (gen.get("notes") or [])[:5]
            if isinstance(n, str)
        ],
    }


def _export(base: str, synth_csv: str | None, pdf: bool = True) -> None:
    res = SS.get("studio_result")
    if not res or synth_csv is None:
        _empty("TRAIN MODELS FIRST · then download the report, the data and a runnable project")
        return
    stem = Path(SS.get("custom_csv_name", "dataset.csv")).stem
    with st.container(key="card_studio_export"):
        st.html(label("Reports & exports", "NO REAL ROWS ARE EXPORTED"))
        a, b, c = st.columns(3)
        a.download_button(
            "Synthetic CSV",
            synth_csv,
            f"synthetic_{stem}.csv",
            "text/csv",
            width="stretch",
            key="studio_csv_dl",
        )
        if not pdf:
            b.button(
                "PDF report (needs the demo stack)", disabled=True, width="stretch",
                key="studio_pdf_off",
            )  # fmt: skip
        elif b.button("Build PDF report", width="stretch", key="studio_pdf_build"):
            try:
                SS["studio_pdf"] = get_api(base).studio_pdf(_pdf_payload(res))
            except (ValueError, requests.RequestException) as exc:
                st.error(f"Could not build the PDF: {exc}")
        if SS.get("studio_pdf"):
            b.download_button(
                "Download PDF", SS["studio_pdf"], f"report_{stem}.pdf", "application/pdf",
                type="primary", width="stretch", key="studio_pdf_dl",
            )  # fmt: skip
        if c.button("Build ML project (zip)", width="stretch", key="studio_zip_build"):
            try:
                with st.spinner("Training the final model and packaging …"):
                    tuned = (
                        (res.get("tuning") or {}).get("params")
                        if (res.get("tuning") or {}).get("applied")
                        else {}
                    )
                    SS["studio_zip"] = get_api(base).studio_project(
                        synth_csv.encode(), res["target"], res["best"]["name"], tuned or {}, res
                    )
            except (ValueError, requests.RequestException) as exc:
                st.error(f"Could not build the project: {exc}")
        if SS.get("studio_zip"):
            c.download_button(
                "Download project.zip", SS["studio_zip"], f"synthguard_project_{stem}.zip",
                "application/zip", type="primary", width="stretch", key="studio_zip_dl",
            )  # fmt: skip
        _note(
            "The project zip holds the synthetic CSV, a model trained on it, <code>train.py</code>, "  # noqa: E501
            "<code>predict.py</code>, a Jupyter notebook and <code>requirements.txt</code>."
        )


def _context() -> dict:
    """What the assistant may read: summaries only, never rows."""
    gen = SS.get("gen_result") or {}
    res = SS.get("studio_result")
    prof = SS.get("lab_profile") or {}
    keys = ("best", "primary_metric", "explanation", "recommendation")
    return {
        "health": prof.get("health"),
        "verdict": gen.get("verdict"),
        "target": SS.get("cfg_target") or prof.get("target"),
        "task": (res or {}).get("task"),
        "training": {k: res[k] for k in keys} if res else None,
        "error": SS.get("studio_error") or SS.get("gen_error") or SS.get("lab_error"),
    }


ASSISTANT_QUESTIONS = (
    "Why did privacy fail?",
    "How good is my data?",
    "Which model should I use?",
    "How useful is the synthetic data?",
    "What should I do next?",
)


def _assistant(base: str) -> None:
    """Offline Q&A about the data, privacy result, models and errors."""
    with st.expander("Ask the assistant (offline, rule-based)", expanded=False):
        _note("Answers use your current results only. Nothing is sent to an AI service.")
        asked = None
        for col, q in zip(st.columns(len(ASSISTANT_QUESTIONS)), ASSISTANT_QUESTIONS, strict=True):
            if col.button(q, key=f"asst_{q}", width="stretch"):
                asked = q
        typed = st.text_input("Or type a question", key="asst_text")
        if st.button("Ask", key="asst_go") and typed.strip():
            asked = typed.strip()
        if asked:
            try:
                reply = get_api(base).studio_assistant(asked, _context())["answer"]
            except (ValueError, requests.RequestException) as exc:
                reply = f"Could not get an answer: {exc}"
            SS["asst_last"] = (asked, reply)
        if SS.get("asst_last"):
            question, answer = SS["asst_last"]
            st.markdown(f"**{question}**")
            st.markdown(answer)


def _dataset_uploader() -> None:
    """Allow uploading a real CSV (and optional synthetic CSV) directly inside ML Studio."""
    has_real = SS.get("custom_real_df") is not None and "custom_csv_bytes" in SS
    title = "Upload or switch CSV datasets" if has_real else "Upload CSV datasets to start"
    with st.expander(title, expanded=not has_real):
        c1, c2 = st.columns(2)
        up_real = c1.file_uploader("Upload real CSV", type=["csv"], key="studio_real_upload")
        up_synth = c2.file_uploader(
            "Upload synthetic CSV (optional — or use CSV Studio output)",
            type=["csv"],
            key="studio_synth_upload",
        )
        if up_real is not None:
            raw = up_real.getvalue()
            sig = (up_real.name, len(raw))
            if sig != SS.get("studio_real_upload_sig"):
                try:
                    parsed = pd.read_csv(io.BytesIO(raw))
                    csv_studio._load(raw, up_real.name, parsed)  # same reset as CSV Studio
                    SS["studio_real_upload_sig"] = sig
                    for k in (*RESULT_KEYS, "studio_fe_log"):
                        SS.pop(k, None)
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not parse the uploaded real CSV: {exc}")
        if up_synth is not None:
            raw_s = up_synth.getvalue()
            sig_s = (up_synth.name, len(raw_s))
            if sig_s != SS.get("studio_synth_upload_sig"):
                try:
                    pd.read_csv(io.BytesIO(raw_s))
                    SS["studio_uploaded_synth_csv"] = raw_s.decode("utf-8")
                    SS["studio_synth_upload_sig"] = sig_s
                    for k in ("studio_result", "studio_error", "studio_pdf", "studio_zip"):
                        SS.pop(k, None)
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not parse the uploaded synthetic CSV: {exc}")


def render(base: str, caps: dict) -> None:
    """Draw the four sections; supports direct CSV upload or the active table from CSV Studio."""
    if not available(caps):
        _empty("ML STUDIO RUNS ON THE LOCAL DEMO STACK (make demo) · not enabled on this API")
        return
    _assistant(base)
    _dataset_uploader()
    df = SS.get("custom_real_df")
    if df is None or "custom_csv_bytes" not in SS:
        _empty("UPLOAD A REAL CSV ABOVE OR LOAD ONE IN CSV STUDIO TO BEGIN")
        return
    st.html(
        f'<div class="sg-foot"><span>Active table: {SS.get("custom_csv_name", "dataset.csv")}</span>'  # noqa: E501
        f"<span>{len(df):,} rows × {df.shape[1]} columns</span></div>"
    )
    synth_csv = _synthetic_csv()
    t1, t2, t3, t4 = st.tabs(["1 · Features", "2 · AutoML", "3 · Explain", "4 · Reports & export"])
    with t1:
        _features(base, df)
    with t2:
        _automl(base, df, synth_csv)
    with t3:
        _explain()
    with t4:
        _export(base, synth_csv, pdf=bool(caps.get("studio_pdf")))
