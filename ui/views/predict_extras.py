"""Income Predictor extras: what-if simulator, counterfactual hint and batch scoring.

The what-if and counterfactual panels start from the last prediction's inputs
(`predict_inputs`). Calls are debounced: the what-if form only calls the API on "Re-score", and
an identical request reuses the previous answer. Batch files are sent to /predict/batch and kept
only in this session.
"""

from __future__ import annotations

import io
import json

import pandas as pd
import requests
import streamlit as st
from client import contribution_rows
from components import predict_cards
from components.charts import shap_chart
from components.connection import get_api
from components.html import label
from components.sample_data import build_batch_sample

SS = st.session_state
KEYS = (
    "whatif_result",
    "whatif_key",
    "whatif_person",
    "cf_result",
    "cf_key",
    "batch_result",
    "batch_error",
)
DEFAULT_CHANGES = ("hours_per_week", "education")


def available(caps: dict) -> dict:
    """The API's predict_tools capabilities ({} for an older API)."""
    return caps.get("predict_tools") or {}


def _key(*parts) -> str:
    return json.dumps(parts, sort_keys=True, default=str)


def what_if_panel(base: str, caps: dict, specs: list) -> None:
    person = SS.get("predict_inputs")
    tools = available(caps)
    if not person or not tools.get("what_if"):
        return
    edu_num = tools.get("education_num") or {}
    by_name = {f.name: f for f in specs}
    with st.container(key="card_whatif"):
        st.html(label("What-if simulator", "CHANGE INPUTS · RE-SCORE"))
        chosen = st.multiselect(
            "Inputs to change",
            options=[f.name for f in specs],
            default=[f for f in DEFAULT_CHANGES if f in by_name],
            format_func=lambda n: by_name[n].label,
            key="whatif_fields",
        )
        with st.form("whatif", border=False):
            cols = st.columns(max(1, min(len(chosen), 4)))
            changes: dict = {}
            for i, name in enumerate(chosen):
                f = by_name[name]
                with cols[i % len(cols)]:
                    if f.kind == "category":
                        idx = f.options.index(person[name]) if person[name] in f.options else 0
                        changes[name] = st.selectbox(f.label, f.options, index=idx,
                                                     key=f"wi_{name}")  # fmt: skip
                    else:
                        changes[name] = int(
                            st.number_input(f.label, min_value=f.minimum, max_value=f.maximum,
                                            value=int(person[name]), step=1, key=f"wi_{name}")
                        )  # fmt: skip
            submitted = st.form_submit_button("Re-score", type="primary", width="stretch")
        if "education" in changes and "education_num" not in changes:
            num = edu_num.get(changes["education"])
            if num is not None:
                changes["education_num"] = num  # keep the pair consistent
        changes = {k: v for k, v in changes.items() if v != person[k]}
        key = _key(person, changes)
        if submitted and changes and SS.get("whatif_key") != key:
            try:
                SS["whatif_result"] = get_api(base).what_if(person, changes)
                SS["whatif_key"], SS["whatif_person"] = key, _key(person)
            except (ValueError, requests.RequestException) as exc:
                st.error(f"What-if failed: {exc}")
        elif submitted and not changes:
            st.html('<div class="sg-note">Nothing changed: pick a different value first.</div>')
        res = SS.get("whatif_result")
        if res and SS.get("whatif_person") == _key(person):
            st.html(predict_cards.what_if_summary(res))
            left, right = st.columns([1.3, 1])
            with left:
                st.html(label("SHAP after the change", "LOG-ODDS"))
                rows = contribution_rows(res["scenario"]["explanation"])
                st.altair_chart(shap_chart(pd.DataFrame(rows)), width="stretch")
            with right:
                st.html(label("Biggest SHAP moves"))
                st.html(predict_cards.moves_table(res["contribution_moves"]))


def counterfactual_panel(base: str, caps: dict) -> None:
    person = SS.get("predict_inputs")
    if not person or not available(caps).get("counterfactual"):
        return
    key = _key(person)
    with st.container(key="card_counterfactual"):
        st.html(label("Counterfactual hint", "1–2 CHANGEABLE FEATURES"))
        if st.button("What would need to change?", width="stretch", key="cf_button"):
            try:
                with st.spinner("Searching small changes …"):
                    SS["cf_result"] = get_api(base).counterfactual(person)
                SS["cf_key"] = key
            except (ValueError, requests.RequestException) as exc:
                st.error(f"Counterfactual search failed: {exc}")
        if SS.get("cf_result") and SS.get("cf_key") == key:
            st.html(predict_cards.counterfactual_card(SS["cf_result"]))


def batch_panel(base: str, caps: dict, specs: list) -> None:
    tools = available(caps)
    if not tools.get("batch"):
        return
    limit = int(tools.get("max_batch_rows", 1000))
    with st.container(key="card_batch"):
        st.html(label("Batch scoring", f"CSV · UP TO {limit:,} ROWS · TOP-3 SHAP REASONS"))
        st.html(
            '<div class="sg-note">Use the 14 input columns above (extra columns are ignored). '
            "Files are processed in memory, not stored and not added to the drift log.</div>"
        )
        upload = st.file_uploader("Batch CSV", type=["csv"], key="batch_file")
        left, right = st.columns(2)
        sample = left.button("Score a sample batch (25 made-up rows)", width="stretch")
        score = right.button(
            "Score uploaded file", type="primary", width="stretch", disabled=upload is None
        )
        raw, name = None, None
        if sample:
            raw, name = build_batch_sample(specs).to_csv(index=False).encode(), "sample batch"
        elif score and upload is not None:
            raw, name = upload.getvalue(), upload.name
        if raw is not None:
            try:
                with st.spinner("Scoring …"):
                    api = get_api(base)
                    SS["batch_result"] = (
                        name,
                        api.predict_batch(raw),
                        api.predict_batch(raw, "csv"),
                    )
                SS.pop("batch_error", None)
            except (ValueError, requests.RequestException) as exc:
                SS["batch_error"] = f"Batch scoring failed: {exc}"
                SS.pop("batch_result", None)
        if SS.get("batch_error"):
            st.error(SS["batch_error"])
            return
        if not SS.get("batch_result"):
            return
        name, res, csv_text = SS["batch_result"]
        st.html(predict_cards.batch_summary(res))
        if res["errors"]:
            st.html(label("Rows that could not be scored", f"{len(res['errors'])} PROBLEMS"))
            st.dataframe(pd.DataFrame(res["errors"]).head(200), width="stretch", hide_index=True)
        if res["predictions"]:
            st.dataframe(
                pd.DataFrame(predict_cards.batch_rows(res)).head(200),
                width="stretch",
                hide_index=True,
            )
        st.download_button(
            "Download predictions (CSV)",
            data=csv_text,
            file_name="predictions.csv",
            mime="text/csv",
            width="stretch",
        )
        st.caption(f"Source: {name} · {len(io.StringIO(csv_text).readlines()) - 1} rows in the CSV")
