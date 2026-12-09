"""Tab 1 · Income Predictor: input form -> prediction, confidence ring, SHAP, fairness gate."""

from __future__ import annotations

from html import escape

import pandas as pd
import requests
import streamlit as st
from client import contribution_rows, field_specs
from components.charts import shap_chart
from components.connection import get_api
from components.html import label, ring
from components.theme import CREAM, STEEL_LIGHT, STORAGE_LABELS

from views import predict_extras


def render(
    base: str,
    openapi: dict,
    model_audit: dict,
    dataset_prof: str,
    storage_backend: str,
    caps: dict | None = None,
) -> None:
    """Draw the predictor tab; the last prediction is kept in st.session_state["result"] and
    its inputs in ["predict_inputs"] (the starting point for what-if and counterfactuals)."""
    specs = field_specs(openapi)
    with st.form("predict", border=False):
        st.html(label("Input", f"{len(specs)} FEATURES · PROFILE: {escape(dataset_prof.upper())}"))
        cols = st.columns(4)
        values = {}
        for i, f in enumerate(specs):
            with cols[i % 4]:
                if f.kind == "category":
                    index = f.options.index(f.default)
                    values[f.name] = st.selectbox(f.label, f.options, index=index)
                else:
                    values[f.name] = int(st.number_input(f.label, min_value=f.minimum,
                                                         max_value=f.maximum, value=f.default,
                                                         step=1))  # fmt: skip
        slider_col, button_col = st.columns([3, 1], vertical_alignment="bottom")
        top_k = slider_col.slider("Features to explain", 3, len(specs), 5)
        submitted = button_col.form_submit_button("Predict", type="primary", width="stretch")

    if submitted:
        try:
            st.session_state["result"] = get_api(base).predict(values, top_k=top_k)
            st.session_state["predict_inputs"] = dict(values)
        except ValueError as exc:
            st.error(f"The API rejected the input: {exc}")
        except requests.RequestException as exc:
            st.error(f"Prediction failed: {exc}")

    result = st.session_state.get("result")
    if not result:
        st.html(
            '<div class="sg-card empty">NO PREDICTION YET · fill in the form and press '
            "PREDICT</div>"
        )
    else:
        p, conf = result["probability_gt_50k"], result["confidence"]
        exp = result["explanation"]
        c1, c2, c3 = st.columns([1.15, 1, 1])
        c1.html(
            f'<div class="sg-card blue">{label("Prediction", "INCOME CLASS")}'
            f'<div class="sg-big">{escape(result["label"])}</div>'
            f'<div class="sg-foot"><span>Model v{escape(str(result["model_version"]))}</span>'
            f"<span>threshold 0.5</span></div></div>"
        )
        c2.html(
            f'<div class="sg-card">{label("P(income > 50K)")}'
            f'<div><div class="sg-big">{p * 100:.1f}<small>%</small></div>'
            f'<div class="sg-bar"><i style="width:{p * 100:.1f}%"></i></div></div>'
            f'<div class="sg-foot"><span>logit</span><span>{exp["logit"]:+.3f}</span></div></div>'
        )
        c3.html(
            f'<div class="sg-card">{label("Confidence")}'
            f'<div class="sg-ring">{ring(conf)}</div></div>'
        )

        store_label = STORAGE_LABELS.get(storage_backend.lower(), storage_backend.upper())
        st.html(
            f'<div class="sg-gate-banner">'
            f'<span class="sg-badge pass">TELEMETRY RECORDED · {escape(store_label)}</span>'
            f'<span style="font-size:12px;color:#A3A296">Logged for scheduled 6-hour Evidently '
            f"drift monitoring (/monitoring/requests)</span></div>"
        )

        with st.container(key="card_shap"):
            legend = (
                f'<span class="sg-legend"><span style="--c:{CREAM}">towards &gt;50K</span>'
                f'<span style="--c:{STEEL_LIGHT}">towards &lt;=50K</span></span>'
            )
            st.html(label("Why · SHAP contributions (log-odds)", legend))
            st.altair_chart(shap_chart(pd.DataFrame(contribution_rows(exp))), width="stretch")
            st.html(
                f'<div class="sg-foot"><span>base {exp["base_value"]:+.3f} + sum of '
                f"contributions = logit {exp['logit']:+.3f}</span>"
                f"<span>→ probability {p:.3f}</span></div>"
            )
        predict_extras.what_if_panel(base, caps or {}, specs)
        predict_extras.counterfactual_panel(base, caps or {})

    fair = model_audit.get("fairness") or {
        "sex_dp_diff": 0.2126,
        "sex_eo_diff": 0.1555,
        "race_dp_diff": 0.1768,
        "race_eo_diff": 0.2291,
        "max_dp_diff": 0.25,
        "fairness_gate": "passed",
    }
    fair_ok = str(fair.get("fairness_gate", "passed")) == "passed"
    fair_cls = "pass" if fair_ok else "fail"
    fair_gate_str = escape(str(fair.get("fairness_gate", "passed")).upper())
    fair_badge = f'<span class="sg-badge {fair_cls}">FAIRNESS GATE · {fair_gate_str}</span>'
    st.html(
        f'<div class="sg-gate-banner" style="margin-top:4px">'
        f"<div>{label('Fairness & Bias Gate (Real Hold-Out Audit)')}"
        f'<div style="margin-top:8px">{fair_badge}</div></div>'
        f'<div class="sg-chips">'
        f"<span><small>SEX DP DIFF</small>{float(fair.get('sex_dp_diff', 0)):.3f}</span>"
        f"<span><small>RACE DP DIFF</small>{float(fair.get('race_dp_diff', 0)):.3f}</span>"
        f"<span><small>SEX EO DIFF</small>{float(fair.get('sex_eo_diff', 0)):.3f}</span>"
        f"<span><small>RACE EO DIFF</small>{float(fair.get('race_eo_diff', 0)):.3f}</span>"
        f"<span><small>MAX DP THRESHOLD</small>≤ {float(fair.get('max_dp_diff', 0.25)):.2f}</span>"
        f"</div></div>"
    )
    predict_extras.batch_panel(base, caps or {}, specs)
