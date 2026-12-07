"""SynthGuard-Ops UI: live income predictions with SHAP explanations, from the deployed API.

Run:  streamlit run ui/app.py        (SYNTHGUARD_API_URL, default: the Render API)
Theme: ui/.streamlit/config.toml + ui/style.css (dark, monospace, card layout).
"""

from __future__ import annotations

import base64
import math
from html import escape
from pathlib import Path

import altair as alt
import pandas as pd
import requests
import streamlit as st
from client import Api, api_url, contribution_rows, field_specs

HERE = Path(__file__).parent
FAVICON = HERE / "favicon.svg"
st.set_page_config(page_title="SynthGuard-Ops", page_icon=str(FAVICON), layout="wide")
st.html(f"<style>{(HERE / 'style.css').read_text()}</style>")

CREAM, STEEL_LIGHT, LINE, MUTED = "#F1F0E1", "#7E93B9", "#2A2A2E", "#A3A296"
COLORS = alt.Scale(domain=["towards >50K", "towards <=50K"], range=[CREAM, STEEL_LIGHT])
LOGO = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">'
    '<path d="M32 3 L56 11 V30 C56 45.5 46 55.5 32 61 C18 55.5 8 45.5 8 30 V11 Z" fill="#506385"/>'
    '<path d="M20.5 32.5 L28.5 40.5 L44 24.5" fill="none" stroke="#F1F0E1" stroke-width="6" '
    'stroke-linecap="round" stroke-linejoin="round"/></svg>'
)
ARROW = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10"><path d="M2 8 L8 2 M3 2 H8 V7" '
    'fill="none" stroke="#F1F0E1" stroke-width="1.4"/></svg>'
)


@st.cache_resource
def get_api(base: str) -> Api:
    return Api(base)


@st.cache_data(ttl=300, show_spinner=False)
def load_meta(base: str) -> tuple[dict, dict, dict]:
    api = get_api(base)
    health = api.wake()
    return health, api.info(), api.openapi()


def label(text: str, right: str = "") -> str:
    side = f'<span class="sg-label-right">{right}</span>' if right else ""
    return f'<p class="sg-label"><span>{text}</span>{side}</p>'


def topbar(base: str, health: dict | None) -> None:
    """Brand, model version, training source, deployed commit and API status at a glance."""
    up = health is not None
    h = health or {}
    stats = [
        ("Model", f"v{escape(str(h.get('model_version', '?')))}" if up else "—"),
        ("Trained on", escape(str(h.get("trained_on") or "?")) if up else "—"),
        ("Commit", escape((h.get("commit") or "—")[:7])),
        ("API", f'<i class="sg-dot{"" if up else " down"}"></i>{"UP" if up else "DOWN"}'),
    ]
    cells = "".join(f'<div class="sg-stat"><small>{k}</small><b>{v}</b></div>' for k, v in stats)
    b = escape(base, quote=True)
    arrow = svg_img(ARROW, 10)
    links = (
        f'<div class="sg-links"><a href="{b}/docs" target="_blank">API DOCS {arrow}</a>'
        f'<a href="{b}/metrics" target="_blank">METRICS {arrow}</a></div>'
    )
    st.html(
        f'<div class="sg-topbar"><div class="sg-brand">{svg_img(LOGO, 26)}'
        f"<span>SYNTHGUARD-OPS</span></div>"
        f"{cells}{links}</div>"
    )


def svg_img(svg: str, size: int, alt: str = "") -> str:
    """Inline SVG as an <img> data URI (st.html drops raw <svg> elements)."""
    data = base64.b64encode(svg.encode()).decode()
    src = f"data:image/svg+xml;base64,{data}"
    return f'<img src="{src}" width="{size}" height="{size}" alt="{alt}">'


def ring(fraction: float, size: int = 146) -> str:
    """Circular gauge for the confidence: SVG arcs, number overlaid in HTML (web font)."""
    r = size / 2 - 10
    c = 2 * math.pi * r
    arcs = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {size} {size}">'
        f'<circle cx="{size / 2}" cy="{size / 2}" r="{r}" fill="none" stroke="{LINE}" '
        f'stroke-width="8"/>'
        f'<circle cx="{size / 2}" cy="{size / 2}" r="{r}" fill="none" stroke="{STEEL_LIGHT}" '
        f'stroke-width="8" stroke-dasharray="{c * fraction:.1f} {c:.1f}" '
        f'transform="rotate(-90 {size / 2} {size / 2})"/></svg>'
    )
    return (
        f'<div class="sg-ring-box" style="width:{size}px;height:{size}px">'
        f"{svg_img(arcs, size, f'confidence {fraction:.1%}')}"
        f'<div class="sg-ring-text"><b>{fraction * 100:.1f}</b><small>% confident</small></div>'
        "</div>"
    )


def shap_chart(rows: pd.DataFrame) -> alt.LayerChart:
    # room for the value labels beyond the longest bar on each side
    lo, hi = min(rows["contribution"].min(), 0.0), max(rows["contribution"].max(), 0.0)
    pad = 0.3 * (hi - lo or 1.0)
    domain = [lo - (0.04 * (hi - lo or 1.0) if lo < 0 else 0), hi + pad]
    base = alt.Chart(rows).encode(
        y=alt.Y(
            "feature:N",
            sort=None,
            title=None,
            axis=alt.Axis(
                # "feature" over "value" on two lines, so the bars keep their width on phones
                labelExpr="datum.label == 'all other features' ? ['all other', 'features'] "
                ": split(datum.label, ' = ')",
                labelLimit=220,
                labelColor=CREAM,
                labelFontSize=12,
                labelPadding=10,
                labelLineHeight=15,
            ),
        )
    )
    bars = base.mark_bar(height=18).encode(
        x=alt.X(
            "contribution:Q",
            title="contribution to log-odds of >50K",
            scale=alt.Scale(domain=domain, nice=False),
            axis=alt.Axis(gridColor=LINE, labelColor=MUTED, titleColor=MUTED, tickColor=LINE),
        ),
        color=alt.Color("direction:N", scale=COLORS, legend=None),
        tooltip=["feature", alt.Tooltip("contribution:Q", format="+.3f")],
    )
    text = {"x": "contribution:Q", "text": alt.Text("contribution:Q", format="+.3f")}
    pos = base.mark_text(dx=6, align="left", color=CREAM, fontSize=11).encode(**text)
    # negative values are written just right of the zero line, where there is always room
    neg = base.mark_text(dx=6, align="left", color=CREAM, fontSize=11).encode(
        x=alt.datum(0), text=text["text"]
    )
    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=MUTED).encode(x="x:Q")
    return (
        alt.layer(
            bars,
            zero,
            pos.transform_filter("datum.contribution >= 0"),
            neg.transform_filter("datum.contribution < 0"),
        )
        .properties(height=max(160, 44 * len(rows)))
        .configure(background="transparent", font="JetBrains Mono")
        .configure_view(stroke=None)
        .configure_axis(domainColor=LINE, titleFontWeight="normal", titleFontSize=11)
    )


# ------------------------------------------------------------------ sidebar: which API
base = st.sidebar.text_input("API URL", value=api_url()).rstrip("/")
st.sidebar.caption("A sleeping free instance can take about a minute to wake up.")
if st.sidebar.button("Reconnect"):
    load_meta.clear()

try:
    with st.spinner(f"Connecting to {base} …"):
        health, info, openapi = load_meta(base)
except requests.RequestException as exc:
    topbar(base, None)
    st.error(f"Could not reach the API at {base}: {exc}")
    st.stop()

st.sidebar.success("API is up")
status = [f"**Model version:** {health.get('model_version', '?')}",
          f"**Trained on:** {health.get('trained_on') or '?'}"]  # fmt: skip
if health.get("commit"):
    status.append(f"**Commit:** `{health['commit'][:7]}`")
st.sidebar.markdown("  \n".join(status))
st.sidebar.markdown(f"[API docs]({base}/docs) · [metrics]({base}/metrics)")

topbar(base, health)

# ------------------------------------------------------------------ hero
hero, steps = st.columns([1.7, 1])
with hero, st.container(key="card_blue_hero"):
    st.html(
        '<div class="sg-hero">'
        + label("Live income classifier", "SYNTHETIC-TRAINED")
        + "<h1>Trained only on<br>synthetic data</h1>"
        "<p>The classifier learned from rows made by the champion generator, never from real "
        "people, and is checked on a fixed real hold-out. Enter a person's details to get a live "
        "prediction, its confidence, and the SHAP contribution of each feature.</p></div>"
    )
with steps, st.container(key="card_steps"):
    st.html(
        label("How it works")
        + '<div class="sg-steps"><div><b>01</b>Fill in the 14 features below</div>'
        "<div><b>02</b>Press Predict: the deployed API answers</div>"
        "<div><b>03</b>Read why: TreeSHAP shows each feature's push</div></div>"
    )

tabs = ["Predict"] + (["Generate"] if info.get("generate_enabled") else [])
views = st.tabs(tabs)

# ------------------------------------------------------------------ Predict
with views[0]:
    specs = field_specs(openapi)
    with st.form("predict", border=False):
        st.html(label("Input", f"{len(specs)} FEATURES"))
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

# ------------------------------------------------------------------ Generate (local only)
if "Generate" in tabs:
    with views[1]:
        with st.container(key="card_beige_generate"):
            st.html(
                label("Synthetic data", "CHAMPION GENERATOR")
                + '<div class="sg-hero"><h1 style="color:#101015">Generate rows</h1></div>'
            )
            n_col, b_col, _ = st.columns([1, 1, 2], vertical_alignment="bottom")
            n = n_col.number_input("Rows", min_value=1, max_value=1000, value=10, step=1)
            clicked = b_col.button("Generate", width="stretch")
        if clicked:
            try:
                with st.spinner("Sampling …"):
                    out = get_api(base).generate(int(n))
                st.session_state["generated"] = out
            except requests.RequestException as exc:
                st.error(f"Generation failed: {exc}")
        out = st.session_state.get("generated")
        if out:
            g = out.get("generator", {})
            keys = [("Generator", "name"), ("Version", "version"), ("Quality", "quality_score"),
                    ("Utility ratio", "utility_ratio"), ("MIA AUC", "mia_auc"),
                    ("Privacy gate", "privacy_gate")]  # fmt: skip
            chips = [(k, g.get(field)) for k, field in keys]
            text = "".join(
                f"<span><small>{escape(k.upper())}</small>"
                f"{escape(f'{v:.3f}' if isinstance(v, float) else str(v).upper())}</span>"
                for k, v in chips
                if v is not None
            )
            with st.container(key="card_rows"):
                st.html(label("Generated rows", f"{len(out['rows'])} ROWS"))
                st.html(f'<div class="sg-chips">{text}</div>')
                st.dataframe(pd.DataFrame(out["rows"]), width="stretch")
else:
    st.sidebar.caption("The Generate tab appears when the API has /generate enabled (local run).")
