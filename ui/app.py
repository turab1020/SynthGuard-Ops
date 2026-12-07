"""SynthGuard-Ops UI: live income predictions with SHAP explanations + custom CSV synthesizer.

Run:  streamlit run ui/app.py        (SYNTHGUARD_API_URL, default: the Render API)
Theme: ui/.streamlit/config.toml + ui/style.css (dark, monospace, card layout).
"""

from __future__ import annotations

import base64
import io
import math
from html import escape
from pathlib import Path

import altair as alt
import numpy as np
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
DIST_COLORS = alt.Scale(domain=["Real", "Synthetic"], range=[STEEL_LIGHT, CREAM])
ENGINE_LABELS = {
    "copula": "Gaussian Copula (Fast · <50 MB RAM · Cloud & Local)",
    "tvae": "TVAE Deep Generative (SDV / PyTorch · Localhost)",
}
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
def load_meta(base: str) -> tuple[dict, dict, dict, dict]:
    api = get_api(base)
    health = api.wake()
    info = api.info()
    openapi = api.openapi()
    try:
        caps = api.get_capabilities(timeout=15)
    except requests.RequestException:
        caps = {"engines": ["copula"], "min_rows": 20, "max_rows": 5000, "max_columns": 30}
    return health, info, openapi, caps


def build_sample_dataset(n: int = 180) -> pd.DataFrame:
    """Built-in mixed numeric + categorical tabular dataset for 1-click synthesis testing."""
    rng = np.random.default_rng(42)
    age = rng.integers(21, 72, size=n)
    tenure = np.clip((age - 18) * rng.uniform(0.3, 1.4, size=n), 1, 60).round().astype(int)
    tiers = rng.choice(["Starter", "Growth", "Enterprise"], size=n, p=[0.45, 0.35, 0.20])
    tier_boost = np.where(tiers == "Enterprise", 140.0, np.where(tiers == "Growth", 55.0, 0.0))
    monthly_spend = np.round(
        np.clip(35.0 + tier_boost + 1.35 * tenure + rng.normal(0, 18, size=n), 15.0, 450.0), 2
    )
    credit_score = np.clip(
        (580 + 1.8 * age + 0.35 * monthly_spend + rng.normal(0, 35, size=n)).round(), 350, 850
    ).astype(int)
    tickets = rng.poisson(lam=np.where(tiers == "Starter", 2.2, 1.1), size=n)
    regions = rng.choice(["North", "South", "East", "West"], size=n, p=[0.30, 0.25, 0.25, 0.20])
    payment = rng.choice(["Card", "BankTransfer", "Wallet"], size=n, p=[0.55, 0.30, 0.15])
    churn_prob = 1.0 / (1.0 + np.exp(-(-1.2 + 0.35 * tickets - 0.03 * tenure)))
    churned = np.where(rng.random(size=n) < churn_prob, "Yes", "No")
    return pd.DataFrame(
        {
            "customer_age": age,
            "tenure_months": tenure,
            "plan_tier": tiers,
            "monthly_spend_usd": monthly_spend,
            "credit_score": credit_score,
            "support_tickets": tickets,
            "region": regions,
            "payment_method": payment,
            "churned": churned,
        }
    )


def label(text: str, right: str = "") -> str:
    side = f'<span class="sg-label-right">{right}</span>' if right else ""
    return f'<p class="sg-label"><span>{text}</span>{side}</p>'


def svg_img(svg: str, size: int, alt_text: str = "") -> str:
    """Inline SVG as an <img> data URI (st.html drops raw <svg> elements)."""
    data = base64.b64encode(svg.encode()).decode()
    src = f"data:image/svg+xml;base64,{data}"
    return f'<img src="{src}" width="{size}" height="{size}" alt="{alt_text}">'


def topbar(base: str, health: dict | None) -> None:
    """Brand, model version, training source, deployed commit and API status at a glance."""
    up = health is not None
    h = health or {}
    stats_cells = [
        ("Model", f"v{escape(str(h.get('model_version', '?')))}" if up else "—"),
        ("Trained on", escape(str(h.get("trained_on") or "?")) if up else "—"),
        ("Commit", escape((h.get("commit") or "—")[:7])),
        ("API", f'<i class="sg-dot{"" if up else " down"}"></i>{"UP" if up else "DOWN"}'),
    ]
    cells = "".join(
        f'<div class="sg-stat"><small>{k}</small><b>{v}</b></div>' for k, v in stats_cells
    )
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
    lo, hi = min(rows["contribution"].min(), 0.0), max(rows["contribution"].max(), 0.0)
    pad = 0.3 * (hi - lo or 1.0)
    domain = [lo - (0.04 * (hi - lo or 1.0) if lo < 0 else 0), hi + pad]
    base_chart = alt.Chart(rows).encode(
        y=alt.Y(
            "feature:N",
            sort=None,
            title=None,
            axis=alt.Axis(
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
    bars = base_chart.mark_bar(height=18).encode(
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
    pos = base_chart.mark_text(dx=6, align="left", color=CREAM, fontSize=11).encode(**text)
    neg = base_chart.mark_text(dx=6, align="left", color=CREAM, fontSize=11).encode(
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


def distribution_chart(real_df: pd.DataFrame, synth_df: pd.DataFrame, col: str) -> alt.Chart:
    """Compare real vs synthetic marginal distributions for any numeric or categorical column."""
    is_num = pd.api.types.is_numeric_dtype(real_df[col]) and not pd.api.types.is_bool_dtype(
        real_df[col]
    )
    if is_num:
        r_vals = pd.to_numeric(real_df[col], errors="coerce").dropna()
        s_vals = pd.to_numeric(synth_df[col], errors="coerce").dropna()
        combined = pd.concat([r_vals, s_vals], ignore_index=True)
        bins = min(20, max(6, int(combined.nunique())))
        edges = np.linspace(float(combined.min()), float(combined.max()) + 1e-9, bins + 1)
        r_hist, _ = np.histogram(r_vals, bins=edges)
        s_hist, _ = np.histogram(s_vals, bins=edges)
        labels = [f"{edges[i]:.1f}–{edges[i + 1]:.1f}" for i in range(len(edges) - 1)]
        plot_df = pd.DataFrame(
            {
                "bucket": labels * 2,
                "order": list(range(len(labels))) * 2,
                "source": ["Real"] * len(labels) + ["Synthetic"] * len(labels),
                "share": np.concatenate(
                    [r_hist / max(len(r_vals), 1), s_hist / max(len(s_vals), 1)]
                ),
            }
        )
    else:
        r_freq = real_df[col].astype(str).value_counts(normalize=True)
        s_freq = synth_df[col].astype(str).value_counts(normalize=True)
        cats = list(r_freq.index.union(s_freq.index))[:20]
        plot_df = pd.DataFrame(
            {
                "bucket": cats * 2,
                "order": list(range(len(cats))) * 2,
                "source": ["Real"] * len(cats) + ["Synthetic"] * len(cats),
                "share": [float(r_freq.get(c, 0.0)) for c in cats]
                + [float(s_freq.get(c, 0.0)) for c in cats],
            }
        )

    return (
        alt.Chart(plot_df)
        .mark_bar()
        .encode(
            x=alt.X(
                "bucket:N",
                sort=alt.EncodingSortField(field="order", order="ascending"),
                title=col,
                axis=alt.Axis(labelColor=CREAM, titleColor=MUTED, labelAngle=-25, gridColor=LINE),
            ),
            xOffset="source:N",
            y=alt.Y(
                "share:Q",
                title="share of rows",
                axis=alt.Axis(format=".0%", gridColor=LINE, labelColor=MUTED, titleColor=MUTED),
            ),
            color=alt.Color(
                "source:N",
                scale=DIST_COLORS,
                legend=alt.Legend(
                    orient="top-right", labelColor=CREAM, title=None, symbolType="square"
                ),
            ),
            tooltip=["source:N", "bucket:N", alt.Tooltip("share:Q", format=".1%")],
        )
        .properties(height=280)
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
        health, info, openapi, caps = load_meta(base)
except requests.RequestException as exc:
    topbar(base, None)
    st.error(f"Could not reach the API at {base}: {exc}")
    st.stop()

st.sidebar.success("API is up")
status = [f"**Model version:** {health.get('model_version', '?')}",
          f"**Trained on:** {health.get('trained_on') or '?'}"]  # fmt: skip
if health.get("commit"):
    status.append(f"**Commit:** `{health['commit'][:7]}`")
engines_avail = caps.get("engines", ["copula"])
status.append(f"**Synth engines:** `{', '.join(engines_avail)}`")
st.sidebar.markdown("  \n".join(status))
st.sidebar.markdown(f"[API docs]({base}/docs) · [metrics]({base}/metrics)")

topbar(base, health)

# ------------------------------------------------------------------ hero
hero, steps = st.columns([1.7, 1])
with hero, st.container(key="card_blue_hero"):
    st.html(
        '<div class="sg-hero">'
        + label("Quality-gated synthetic tabular platform", "LIVE MLOPS + BYO-CSV")
        + "<h1>Trained only on<br>synthetic data</h1>"
        "<p>Query the production income classifier trained exclusively on champion TVAE rows with "
        "exact TreeSHAP explanations — or upload any custom CSV dataset to synthesize "
        "privacy-gated tabular data and audit its fidelity in real time.</p></div>"
    )
with steps, st.container(key="card_steps"):
    st.html(
        label("Two workflows")
        + '<div class="sg-steps"><div><b>01</b>Predict income + inspect exact TreeSHAP pushes</div>'
        "<div><b>02</b>Upload any CSV (or load the 1-click sample table)</div>"
        "<div><b>03</b>Synthesize, verify fidelity & privacy gate, and download</div></div>"
    )

tab_names = [
    "Income Predictor (Live MLOps Model)",
    "Custom CSV Synthesizer",
] + (["Champion Generator (UCI Adult)"] if info.get("generate_enabled") else [])
views = st.tabs(tab_names)

# ------------------------------------------------------------------ Tab 1: Income Predictor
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

# ------------------------------------------------------------------ Tab 2: Custom CSV Synthesizer
with views[1]:
    max_r = int(caps.get("max_rows", 5000))
    max_c = int(caps.get("max_columns", 30))
    min_r = int(caps.get("min_rows", 20))
    tvae_on = "tvae" in engines_avail

    with st.container(key="card_synth_upload"):
        mode_badge = (
            '<span class="sg-badge info">LOCALHOST DUAL-ENGINE · COPULA + TVAE</span>'
            if tvae_on
            else '<span class="sg-badge info">512 MB CLOUD CONTAINER · GAUSSIAN COPULA</span>'
        )
        st.html(
            label(
                "Bring your own dataset",
                f"{min_r}–{max_r:,} ROWS · UP TO {max_c} COLUMNS",
            )
        )
        st.html(f'<div style="margin:6px 0 8px">{mode_badge}</div>')
        if not tvae_on:
            st.html(
                '<div class="sg-note">Running in the 512 MB cloud container: the lightweight '
                "<b>Gaussian Copula</b> engine (&lt;50 MB RAM) is active. Run locally with "
                "<code>sdv</code>/<code>torch</code> installed to unlock <b>TVAE</b> as a second "
                "selectable engine.</div>"
            )

        up_col, sample_col = st.columns([3, 1], vertical_alignment="bottom")
        uploaded = up_col.file_uploader("Upload any tabular CSV", type=["csv"])
        load_sample = sample_col.button("Load Sample Dataset", width="stretch")

        if load_sample:
            sample_df = build_sample_dataset()
            buf = sample_df.to_csv(index=False).encode("utf-8")
            st.session_state["custom_csv_bytes"] = buf
            st.session_state["custom_csv_name"] = "sample_customer_churn.csv"
            st.session_state["custom_real_df"] = sample_df
            st.session_state.pop("custom_synth_result", None)
        elif uploaded is not None:
            raw_bytes = uploaded.getvalue()
            prev_sig = st.session_state.get("custom_upload_sig")
            curr_sig = (uploaded.name, len(raw_bytes))
            if curr_sig != prev_sig:
                try:
                    parsed_df = pd.read_csv(io.BytesIO(raw_bytes))
                    st.session_state["custom_csv_bytes"] = raw_bytes
                    st.session_state["custom_csv_name"] = uploaded.name
                    st.session_state["custom_real_df"] = parsed_df
                    st.session_state["custom_upload_sig"] = curr_sig
                    st.session_state.pop("custom_synth_result", None)
                except Exception as exc:
                    st.error(f"Could not parse CSV file: {exc}")

        ctrl1, ctrl2, ctrl3 = st.columns([1.4, 1.4, 1], vertical_alignment="bottom")
        n_synth = ctrl1.slider("Synthetic rows to generate", 50, 2000, 500, step=50)
        engine_choice = ctrl2.selectbox(
            "Synthesis engine",
            options=engines_avail,
            format_func=lambda e: ENGINE_LABELS.get(e, e.upper()),
        )
        run_synth = ctrl3.button(
            "Generate & Audit Synthetic Data",
            type="primary",
            width="stretch",
            disabled="custom_csv_bytes" not in st.session_state,
        )

        active_df = st.session_state.get("custom_real_df")
        active_name = st.session_state.get("custom_csv_name")
        if active_df is not None:
            st.html(
                f'<div class="sg-foot"><span>Loaded: {escape(str(active_name))}</span>'
                f"<span>{len(active_df):,} rows × {active_df.shape[1]} columns</span></div>"
            )

    if run_synth and "custom_csv_bytes" in st.session_state:
        try:
            spinner_msg = (
                "Training TVAE & auditing synthetic table …"
                if engine_choice == "tvae"
                else "Fitting Gaussian Copula & running quality/privacy audit …"
            )
            with st.spinner(spinner_msg):
                synth_out = get_api(base).synthesize_csv(
                    file_bytes=st.session_state["custom_csv_bytes"],
                    filename=st.session_state["custom_csv_name"],
                    n_rows=n_synth,
                    engine=engine_choice,
                )
            st.session_state["custom_synth_result"] = synth_out
        except ValueError as exc:
            st.error(f"Dataset validation error: {exc}")
        except requests.RequestException as exc:
            st.error(f"Synthesis request failed: {exc}")

    synth_res = st.session_state.get("custom_synth_result")
    if not synth_res:
        st.html(
            '<div class="sg-card empty">NO SYNTHETIC TABLE YET · upload a CSV (or click '
            "LOAD SAMPLE DATASET) and press GENERATE &amp; AUDIT SYNTHETIC DATA</div>"
        )
    else:
        audit = synth_res["audit"]
        schema_info = synth_res["schema_summary"]
        gate_passed = audit["privacy_gate"] == "passed"
        badge_cls = "pass" if gate_passed else "fail"
        badge_txt = "PRIVACY GATE · PASSED" if gate_passed else "PRIVACY GATE · FAILED"

        st.html(
            f'<div class="sg-gate-banner">'
            f'<span class="sg-badge {badge_cls}">{badge_txt}</span>'
            f'<div class="sg-chips">'
            f"<span><small>ENGINE</small>{escape(synth_res['engine_used'].upper())}</span>"
            f"<span><small>GENERATED</small>{synth_res['rows_generated']:,} ROWS</span>"
            f"<span><small>NUMERIC COLS</small>{len(schema_info['numeric_columns'])}</span>"
            f"<span><small>CATEGORICAL COLS</small>{len(schema_info['categorical_columns'])}</span>"
            f"<span><small>CAT TVD SIMILARITY</small>"
            f"{audit['categorical_tvd_similarity'] * 100:.1f}%</span>"
            f"</div></div>"
        )

        k1, k2, k3, k4 = st.columns(4)
        k1.html(
            f'<div class="sg-kpi">{label("Overall Fidelity", "COMPOSITE")}'
            f'<div class="sg-kpi-val">{audit["overall_fidelity_score"] * 100:.1f}'
            f"<small>%</small></div>"
            f'<div class="sg-foot"><span>0–100% scale</span><span>higher is better</span></div>'
            f"</div>"
        )
        k2.html(
            f'<div class="sg-kpi">{label("Numeric Similarity", "1 − MEAN KS")}'
            f'<div class="sg-kpi-val">{audit["numeric_ks_similarity"] * 100:.1f}'
            f"<small>%</small></div>"
            f'<div class="sg-foot"><span>KS shape match</span>'
            f"<span>{len(schema_info['numeric_columns'])} cols</span></div></div>"
        )
        k3.html(
            f'<div class="sg-kpi">{label("Correlation Preservation", "1 − |ΔCORR|")}'
            f'<div class="sg-kpi-val">{audit["correlation_similarity"] * 100:.1f}'
            f"<small>%</small></div>"
            f'<div class="sg-foot"><span>pairwise structure</span><span>Pearson matrix</span></div>'
            f"</div>"
        )
        k4.html(
            f'<div class="sg-kpi">{label("Exact Match Rate", "GATE ≤ 1.00%")}'
            f'<div class="sg-kpi-val">{audit["exact_match_rate"] * 100:.2f}'
            f"<small>%</small></div>"
            f'<div class="sg-foot"><span>memorised rows</span>'
            f"<span>{escape(audit['privacy_gate'])}</span></div></div>"
        )

        synth_full_df = pd.read_csv(io.StringIO(synth_res["csv_content"]))
        dl_name = f"synthetic_{st.session_state.get('custom_csv_name', 'dataset.csv')}"
        st.download_button(
            label=f"Download Synthetic CSV ({len(synth_full_df):,} rows)",
            data=synth_res["csv_content"],
            file_name=dl_name,
            mime="text/csv",
            type="primary",
            width="stretch",
        )

        real_ref_df = st.session_state.get("custom_real_df")
        if real_ref_df is not None:
            p_left, p_right = st.columns(2)
            with p_left, st.container(key="card_real_preview"):
                st.html(label("Real dataset preview", "FIRST 10 ROWS"))
                st.dataframe(real_ref_df.head(10), width="stretch")
            with p_right, st.container(key="card_synth_preview"):
                st.html(label("Synthetic dataset preview", "FIRST 10 ROWS"))
                st.dataframe(pd.DataFrame(synth_res["preview"]), width="stretch")

            with st.container(key="card_dist_compare"):
                st.html(label("Distribution comparison", "REAL VS SYNTHETIC"))
                selected_col = st.selectbox(
                    "Select column to compare", options=list(real_ref_df.columns)
                )
                if selected_col in synth_full_df.columns:
                    st.altair_chart(
                        distribution_chart(real_ref_df, synth_full_df, selected_col),
                        width="stretch",
                    )

# -------------------------------------------------------------- Tab 3: Champion Generator (local)
if "Champion Generator (UCI Adult)" in tab_names:
    with views[2]:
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
    st.sidebar.caption("The UCI Adult Generate tab appears when /generate is enabled locally.")
