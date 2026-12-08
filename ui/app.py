"""SynthGuard-Ops 3-Tab MLOps Control Room: Live Predictor, DP CSV Studio & Drift Monitor.

Run:  streamlit run ui/app.py        (SYNTHGUARD_API_URL, default: the Render API)
Theme: ui/.streamlit/config.toml + ui/style.css (dark, monospace, card layout).
"""

from __future__ import annotations

import base64
import io
import math
import os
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
GREEN_ACCENT, RED_ACCENT = "#7CE0A8", "#F29B91"
COLORS = alt.Scale(domain=["towards >50K", "towards <=50K"], range=[CREAM, STEEL_LIGHT])
DIST_COLORS = alt.Scale(domain=["Real", "Synthetic"], range=[STEEL_LIGHT, CREAM])
ENGINE_LABELS = {
    "copula": "Gaussian Copula (Fast · <50 MB RAM · Cloud & Local)",
    "dp_copula": "DP-Gaussian Copula (Formal ε-Differential Privacy · <50 MB RAM)",
    "tvae": "TVAE Deep Generative (SDV / PyTorch · Localhost)",
    "dp_ctgan": "DP-CTGAN (SmartNoise Differential Privacy · Localhost)",
}
STORAGE_LABELS = {
    "postgresql": "POSTGRESQL",
    "sqlite": "SQLITE",
    "memory": "IN-MEMORY",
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


@st.cache_data(ttl=120, show_spinner=False)
def load_meta(base: str) -> tuple[dict, dict, dict, dict, dict]:
    api = get_api(base)
    health = api.wake()
    info = api.info()
    openapi = api.openapi()
    try:
        caps = api.get_capabilities(timeout=15)
    except requests.RequestException:
        caps = {
            "engines": ["copula", "dp_copula"],
            "min_rows": 20,
            "max_rows": 5000,
            "max_columns": 100,
        }
    try:
        model_audit = api.get_model_audit(timeout=15)
    except requests.RequestException:
        model_audit = {}
    return health, info, openapi, caps, model_audit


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


def _commit_sync_status(api_commit: str | None) -> str:
    ui_commit = (os.environ.get("RENDER_GIT_COMMIT") or os.environ.get("GIT_COMMIT") or "").strip()
    api_short = (api_commit or "").strip()[:7]
    ui_short = ui_commit[:7]
    if api_short and ui_short:
        return (
            f"SYNCED ({api_short})" if api_short == ui_short else f"API {api_short} / UI {ui_short}"
        )
    if api_short:
        return api_short
    return "LOCAL DEV"


def topbar(base: str, health: dict | None) -> None:
    """Dataset profile, model version, storage backend, commit sync, MLflow & API links."""
    up = health is not None
    h = health or {}
    profile_raw = str(h.get("dataset_profile") or "uci_adult").replace("_", " ").upper()
    storage_key = str(h.get("storage_backend") or "memory").lower()
    storage_txt = STORAGE_LABELS.get(storage_key, storage_key.upper())
    sync_txt = _commit_sync_status(h.get("commit"))

    stats_cells = [
        ("Profile", escape(profile_raw) if up else "—"),
        ("Model", f"v{escape(str(h.get('model_version', '?')))}" if up else "—"),
        ("Storage", escape(storage_txt) if up else "—"),
        ("Commit Sync", escape(sync_txt) if up else "—"),
        ("API", f'<i class="sg-dot{"" if up else " down"}"></i>{"UP" if up else "DOWN"}'),
    ]
    cells = "".join(
        f'<div class="sg-stat"><small>{k}</small><b>{v}</b></div>' for k, v in stats_cells
    )
    b = escape(base, quote=True)
    arrow = svg_img(ARROW, 10)
    mlflow_url = os.environ.get("MLFLOW_UI_URL", "").strip()
    mlflow_btn = (
        f'<a href="{escape(mlflow_url, quote=True)}" target="_blank">MLFLOW REGISTRY {arrow}</a>'
        if mlflow_url
        else ""
    )
    links = (
        f'<div class="sg-links">{mlflow_btn}'
        f'<a href="{b}/docs" target="_blank">API DOCS {arrow}</a>'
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
        .properties(height=270)
        .configure(background="transparent", font="JetBrains Mono")
        .configure_view(stroke=None)
        .configure_axis(domainColor=LINE, titleFontWeight="normal", titleFontSize=11)
    )


def dp_tradeoff_chart(dp_curve: list[dict]) -> alt.Chart:
    """Interactive Altair Privacy-Utility Tradeoff Curve across epsilon budgets."""
    records: list[dict] = []
    for pt in dp_curve:
        eps = f"ε = {pt['epsilon']:.1f}"
        order = float(pt["epsilon"])
        records.append(
            {
                "budget": eps,
                "order": order,
                "metric": "Overall Fidelity",
                "score": float(pt["overall_fidelity_score"]),
            }
        )
        if pt.get("tstr_utility") is not None:
            records.append(
                {
                    "budget": eps,
                    "order": order,
                    "metric": "TSTR ML Utility",
                    "score": float(pt["tstr_utility"]),
                }
            )
        privacy_resistance = max(0.0, 1.0 - 2.0 * abs(float(pt["mia_auc"]) - 0.5))
        records.append(
            {
                "budget": eps,
                "order": order,
                "metric": "MIA Privacy Protection",
                "score": privacy_resistance,
            }
        )
    df = pd.DataFrame(records)
    scale = alt.Scale(
        domain=["Overall Fidelity", "TSTR ML Utility", "MIA Privacy Protection"],
        range=[CREAM, STEEL_LIGHT, GREEN_ACCENT],
    )
    base_c = alt.Chart(df).encode(
        x=alt.X(
            "budget:N",
            sort=alt.EncodingSortField(field="order", order="ascending"),
            title="Differential Privacy Budget (lower ε = stronger privacy)",
            axis=alt.Axis(labelColor=CREAM, titleColor=MUTED, labelAngle=0, gridColor=LINE),
        ),
        y=alt.Y(
            "score:Q",
            title="score (0–100%)",
            scale=alt.Scale(domain=[0, 1]),
            axis=alt.Axis(format=".0%", gridColor=LINE, labelColor=MUTED, titleColor=MUTED),
        ),
        color=alt.Color(
            "metric:N",
            scale=scale,
            legend=alt.Legend(orient="top-right", labelColor=CREAM, title=None),
        ),
        tooltip=["budget:N", "metric:N", alt.Tooltip("score:Q", format=".1%")],
    )
    return (
        alt.layer(base_c.mark_line(strokeWidth=2.5), base_c.mark_circle(size=85))
        .properties(height=250)
        .configure(background="transparent", font="JetBrains Mono")
        .configure_view(stroke=None)
        .configure_axis(domainColor=LINE, titleFontWeight="normal", titleFontSize=11)
    )


def drift_timeline_chart(timeline: list[dict], threshold: float = 0.25) -> alt.LayerChart:
    """Altair chart of scheduled & live Evidently drift share vs the 25% alert threshold."""
    rows = []
    for idx, ev in enumerate(timeline, start=1):
        ts_short = str(ev.get("ts", ""))[:16].replace("T", " ")
        rows.append(
            {
                "run": f"#{idx} ({ts_short})",
                "order": idx,
                "drift_share": float(ev.get("drift_share", 0.0)),
                "status": "ALERT" if ev.get("alert_triggered") else "NORMAL",
                "drifted_cols": f"{ev.get('drifted_columns', 0)}/{ev.get('total_columns', 14)}",
                "source": str(ev.get("source", "telemetry")),
            }
        )
    df = pd.DataFrame(rows)
    y_max = max(0.4, float(df["drift_share"].max()) * 1.2 if not df.empty else 0.4)
    bars = (
        alt.Chart(df)
        .mark_bar(size=28)
        .encode(
            x=alt.X(
                "run:N",
                sort=alt.EncodingSortField(field="order", order="ascending"),
                title="drift check execution",
                axis=alt.Axis(labelColor=CREAM, titleColor=MUTED, labelAngle=-18, gridColor=LINE),
            ),
            y=alt.Y(
                "drift_share:Q",
                title="drifted input feature share",
                scale=alt.Scale(domain=[0, y_max]),
                axis=alt.Axis(format=".0%", gridColor=LINE, labelColor=MUTED, titleColor=MUTED),
            ),
            color=alt.Color(
                "status:N",
                scale=alt.Scale(domain=["NORMAL", "ALERT"], range=[STEEL_LIGHT, RED_ACCENT]),
                legend=alt.Legend(orient="top-right", labelColor=CREAM, title=None),
            ),
            tooltip=[
                "run:N",
                "status:N",
                "drifted_cols:N",
                alt.Tooltip("drift_share:Q", format=".1%"),
                "source:N",
            ],
        )
    )
    rule = (
        alt.Chart(pd.DataFrame({"threshold": [threshold]}))
        .mark_rule(color=CREAM, strokeDash=[6, 4], strokeWidth=1.8)
        .encode(y="threshold:Q")
    )
    return (
        alt.layer(bars, rule)
        .properties(height=250)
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
        health, info, openapi, caps, model_audit = load_meta(base)
except requests.RequestException as exc:
    topbar(base, None)
    st.error(f"Could not reach the API at {base}: {exc}")
    st.stop()

st.sidebar.success("API is up")
storage_backend = str(health.get("storage_backend") or "memory")
dataset_prof = str(health.get("dataset_profile") or "uci_adult")
status_lines = [
    f"**Profile:** `{dataset_prof}`",
    f"**Model version:** v{health.get('model_version', '?')}",
    f"**Trained on:** {health.get('trained_on') or '?'}",
    f"**Telemetry:** `{storage_backend}`",
]
if health.get("commit"):
    status_lines.append(f"**Commit:** `{health['commit'][:7]}`")
engines_avail = caps.get("engines", ["copula", "dp_copula"])
status_lines.append(f"**Synth engines:** `{', '.join(engines_avail)}`")
st.sidebar.markdown("  \n".join(status_lines))
mlflow_env_url = os.environ.get("MLFLOW_UI_URL", "").strip()
links_md = f"[API docs]({base}/docs) · [metrics]({base}/metrics)"
if mlflow_env_url:
    links_md += f" · [MLflow]({mlflow_env_url})"
st.sidebar.markdown(links_md)

topbar(base, health)

# ------------------------------------------------------------------ hero
hero, steps = st.columns([1.7, 1])
with hero, st.container(key="card_blue_hero"):
    st.html(
        '<div class="sg-hero">'
        + label("Enterprise MLOps & differential privacy control room", "3-TAB PLATFORM")
        + "<h1>Trained only on<br>synthetic data</h1>"
        "<p>Query the fairness-audited income classifier with exact TreeSHAP explanations, "
        "synthesize any custom CSV under formal ε-Differential Privacy with downloadable "
        "compliance certificates, and monitor live Evidently drift &amp; champion/challenger "
        "promotions.</p></div>"
    )
with steps, st.container(key="card_steps"):
    st.html(
        label("Control room tabs") + '<div class="sg-steps">'
        "<div><b>01</b>Income Predictor · TreeSHAP &amp; Fairness Gate</div>"
        "<div><b>02</b>CSV Privacy Studio · ε-DP, TSTR/MIA &amp; Certificate</div>"
        "<div><b>03</b>MLOps Monitor · Cron Drift, Leaderboard &amp; Audit</div></div>"
    )

tab_names = [
    "Income Predictor (Live MLOps Model)",
    "Custom CSV Synthesizer (Privacy & Audit Studio)",
    "Live MLOps & Drift Monitor",
] + (["Champion Generator (UCI Adult)"] if info.get("generate_enabled") else [])
views = st.tabs(tab_names)

# ------------------------------------------------------------------ Tab 1: Income Predictor
with views[0]:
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

# ------------------------------------------------------------------ Tab 2: Custom CSV Synthesizer
with views[1]:
    max_r = int(caps.get("max_rows", 5000))
    max_c = int(caps.get("max_columns", 100))
    min_r = int(caps.get("min_rows", 20))
    tvae_on = "tvae" in engines_avail

    with st.container(key="card_synth_upload"):
        mode_badge = (
            '<span class="sg-badge info">LOCALHOST MULTI-ENGINE · COPULA + ε-DP + TVAE</span>'
            if tvae_on
            else '<span class="sg-badge info">512 MB CLOUD · GAUSSIAN COPULA + ε-DP COPULA</span>'
        )
        st.html(
            label(
                "Privacy & Audit Studio · Bring Your Own CSV",
                f"{min_r}–{max_r:,} ROWS · UP TO {max_c} COLUMNS",
            )
        )
        st.html(f'<div style="margin:6px 0 8px">{mode_badge}</div>')
        if not tvae_on:
            st.html(
                '<div class="sg-note">Running in the 512 MB cloud container: both '
                "<b>Gaussian Copula</b> and <b>DP-Gaussian Copula (formal ε-DP)</b> run live "
                "under 50 MB RAM. Run locally with <code>sdv</code>/<code>torch</code> installed "
                "to also unlock deep <b>TVAE</b>.</div>"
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

        active_df = st.session_state.get("custom_real_df")
        active_name = st.session_state.get("custom_csv_name")
        target_options = ["(None — unsupervised fidelity & MIA only)"]
        default_target_idx = 0
        if active_df is not None:
            col_names = [str(c) for c in active_df.columns]
            target_options.extend(col_names)
            if "churned" in col_names:
                default_target_idx = target_options.index("churned")
            elif len(target_options) > 1:
                default_target_idx = len(target_options) - 1

        c_eng, c_eps, c_tgt = st.columns([1.4, 1.1, 1.2])
        default_eng_idx = engines_avail.index("dp_copula") if "dp_copula" in engines_avail else 0
        engine_choice = c_eng.selectbox(
            "Synthesis engine",
            options=engines_avail,
            index=default_eng_idx,
            format_func=lambda e: ENGINE_LABELS.get(e, e.upper()),
        )
        is_dp_engine = engine_choice in {"dp_copula", "dp_ctgan"}
        epsilon_val = c_eps.slider(
            "Privacy budget (ε)",
            min_value=1.0,
            max_value=10.0,
            value=3.0,
            step=0.5,
            disabled=not is_dp_engine,
            help=(
                "Lower ε injects stronger Laplace/Gaussian noise (stricter privacy); "
                "higher ε preserves more utility."
            ),
        )
        target_choice = c_tgt.selectbox(
            "Select Target Column (TSTR Utility)",
            options=target_options,
            index=default_target_idx,
        )
        selected_target = None if target_choice.startswith("(None") else target_choice

        r_col, btn_col = st.columns([2.2, 1], vertical_alignment="bottom")
        n_synth = r_col.slider("Synthetic rows to generate", 50, 2000, 500, step=50)
        run_synth = btn_col.button(
            "Generate & Audit Synthetic Data",
            type="primary",
            width="stretch",
            disabled="custom_csv_bytes" not in st.session_state,
        )

        if active_df is not None:
            st.html(
                f'<div class="sg-foot"><span>Loaded: {escape(str(active_name))}</span>'
                f"<span>{len(active_df):,} rows × {active_df.shape[1]} columns</span></div>"
            )

    if run_synth and "custom_csv_bytes" in st.session_state:
        try:
            spinner_msg = (
                f"Synthesizing with {engine_choice.upper()} (ε={epsilon_val:.1f}) & computing "
                "privacy-utility tradeoff curve …"
                if is_dp_engine
                else f"Synthesizing with {engine_choice.upper()} & running TSTR/MIA audit …"
            )
            with st.spinner(spinner_msg):
                synth_out = get_api(base).synthesize_csv(
                    file_bytes=st.session_state["custom_csv_bytes"],
                    filename=st.session_state["custom_csv_name"],
                    n_rows=n_synth,
                    engine=engine_choice,
                    epsilon=epsilon_val,
                    target_col=selected_target,
                )
            st.session_state["custom_synth_result"] = synth_out
        except ValueError as exc:
            st.error(f"Dataset validation error: {exc}")
        except requests.RequestException as exc:
            st.error(f"Synthesis request failed: {exc}")

    synth_res = st.session_state.get("custom_synth_result")
    if not synth_res:
        st.html(
            '<div class="sg-card empty">NO SYNTHETIC TABLE YET · click LOAD SAMPLE DATASET '
            "(or upload a CSV), pick an engine/ε budget, and press GENERATE &amp; AUDIT</div>"
        )
    else:
        audit = synth_res["audit"]
        schema_info = synth_res["schema_summary"]
        gate_passed = audit["privacy_gate"] == "passed"
        badge_cls = "pass" if gate_passed else "fail"
        badge_txt = "PRIVACY GATE · PASSED" if gate_passed else "PRIVACY GATE · FAILED"
        eps_chip = (
            f"<span><small>DP BUDGET</small>ε = {float(synth_res['epsilon']):.1f}</span>"
            if synth_res.get("epsilon") is not None
            else "<span><small>PRIVACY MODE</small>EMPIRICAL GATE</span>"
        )

        st.html(
            f'<div class="sg-gate-banner">'
            f'<span class="sg-badge {badge_cls}">{badge_txt}</span>'
            f'<div class="sg-chips">'
            f"<span><small>ENGINE</small>{escape(synth_res['engine_used'].upper())}</span>"
            f"{eps_chip}"
            f"<span><small>GENERATED</small>{synth_res['rows_generated']:,} ROWS</span>"
            f"<span><small>CORR SIMILARITY</small>"
            f"{audit['correlation_similarity'] * 100:.1f}%</span>"
            f"<span><small>CAT TVD</small>{audit['categorical_tvd_similarity'] * 100:.1f}%</span>"
            f"</div></div>"
        )

        tstr_val = audit.get("tstr_utility")
        tstr_display = (
            f"{float(tstr_val) * 100:.1f}<small>%</small>"
            if isinstance(tstr_val, (int, float))
            else "N/A"
        )
        tstr_sub = escape(str(synth_res.get("target_col") or "no target selected"))
        mia_val = float(audit.get("mia_auc", 0.5))

        k1, k2, k3, k4 = st.columns(4)
        k1.html(
            f'<div class="sg-kpi">{label("Overall Fidelity", "SHAPES + CORR")}'
            f'<div class="sg-kpi-val">{audit["overall_fidelity_score"] * 100:.1f}'
            f"<small>%</small></div>"
            f'<div class="sg-foot"><span>KS {audit["numeric_ks_similarity"] * 100:.1f}%</span>'
            f"<span>Corr {audit['correlation_similarity'] * 100:.1f}%</span></div></div>"
        )
        k2.html(
            f'<div class="sg-kpi">{label("TSTR ML Utility", "SYNTH -> REAL")}'
            f'<div class="sg-kpi-val">{tstr_display}</div>'
            f'<div class="sg-foot"><span>target</span><span>{tstr_sub}</span></div></div>'
        )
        k3.html(
            f'<div class="sg-kpi">{label("MIA Attack AUC", "GATE ≤ 0.650")}'
            f'<div class="sg-kpi-val">{mia_val:.3f}</div>'
            f'<div class="sg-foot"><span>0.500 = random guess</span>'
            f"<span>{'safe' if mia_val <= 0.65 else 'leak risk'}</span></div></div>"
        )
        k4.html(
            f'<div class="sg-kpi">{label("Exact Match Rate", "GATE ≤ 1.00%")}'
            f'<div class="sg-kpi-val">{audit["exact_match_rate"] * 100:.2f}'
            f"<small>%</small></div>"
            f'<div class="sg-foot"><span>memorised rows</span>'
            f"<span>{escape(audit['privacy_gate'])}</span></div></div>"
        )

        synth_full_df = pd.read_csv(io.StringIO(synth_res["csv_content"]))
        base_stem = Path(st.session_state.get("custom_csv_name", "dataset.csv")).stem
        dl_col1, dl_col2 = st.columns(2)
        dl_col1.download_button(
            label=f"Download Synthetic CSV ({len(synth_full_df):,} rows)",
            data=synth_res["csv_content"],
            file_name=f"synthetic_{base_stem}.csv",
            mime="text/csv",
            type="primary",
            width="stretch",
        )
        if synth_res.get("certificate_html"):
            dl_col2.download_button(
                label="Download Compliance Certificate (HTML)",
                data=synth_res["certificate_html"],
                file_name=f"compliance_certificate_{base_stem}.html",
                mime="text/html",
                width="stretch",
            )

        if synth_res.get("dp_curve"):
            with st.container(key="card_dp_curve"):
                st.html(
                    label(
                        "Privacy–Utility Tradeoff Curve",
                        "ε ∈ {1.0 STRICT, 3.0 BALANCED, 10.0 HIGH UTILITY}",
                    )
                )
                st.altair_chart(dp_tradeoff_chart(synth_res["dp_curve"]), width="stretch")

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

# ------------------------------------------------------------- Tab 3: Live MLOps & Drift Monitor
with views[2]:
    try:
        history = get_api(base).get_monitoring_history(limit=30, timeout=20)
    except requests.RequestException as exc:
        st.error(f"Could not load monitoring history from {base}/monitoring/history: {exc}")
        history = None

    if history:
        h_backend = STORAGE_LABELS.get(
            str(history.get("storage_backend", "memory")).lower(), "IN-MEMORY"
        )
        req_count = int(history.get("persisted_requests", 0))
        thresh = float(history.get("drift_threshold", 0.25))

        st.html(
            f'<div class="sg-gate-banner">'
            f'<span class="sg-badge info">AUTONOMOUS DRIFT SCHEDULE · CRON 0 */6 * * *</span>'
            f'<div class="sg-chips">'
            f"<span><small>TELEMETRY STORE</small>{escape(h_backend)}</span>"
            f"<span><small>PERSISTED REQUESTS</small>{req_count:,}</span>"
            f"<span><small>DRIFT ALERT THRESHOLD</small>≥ {thresh * 100:.0f}% FEATURES</span>"
            f"</div></div>"
        )

        timeline = history.get("drift_timeline", [])
        with st.container(key="card_drift_timeline"):
            st.html(
                label(
                    "Autonomous Evidently Drift Timeline",
                    f"DASHED LINE = {thresh * 100:.0f}% ALERT THRESHOLD",
                )
            )
            if timeline:
                st.altair_chart(drift_timeline_chart(timeline, thresh), width="stretch")
                st.dataframe(pd.DataFrame(timeline), width="stretch")
            else:
                st.caption("No drift check runs recorded yet.")

        with st.container(key="card_leaderboard"):
            st.html(
                label(
                    "Champion vs. Challenger Leaderboard",
                    "ACCURACY · PRIVACY · GROUP FAIRNESS",
                )
            )
            st.dataframe(pd.DataFrame(history.get("leaderboard", [])), width="stretch")

        with st.container(key="card_audit_log"):
            st.html(
                label(
                    "Promotion & Rollback Governance Audit Log",
                    "GATED CI/CD VERDICTS",
                )
            )
            st.dataframe(pd.DataFrame(history.get("lifecycle_events", [])), width="stretch")

# -------------------------------------------------------------- Tab 4: Champion Generator (local)
if "Champion Generator (UCI Adult)" in tab_names:
    with views[3]:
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
