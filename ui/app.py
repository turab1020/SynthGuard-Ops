"""SynthGuard-Ops 3-Tab MLOps Control Room: Live Predictor, DP CSV Studio & Drift Monitor.

Run:  streamlit run ui/app.py        (SYNTHGUARD_API_URL, default: the Render API)
Theme: ui/.streamlit/config.toml + ui/style.css (dark, monospace, card layout).
Layout: this file only wires the page; tabs live in ui/views/, shared pieces in ui/components/.
"""

from __future__ import annotations

from pathlib import Path

import requests
import streamlit as st
from client import api_url

HERE = Path(__file__).parent
FAVICON = HERE / "favicon.svg"
st.set_page_config(page_title="SynthGuard-Ops", page_icon=str(FAVICON), layout="wide")
st.html(f"<style>{(HERE / 'style.css').read_text()}</style>")

from components.connection import load_freshness, load_meta  # noqa: E402
from components.layout import hero, sidebar_status, topbar  # noqa: E402
from components.theme import DEFAULT_ENGINES  # noqa: E402
from views import csv_studio, generator, ml_studio, monitor, predictor  # noqa: E402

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

sidebar_status(base, health, caps)
topbar(base, health, load_freshness(base))
hero(studio=ml_studio.available(caps))

tab_names = [
    "Income Predictor (Live MLOps Model)",
    "Custom CSV Synthesizer (Privacy & Audit Studio)",
    "Live MLOps & Drift Monitor",
]
if ml_studio.available(caps):
    tab_names.append(ml_studio.TAB_NAME)
if info.get("generate_enabled"):
    tab_names.append(generator.TAB_NAME)
tabs = st.tabs(tab_names)

with tabs[0]:
    predictor.render(
        base,
        openapi,
        model_audit,
        dataset_prof=str(health.get("dataset_profile") or "uci_adult"),
        storage_backend=str(health.get("storage_backend") or "memory"),
        caps=caps,
    )
with tabs[1]:
    csv_studio.render(base, caps, caps.get("engines", DEFAULT_ENGINES))
with tabs[2]:
    monitor.render(base)
if ml_studio.TAB_NAME in tab_names:
    with tabs[tab_names.index(ml_studio.TAB_NAME)]:
        ml_studio.render(base, caps)
if generator.TAB_NAME in tab_names:
    with tabs[tab_names.index(generator.TAB_NAME)]:
        generator.render(base)
