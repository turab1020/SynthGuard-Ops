"""Page chrome: the top bar, the sidebar status block and the hero cards."""

from __future__ import annotations

import os
from html import escape

import streamlit as st

from components.html import commit_sync_status, label, svg_img
from components.predict_cards import freshness_title, freshness_value
from components.theme import ARROW, DEFAULT_ENGINES, LOGO, STORAGE_LABELS


def public_url(base: str) -> str:
    """Base URL for links the browser opens. Inside docker compose the UI reaches the API by
    service name (http://lab-api:8000), which a browser cannot; SYNTHGUARD_PUBLIC_API_URL fixes
    the links without changing where the UI sends requests."""
    return (os.environ.get("SYNTHGUARD_PUBLIC_API_URL") or base).strip().rstrip("/")


def topbar(base: str, health: dict | None, fresh: dict | None = None) -> None:
    """Dataset profile, model version (with its age when the API reports freshness), storage
    backend, commit sync, MLflow & API links."""
    up = health is not None
    h = health or {}
    profile_raw = str(h.get("dataset_profile") or "uci_adult").replace("_", " ").upper()
    storage_key = str(h.get("storage_backend") or "memory").lower()
    storage_txt = STORAGE_LABELS.get(storage_key, storage_key.upper())
    sync_txt = commit_sync_status(h.get("commit"))

    stats_cells = [
        ("Profile", escape(profile_raw) if up else "—"),
        (
            "Model",
            (
                f'<span title="{escape(freshness_title(fresh), quote=True)}">'
                f"{freshness_value(fresh)}</span>"
                if up and fresh
                else f"v{escape(str(h.get('model_version', '?')))}"
                if up
                else "—"
            ),
        ),
        ("Storage", escape(storage_txt) if up else "—"),
        ("Commit Sync", escape(sync_txt) if up else "—"),
        ("API", f'<i class="sg-dot{"" if up else " down"}"></i>{"UP" if up else "DOWN"}'),
    ]
    cells = "".join(
        f'<div class="sg-stat"><small>{k}</small><b>{v}</b></div>' for k, v in stats_cells
    )
    b = escape(public_url(base), quote=True)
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


def sidebar_status(base: str, health: dict, caps: dict) -> None:
    """ "API is up" box, model/profile facts and the docs/metrics links under the API URL."""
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
    engines_avail = caps.get("engines", DEFAULT_ENGINES)
    status_lines.append(f"**Synth engines:** `{', '.join(engines_avail)}`")
    st.sidebar.markdown("  \n".join(status_lines))
    mlflow_env_url = os.environ.get("MLFLOW_UI_URL", "").strip()
    link = public_url(base)
    links_md = f"[API docs]({link}/docs) · [metrics]({link}/metrics)"
    if mlflow_env_url:
        links_md += f" · [MLflow]({mlflow_env_url})"
    st.sidebar.markdown(links_md)


def hero(studio: bool = False) -> None:
    """Blue headline card and the "control room tabs" card next to it (4 tabs with ML Studio)."""
    hero_col, steps = st.columns([1.7, 1])
    with hero_col, st.container(key="card_blue_hero"):
        st.html(
            '<div class="sg-hero">'
            + label(
                "Enterprise MLOps & differential privacy control room",
                f"{4 if studio else 3}-TAB PLATFORM",
            )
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
            "<div><b>03</b>MLOps Monitor · Cron Drift, Leaderboard &amp; Audit</div>"
            + ("<div><b>04</b>ML Studio · Features, AutoML &amp; Explain</div>" if studio else "")
            + "</div>"
        )
