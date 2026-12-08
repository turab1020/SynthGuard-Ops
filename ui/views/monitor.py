"""Tab 3 · Live MLOps & Drift Monitor: drift timeline, leaderboard and promotion audit log."""

from __future__ import annotations

from html import escape

import pandas as pd
import requests
import streamlit as st
from components.charts import drift_timeline_chart
from components.connection import get_api
from components.html import label
from components.theme import STORAGE_LABELS


def render(base: str) -> None:
    """Draw the monitor tab from GET /monitoring/history."""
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
