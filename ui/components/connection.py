"""Cached API client and the metadata every tab needs (health, form schema, capabilities)."""

from __future__ import annotations

import requests
import streamlit as st
from client import Api

from components.theme import FALLBACK_CAPS


@st.cache_resource
def get_api(base: str) -> Api:
    """One HTTP client per API base URL, shared across reruns."""
    return Api(base)


@st.cache_data(ttl=120, show_spinner=False)
def load_meta(base: str) -> tuple[dict, dict, dict, dict, dict]:
    """Wake the API, then read /health, /, /openapi.json, /capabilities and /model/audit."""
    api = get_api(base)
    health = api.wake()
    info = api.info()
    openapi = api.openapi()
    try:
        caps = api.get_capabilities(timeout=15)
    except requests.RequestException:
        caps = dict(FALLBACK_CAPS)
    try:
        model_audit = api.get_model_audit(timeout=15)
    except requests.RequestException:
        model_audit = {}
    return health, info, openapi, caps, model_audit


@st.cache_data(ttl=120, show_spinner=False)
def load_freshness(base: str) -> dict | None:
    """/model/freshness for the top-bar chip; None for an API without it."""
    try:
        return get_api(base).freshness()
    except requests.RequestException:
        return None
