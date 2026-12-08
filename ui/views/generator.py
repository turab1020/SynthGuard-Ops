"""Tab 4 · Champion Generator (only when the API has /generate enabled, i.e. locally)."""

from __future__ import annotations

from html import escape

import pandas as pd
import requests
import streamlit as st
from components.connection import get_api
from components.html import label

TAB_NAME = "Champion Generator (UCI Adult)"


def render(base: str) -> None:
    """Sample rows from the registered champion generator; result kept in st.session_state."""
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
