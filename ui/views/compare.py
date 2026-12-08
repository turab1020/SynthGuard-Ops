"""CSV studio step 5 · Compare & Report: the explained verdict, a real vs synthetic explorer
(column selector, side-by-side distributions), the correlation-difference heatmap, the worst
columns, the class distribution and the downloads (CSV, report, provenance, bundle zip).

Everything is drawn from the step-4 result's fidelity JSON (binned shares and aggregates), so no
rows are needed here. With an older API that does not return fidelity, /lab/fidelity is called
once. The bundle is built by /lab/bundle in memory; nothing is written to disk.
"""

from __future__ import annotations

import json
from pathlib import Path

import requests
import streamlit as st
from components import compare_cards
from components.charts import correlation_heatmap, histogram_chart
from components.connection import get_api
from components.html import label

from views import generation

SS = st.session_state
KEYS = ("cmp_fidelity", "cmp_bundle", "cmp_error")


def _run_key(result: dict) -> str:
    prov = result.get("provenance") or {}
    return f"{(prov.get('output') or {}).get('sha256')}:{prov.get('created_utc')}"


def _fidelity(base: str, result: dict) -> dict | None:
    """The result's fidelity, or /lab/fidelity for an API that does not return it."""
    if result.get("fidelity"):
        return result["fidelity"]
    if not result.get("csv_content"):
        return None
    cached = SS.get("cmp_fidelity")
    if cached and cached[0] == _run_key(result):
        return cached[1]
    try:
        with st.spinner("Comparing real and synthetic …"):
            fid = get_api(base).lab_fidelity(
                SS["custom_csv_bytes"], result["csv_content"].encode(), result.get("target")
            )
    except (ValueError, requests.RequestException) as exc:
        SS["cmp_error"] = f"Could not compare the tables: {exc}"
        return None
    SS["cmp_fidelity"] = (_run_key(result), fid)
    return fid


def _explorer(fid: dict) -> None:
    columns = fid["columns"]
    with st.container(key="card_cmp_explorer"):
        st.html(label("Real vs synthetic explorer", "BINNED SHARES · NO ROWS"))
        names = [c["column"] for c in columns]
        worst = fid["worst_columns"][0]["column"] if fid["worst_columns"] else names[0]
        name = st.selectbox(
            "Column to explore", options=names, index=names.index(worst), key="cmp_column"
        )
        col = next(c for c in columns if c["column"] == name)
        st.html(compare_cards.column_stats(col))
        if col.get("histogram"):
            st.altair_chart(histogram_chart(col["histogram"], name), width="stretch")
        else:
            st.html('<div class="sg-note">No values to compare in this column.</div>')


def _correlations(fid: dict) -> None:
    corr = fid.get("correlation")
    with st.container(key="card_cmp_corr"):
        st.html(label("Correlation difference", "SYNTHETIC − REAL · PEARSON"))
        if corr:
            st.altair_chart(correlation_heatmap(corr), width="stretch")
        st.html(compare_cards.correlation_note(corr))


def _class_distribution(fid: dict) -> None:
    dist = fid.get("class_distribution")
    if not dist:
        return
    with st.container(key="card_cmp_class"):
        st.html(
            label(
                f"Class distribution · {dist['target']}",
                f"LARGEST GAP {dist['max_share_difference']:.1%}",
            )
        )
        st.altair_chart(histogram_chart(dist, dist["target"], height=220), width="stretch")


def _downloads(base: str, result: dict) -> None:
    stem = Path(SS.get("custom_csv_name", "dataset.csv")).stem
    released = bool(result.get("csv_content"))
    with st.container(key="card_cmp_downloads"):
        st.html(label("Downloads", "BUILT IN MEMORY"))
        a, b, c = st.columns(3)
        a.download_button(
            "Report (HTML)",
            data=result["report_html"],
            file_name=f"synthguard_report_{stem}.html",
            mime="text/html",
            width="stretch",
        )
        b.download_button(
            "provenance.json",
            data=json.dumps(result["provenance"], indent=2),
            file_name="provenance.json",
            mime="application/json",
            width="stretch",
        )
        c.download_button(
            "Synthetic CSV",
            data=result.get("csv_content") or "",
            file_name=f"synthetic_{stem}.csv",
            mime="text/csv",
            width="stretch",
            disabled=not released,
        )
        bundle = SS.get("cmp_bundle")
        ready = bundle is not None and bundle[0] == _run_key(result)
        if not released:
            st.html(
                '<div class="sg-note">Nothing was released, so there is no synthetic CSV or '
                "bundle. The report explains why.</div>"
            )
        elif ready:
            st.download_button(
                "Download bundle (.zip)",
                data=bundle[1],
                file_name=f"synthguard_bundle_{stem}.zip",
                mime="application/zip",
                type="primary",
                width="stretch",
            )
        elif st.button("Build download bundle", type="primary", width="stretch"):
            try:
                with st.spinner("Building the bundle …"):
                    data = get_api(base).lab_bundle(
                        result["csv_content"], result["report_html"], result["provenance"]
                    )
            except (ValueError, requests.RequestException) as exc:
                st.error(f"Could not build the bundle: {exc}")
            else:
                SS["cmp_bundle"] = (_run_key(result), data)
                st.rerun()
        st.html(f'<div class="sg-note">{compare_cards.DOWNLOAD_NOTE}</div>')


def render(base: str, caps: dict) -> None:
    """Step 5. Needs a current step-4 result."""
    result = generation.current_result()
    if not result:
        st.html(
            '<div class="sg-card empty">NOTHING TO COMPARE YET · run GENERATE &amp; AUDIT in '
            "step 4 first</div>"
        )
        return
    if "report_html" not in result:
        st.html(
            '<div class="sg-card empty">THIS API DOES NOT BUILD REPORTS · update the lab API '
            "to get the comparison, report and bundle</div>"
        )
        return
    labels = {p["name"]: p["label"] for p in caps["lab"]["presets"]}
    preset_label = labels.get(result["preset"]["name"], result["preset"]["name"])
    st.html(compare_cards.explained_verdict(result["verdict"], result["explanation"], preset_label))
    if SS.get("cmp_error"):
        st.error(SS["cmp_error"])
    fid = _fidelity(base, result)
    if fid and fid["columns"]:
        with st.container(key="card_cmp_summary"):
            st.html(compare_cards.fidelity_summary(fid))
        _explorer(fid)
        left, right = st.columns([1.25, 1])
        with left:
            _correlations(fid)
        with right, st.container(key="card_cmp_worst"):
            st.html(compare_cards.worst_columns(fid))
        _class_distribution(fid)
    elif not result.get("csv_content"):
        st.html(
            '<div class="sg-card empty">NO SYNTHETIC TABLE WAS RELEASED · there is nothing to '
            "compare, but the report below explains the decision</div>"
        )
    _downloads(base, result)
