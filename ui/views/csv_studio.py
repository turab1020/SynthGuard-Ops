"""Tab 2 · Custom CSV Synthesizer: upload or sample CSV -> synthesize -> privacy/utility audit."""

from __future__ import annotations

import io
from html import escape
from pathlib import Path

import pandas as pd
import requests
import streamlit as st
from components.charts import distribution_chart, dp_tradeoff_chart
from components.connection import get_api
from components.html import label
from components.sample_data import build_sample_dataset
from components.theme import ENGINE_LABELS, privacy_gate_limits


def render(base: str, caps: dict, engines_avail: list[str]) -> None:
    """Draw the CSV studio; the upload and last result live in st.session_state["custom_*"]."""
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
        gate_limits = privacy_gate_limits(caps)
        mia_max, match_max = gate_limits["max_mia_auc"], gate_limits["max_exact_match_rate"]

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
            f'<div class="sg-kpi">{label("MIA Attack AUC", f"GATE ≤ {mia_max:.3f}")}'
            f'<div class="sg-kpi-val">{mia_val:.3f}</div>'
            f'<div class="sg-foot"><span>0.500 = random guess</span>'
            f"<span>{'safe' if mia_val <= mia_max else 'leak risk'}</span></div></div>"
        )
        k4.html(
            f'<div class="sg-kpi">{label("Exact Match Rate", f"GATE ≤ {match_max * 100:.2f}%")}'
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
