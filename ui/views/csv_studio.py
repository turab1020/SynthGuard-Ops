"""Tab 2 · CSV Studio, a guided stepper:
1 Upload -> 2 Profile & Clean -> 3 Configure -> 4 Generate & Audit -> 5 Compare & Report.

Session state: `studio_step` / `studio_reached` drive the stepper; `studio_original` keeps the
uploaded file for Undo; `custom_csv_bytes` / `custom_csv_name` / `custom_real_df` hold the
active (possibly cleaned) table that steps 3-4 synthesize; `cfg_*` keep step-3 choices.
"""

from __future__ import annotations

import io
from html import escape
from pathlib import Path

import pandas as pd
import requests
import streamlit as st
from components import lab_cards
from components.charts import distribution_chart, dp_tradeoff_chart
from components.connection import get_api
from components.html import label
from components.sample_data import build_sample_dataset
from components.theme import ENGINE_LABELS, privacy_gate_limits

from views import compare, dataset_lab, generation

SS = st.session_state
NO_TARGET = "(None — unsupervised fidelity & MIA only)"
LAB_KEYS = ("lab_profile", "lab_profile_key", "lab_error", "lab_preview", "lab_applied")
GEN_KEYS = ("gen_result", "gen_result_key", "gen_error", "gen_rec", "gen_rec_key", *compare.KEYS)
TABLE_CFG = ("cfg_target", "cfg_lab_rows", "cfg_balance")  # depend on the loaded table


def _goto(step: int) -> None:
    SS["studio_step"] = step
    SS["studio_reached"] = max(SS.get("studio_reached", 1), step)


def _load(raw: bytes, name: str, df: pd.DataFrame, advance: bool = False) -> None:
    """Make a new table the original and the active dataset; reset later steps."""
    SS["studio_original"] = {"bytes": raw, "name": name, "df": df}
    SS["custom_csv_bytes"], SS["custom_csv_name"], SS["custom_real_df"] = raw, name, df
    for key in (*LAB_KEYS, *GEN_KEYS, *TABLE_CFG, "custom_synth_result", "studio_target"):
        SS.pop(key, None)
    SS["studio_reached"] = 2
    if advance:
        _goto(2)


def _nav(step: int, can_continue: bool = True) -> None:
    back_col, _, next_col = st.columns([1, 2, 1])
    if step > 1 and back_col.button("← Back", key=f"studio_back_{step}", width="stretch"):
        _goto(step - 1)
        st.rerun()
    if step < len(lab_cards.STEPS) and next_col.button(
        f"Continue → {lab_cards.STEPS[step]}",
        key=f"studio_next_{step}",
        type="primary",
        width="stretch",
        disabled=not can_continue,
    ):
        _goto(step + 1)
        st.rerun()


def _step_upload(base: str, caps: dict, engines_avail: list[str]) -> None:
    max_r = int(caps.get("max_rows", 5000))
    max_c = int(caps.get("max_columns", 100))
    min_r = int(caps.get("min_rows", 20))
    tvae_on = "tvae" in engines_avail
    demos = (caps.get("lab") or {}).get("demo_datasets", [])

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
        st.html(f'<div class="sg-note">{lab_cards.IN_MEMORY_NOTE}</div>')

        up_col, sample_col = st.columns([3, 1], vertical_alignment="bottom")
        uploaded = up_col.file_uploader("Upload any tabular CSV", type=["csv"])
        load_sample = sample_col.button("Load Sample Dataset", width="stretch")
        if demos:
            d_col, b_col = st.columns([3, 1], vertical_alignment="bottom")
            demo = d_col.selectbox("Or start from a seeded demo dataset (fully synthetic)", demos)
            if b_col.button("Load demo dataset", type="primary", width="stretch"):
                try:
                    with st.spinner("Generating the demo dataset …"):
                        body = get_api(base).lab_demo(demo)
                    raw = body["csv_content"].encode()
                    _load(raw, body["filename"], pd.read_csv(io.BytesIO(raw)), advance=True)
                    st.rerun()
                except requests.RequestException as exc:
                    st.error(f"Could not load the demo dataset: {exc}")

        if load_sample:
            sample_df = build_sample_dataset()
            buf = sample_df.to_csv(index=False).encode("utf-8")
            _load(buf, "sample_customer_churn.csv", sample_df)
        elif uploaded is not None:
            raw_bytes = uploaded.getvalue()
            curr_sig = (uploaded.name, len(raw_bytes))
            if curr_sig != SS.get("custom_upload_sig"):
                try:
                    parsed_df = pd.read_csv(io.BytesIO(raw_bytes))
                    _load(raw_bytes, uploaded.name, parsed_df)
                    SS["custom_upload_sig"] = curr_sig
                except Exception:
                    st.error("Could not parse the file as CSV.")

        original = SS.get("studio_original")
        if original is not None:
            st.html(
                f'<div class="sg-foot"><span>Loaded: {escape(str(original["name"]))}</span>'
                f"<span>{len(original['df']):,} rows × {original['df'].shape[1]} columns</span>"
                "</div>"
            )
    _nav(1, can_continue="studio_original" in SS)


def _step_configure(base: str, caps: dict, engines_avail: list[str]) -> None:
    active_df = SS.get("custom_real_df")
    if active_df is None:
        st.html('<div class="sg-card empty">LOAD A DATASET IN STEP 1 FIRST</div>')
        _nav(3, can_continue=False)
        return
    target_options = [NO_TARGET] + [str(c) for c in active_df.columns]
    if "cfg_target" in SS:
        wanted = SS["cfg_target"]
    elif "studio_target" in SS:
        wanted = SS["studio_target"]
    elif SS.get("lab_profile"):
        wanted = SS["lab_profile"].get("target")
    else:
        wanted = "churned" if "churned" in target_options else target_options[-1]
    target_idx = target_options.index(wanted) if wanted in target_options else 0
    if generation.available(caps):
        generation.configure(base, caps, target_options, target_idx)
        _nav(3)
        return
    default_eng = "dp_copula" if "dp_copula" in engines_avail else engines_avail[0]
    engine_now = SS.get("cfg_engine", default_eng)

    with st.container(key="card_synth_config"):
        st.html(
            label(
                "Generation settings",
                f"{escape(str(SS.get('custom_csv_name')))} · {len(active_df):,} ROWS",
            )
        )
        c_eng, c_eps, c_tgt = st.columns([1.4, 1.1, 1.2])
        engine_choice = c_eng.selectbox(
            "Synthesis engine",
            options=engines_avail,
            index=engines_avail.index(engine_now) if engine_now in engines_avail else 0,
            format_func=lambda e: ENGINE_LABELS.get(e, e.upper()),
        )
        is_dp_engine = engine_choice in {"dp_copula", "dp_ctgan"}
        epsilon_val = c_eps.slider(
            "Privacy budget (ε)",
            min_value=1.0,
            max_value=10.0,
            value=float(SS.get("cfg_epsilon", 3.0)),
            step=0.5,
            disabled=not is_dp_engine,
            help=(
                "Lower ε injects stronger Laplace/Gaussian noise (stricter privacy); "
                "higher ε preserves more utility."
            ),
        )
        target_choice = c_tgt.selectbox(
            "Select Target Column (TSTR Utility)", options=target_options, index=target_idx
        )
        n_synth = st.slider(
            "Synthetic rows to generate", 50, 2000, int(SS.get("cfg_rows", 500)), step=50
        )
    SS["cfg_engine"], SS["cfg_epsilon"], SS["cfg_rows"] = engine_choice, epsilon_val, n_synth
    SS["cfg_target"] = None if target_choice == NO_TARGET else target_choice
    _nav(3)


def _step_generate(base: str, caps: dict) -> None:
    if "custom_csv_bytes" not in SS:
        st.html('<div class="sg-card empty">LOAD A DATASET IN STEP 1 FIRST</div>')
        _nav(4, can_continue=False)
        return
    if generation.available(caps):
        generation.generate(base, caps)
        _nav(4, can_continue=generation.current_result() is not None)
        return
    engine_choice = SS.get("cfg_engine", "dp_copula")
    epsilon_val = float(SS.get("cfg_epsilon", 3.0))
    n_synth = int(SS.get("cfg_rows", 500))
    selected_target = SS.get("cfg_target")
    is_dp_engine = engine_choice in {"dp_copula", "dp_ctgan"}
    eps_txt = f"ε = {epsilon_val:.1f}" if is_dp_engine else "—"
    with st.container(key="card_synth_run"):
        st.html(
            label("Generate & audit", escape(str(SS.get("custom_csv_name"))))
            + '<div class="sg-chips">'
            f"<span><small>ENGINE</small>{escape(engine_choice.upper())}</span>"
            f"<span><small>DP BUDGET</small>{eps_txt}</span>"
            f"<span><small>ROWS</small>{n_synth:,}</span>"
            f"<span><small>TARGET</small>{escape(str(selected_target or 'none'))}</span></div>"
        )
        run_synth = st.button("Generate & Audit Synthetic Data", type="primary", width="stretch")

    if run_synth:
        try:
            spinner_msg = (
                f"Synthesizing with {engine_choice.upper()} (ε={epsilon_val:.1f}) & computing "
                "privacy-utility tradeoff curve …"
                if is_dp_engine
                else f"Synthesizing with {engine_choice.upper()} & running TSTR/MIA audit …"
            )
            with st.spinner(spinner_msg):
                synth_out = get_api(base).synthesize_csv(
                    file_bytes=SS["custom_csv_bytes"],
                    filename=SS["custom_csv_name"],
                    n_rows=n_synth,
                    engine=engine_choice,
                    epsilon=epsilon_val,
                    target_col=selected_target,
                )
            SS["custom_synth_result"] = synth_out
        except ValueError as exc:
            st.error(f"Dataset validation error: {exc}")
        except requests.RequestException as exc:
            st.error(f"Synthesis request failed: {exc}")
    _results(caps)
    _nav(4, can_continue=False)


def _results(caps: dict) -> None:
    synth_res = st.session_state.get("custom_synth_result")
    if not synth_res:
        st.html(
            '<div class="sg-card empty">NO SYNTHETIC TABLE YET · press GENERATE &amp; AUDIT '
            "to synthesize the dataset with the settings above</div>"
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


def render(base: str, caps: dict, engines_avail: list[str]) -> None:
    """Draw the stepper and the current step."""
    step = int(SS.get("studio_step", 1))
    reached = int(SS.get("studio_reached", 2 if "studio_original" in SS else 1))
    st.html(lab_cards.stepper(step, reached))
    if step == 1:
        _step_upload(base, caps, engines_avail)
    elif step == 2:
        dataset_lab.render(base, caps)
        _nav(2, can_continue="studio_original" in SS and not SS.get("lab_error"))
    elif step == 3:
        _step_configure(base, caps, engines_avail)
    elif step == 4:
        _step_generate(base, caps)
    else:
        compare.render(base, caps)
        _nav(5)
