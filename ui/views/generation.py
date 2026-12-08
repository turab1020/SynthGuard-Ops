"""CSV studio steps 3-4 with the lab API: choose Safer / Balanced / More accurate, see the
recommendation, then generate 3 candidates and read the gates and the verdict.

Uses the active (cleaned) table from step 2 (`custom_csv_bytes`) and the target chosen there, so
nothing is uploaded again by the user. Settings live in `cfg_*` keys so they survive steps.
"""

from __future__ import annotations

import io
from html import escape
from pathlib import Path

import pandas as pd
import requests
import streamlit as st
from components import gen_cards
from components.charts import distribution_chart
from components.connection import get_api
from components.html import label

SS = st.session_state
NO_TARGET = "(None — unsupervised fidelity & MIA only)"
BALANCE_METHOD = "smote"


def available(caps: dict) -> bool:
    """True when the API offers /lab/generate (the lab image); otherwise the old flow is used."""
    return bool((caps.get("lab") or {}).get("generate"))


def _data_key() -> tuple:
    raw = SS.get("custom_csv_bytes", b"")
    return (SS.get("custom_csv_name"), len(raw), hash(raw))


def _config() -> dict:
    return {
        "preset": SS.get("cfg_preset", "balanced"),
        "target": SS.get("cfg_target"),
        "n_rows": int(SS.get("cfg_lab_rows", 0)) or None,
        "balance": BALANCE_METHOD if SS.get("cfg_balance") and SS.get("cfg_target") else None,
    }


def _recommendation(base: str) -> dict | None:
    """/lab/recommend for the active table, cached per table."""
    key = _data_key()
    if SS.get("gen_rec_key") != key:
        try:
            with st.spinner("Choosing an engine for this table …"):
                SS["gen_rec"] = get_api(base).lab_recommend(
                    SS["custom_csv_bytes"], SS.get("custom_csv_name", "dataset.csv")
                )
            SS["gen_rec_key"] = key
        except (ValueError, requests.RequestException) as exc:
            st.error(f"Could not get a recommendation: {exc}")
            return None
    return SS.get("gen_rec")


def configure(base: str, caps: dict, target_options: list[str], target_idx: int) -> None:
    """Step 3: the three-position control with its mapping, recommendation, target, options."""
    lab = caps["lab"]
    presets = lab["presets"]
    names = [p["name"] for p in presets]
    labels = {p["name"]: p["label"] for p in presets}
    current = SS.get("cfg_preset", lab.get("default_preset", "balanced"))
    active_df = SS["custom_real_df"]

    with st.container(key="card_gen_preset"):
        st.html(label("Privacy ↔ accuracy", "ONE CONTROL · THREE PRESETS"))
        choice = st.select_slider(
            "What matters more for this release?",
            options=names,
            value=current if current in names else names[1],
            format_func=labels.get,
        )
        p = next(x for x in presets if x["name"] == choice)
        st.html(f'<div class="sg-note">{escape(p["summary"])}</div>')
        st.html(gen_cards.preset_mapping_table(presets, choice))

    rec = _recommendation(base)
    left, right = st.columns([1.1, 1])
    if rec:
        left.html(gen_cards.recommendation_card(rec["recommendations"][choice], labels[choice]))
    with right, st.container(key="card_gen_options"):
        st.html(label("Run settings", f"{len(active_df):,} ROWS IN THE ACTIVE TABLE"))
        target_choice = st.selectbox(
            "Target column (TSTR vs TRTR)", options=target_options, index=target_idx
        )
        max_rows = min(int(caps.get("max_rows", 5000)), 5000)
        default_rows = int(SS.get("cfg_lab_rows", min(len(active_df), max_rows)))
        n_rows = st.slider(
            "Synthetic rows per candidate", 50, max_rows, min(default_rows, max_rows), step=50
        )
        has_target = target_choice != NO_TARGET
        balance = st.checkbox(
            "Balance classes before generating (SMOTE, opt-in)",
            value=bool(SS.get("cfg_balance")) and has_target,
            disabled=not has_target,
            help=gen_cards.BALANCE_NOTE,
        )
        st.html(f'<div class="sg-note">{gen_cards.BALANCE_NOTE}</div>')
    SS["cfg_preset"], SS["cfg_lab_rows"], SS["cfg_balance"] = choice, n_rows, balance
    SS["cfg_target"] = None if target_choice == NO_TARGET else target_choice


def _run(base: str, cfg: dict) -> None:
    try:
        with st.spinner("Generating 3 candidates and auditing each against a real hold-out …"):
            SS["gen_result"] = get_api(base).lab_generate(
                SS["custom_csv_bytes"], SS.get("custom_csv_name", "dataset.csv"), **cfg
            )
        SS["gen_result_key"] = (_data_key(), tuple(sorted(cfg.items())))
        SS.pop("gen_error", None)
    except ValueError as exc:
        SS["gen_error"] = f"The lab could not generate from this table: {exc}"
    except requests.RequestException as exc:
        SS["gen_error"] = f"Generation request failed: {exc}"


def generate(base: str, caps: dict) -> None:
    """Step 4: run, then verdict banner, candidates side by side, gates table, downloads."""
    cfg = _config()
    labels = {p["name"]: p["label"] for p in caps["lab"]["presets"]}
    preset_label = labels.get(cfg["preset"], cfg["preset"])
    with st.container(key="card_gen_run"):
        st.html(
            label("Generate & audit", escape(str(SS.get("custom_csv_name")).upper()))
            + '<div class="sg-chips">'
            f"<span><small>PRESET</small>{escape(preset_label)}</span>"
            f"<span><small>TARGET</small>{escape(str(cfg['target'] or 'none'))}</span>"
            f"<span><small>ROWS</small>{cfg['n_rows'] or 'same as data'}</span>"
            f"<span><small>BALANCE</small>{cfg['balance'] or 'off'}</span></div>"
        )
        if st.button("Generate 3 candidates & audit", type="primary", width="stretch"):
            _run(base, cfg)
    if SS.get("gen_error"):
        st.error(SS["gen_error"])
        return
    result = SS.get("gen_result")
    if not result or SS.get("gen_result_key") != (_data_key(), tuple(sorted(cfg.items()))):
        st.html(
            '<div class="sg-card empty">NO CANDIDATES YET · press GENERATE to build 3 fixed-seed '
            "candidates, gate them and get a verdict</div>"
        )
        return
    _show(result, preset_label)


def _show(result: dict, preset_label: str) -> None:
    st.html(gen_cards.verdict_banner(result["verdict"], preset_label))
    cands = result["candidates"]
    for col, cand in zip(st.columns(len(cands)), cands, strict=True):
        col.html(gen_cards.candidate_card(cand, result["chosen"]))
    with st.container(key="card_gen_gates"):
        st.html(label("Gates", "PRIVACY DECIDES ELIGIBILITY · UTILITY RANKS"))
        st.html(gen_cards.gates_table(cands))
    st.html(gen_cards.notes_card(result["notes"]))
    if not result.get("csv_content"):
        return
    synth = pd.read_csv(io.StringIO(result["csv_content"]))
    stem = Path(SS.get("custom_csv_name", "dataset.csv")).stem
    st.download_button(
        f"Download chosen synthetic CSV ({len(synth):,} rows)",
        data=result["csv_content"],
        file_name=f"synthetic_{stem}.csv",
        mime="text/csv",
        type="primary",
        width="stretch",
    )
    real = SS.get("custom_real_df")
    if real is None:
        return
    left, right = st.columns(2)
    with left, st.container(key="card_gen_real"):
        st.html(label("Real (active table)", "FIRST 10 ROWS"))
        st.dataframe(real.head(10), width="stretch")
    with right, st.container(key="card_gen_synth"):
        st.html(label("Chosen synthetic", "FIRST 10 ROWS"))
        st.dataframe(synth.head(10), width="stretch")
    with st.container(key="card_gen_dist"):
        st.html(label("Distribution comparison", "REAL VS CHOSEN SYNTHETIC"))
        options = list(real.columns)
        target = SS.get("cfg_target")
        col = st.selectbox(
            "Column to compare",
            options=options,
            index=options.index(target) if target in options else 0,
            key="gen_dist_col",
        )
        if col in synth.columns:
            st.altair_chart(distribution_chart(real, synth, col), width="stretch")
