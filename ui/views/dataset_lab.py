"""CSV studio step 2 · Profile & Clean: health score, issues with fixes, preview/apply/undo,
PII, target suggestions, leakage and class-balance warnings (all via the API's /lab routes)."""

from __future__ import annotations

import io

import pandas as pd
import requests
import streamlit as st
from components import lab_cards
from components.connection import get_api
from components.html import label

SS = st.session_state
NO_TARGET = "(no target)"


def _signature(data: dict) -> tuple:
    return (data["name"], len(data["bytes"]), hash(data["bytes"]))


def _profile(base: str, original: dict, target: str | None) -> dict | None:
    """Profile the original upload once per (file, target); errors are shown, not raised."""
    key = (_signature(original), target)
    if SS.get("lab_profile_key") != key:
        try:
            with st.spinner("Profiling the dataset in memory …"):
                SS["lab_profile"] = get_api(base).lab_profile(
                    original["bytes"], original["name"], target=target
                )
            SS["lab_profile_key"] = key
            SS.pop("lab_error", None)
        except ValueError as exc:
            SS["lab_error"] = f"The Dataset Lab could not read this file: {exc}"
            SS["lab_profile_key"] = key
            SS.pop("lab_profile", None)
        except requests.RequestException as exc:
            SS["lab_error"] = f"Profiling request failed: {exc}"
            SS.pop("lab_profile_key", None)
            SS.pop("lab_profile", None)
    if SS.get("lab_error"):
        st.error(SS["lab_error"])
        return None
    return SS.get("lab_profile")


def _actions(prof: dict) -> list[dict]:
    """Suggested fixes plus 'drop the leaky column' for each leakage finding."""
    actions = list(prof["suggested_actions"])
    seen = {a["id"] for a in actions}
    leakage = [] if SS.get("studio_target", "") is None else prof.get("leakage", [])
    for leak in leakage:
        act_id = f"drop_column:{leak['column']}"
        if act_id not in seen:
            actions.append({"id": act_id, "type": "drop_column", "column": leak["column"],
                            "reason": "leaks the target", "selected": True})  # fmt: skip
            seen.add(act_id)
    return actions


def _set_active(raw: bytes, name: str) -> None:
    SS["custom_csv_bytes"] = raw
    SS["custom_csv_name"] = name
    SS["custom_real_df"] = pd.read_csv(io.BytesIO(raw))
    for key in (
        "custom_synth_result",
        "gen_result",
        "gen_result_key",
        "gen_error",
        "cfg_lab_rows",
        "cmp_fidelity",
        "cmp_bundle",
        "cmp_error",
    ):
        SS.pop(key, None)


def _clean(base: str, original: dict, selected: list[dict], preview: bool) -> dict | None:
    try:
        with st.spinner("Applying fixes in memory …" if not preview else "Previewing fixes …"):
            return get_api(base).lab_clean(
                original["bytes"], selected, original["name"], preview=preview
            )
    except ValueError as exc:
        st.error(f"Cleaning rejected: {exc}")
    except requests.RequestException as exc:
        st.error(f"Cleaning request failed: {exc}")
    return None


def _fixes(base: str, original: dict, prof: dict) -> None:
    actions = _actions(prof)
    with st.container(key="card_lab_issues"):
        issues = prof["health"]["issues"]
        st.html(label("Issues & suggested fixes", f"{len(issues)} ISSUES · {len(actions)} FIXES"))
        left, right = st.columns([1.15, 1])
        left.html(lab_cards.issues_list(issues))
        selected = []
        with right:
            st.html(label("Tick the fixes to apply"))
            for i, act in enumerate(actions):
                if st.checkbox(lab_cards.action_label(act), value=act["selected"],
                               key=f"lab_fix_{i}_{act['id']}"):  # fmt: skip
                    selected.append(act)
        b1, b2, b3 = st.columns(3)
        preview = b1.button("Preview fixes", width="stretch", disabled=not selected)
        apply = b2.button("Apply fixes", type="primary", width="stretch", disabled=not selected)
        undo = b3.button("Undo", width="stretch", disabled="lab_applied" not in SS)

    if preview:
        result = _clean(base, original, selected, preview=True)
        if result:
            SS["lab_preview"] = result
            st.rerun()  # redraw the buttons with the new state
    if apply:
        result = _clean(base, original, selected, preview=False)
        if result:
            _set_active(result["csv_content"].encode(), f"cleaned_{original['name']}")
            SS["lab_applied"] = result
            SS["lab_preview"] = result
            st.rerun()  # enables Undo
    if undo:
        _set_active(original["bytes"], original["name"])
        SS.pop("lab_applied", None)
        SS.pop("lab_preview", None)
        st.rerun()


def _before_after() -> None:
    shown = SS.get("lab_preview")
    if not shown:
        return
    applied = "lab_applied" in SS
    hb, ha = shown["health_before"]["score"], shown["health_after"]["score"]
    badge = (
        '<span class="sg-badge pass">FIXES APPLIED</span>'
        if applied
        else '<span class="sg-badge info">PREVIEW · NOT APPLIED</span>'
    )
    st.html(
        f'<div class="sg-gate-banner">{badge}<div class="sg-chips">'
        f"<span><small>HEALTH</small>{hb:.1f} → {ha:.1f}</span>"
        f"<span><small>ROWS</small>{shown['rows_before']:,} → {shown['rows_after']:,}</span>"
        f"<span><small>COLUMNS</small>{shown['columns_before']} → {shown['columns_after']}</span>"
        f"<span><small>CHANGES</small>{len(shown['change_log'])}</span></div></div>"
    )
    with st.container(key="card_lab_preview"):
        st.html(label("Change log", "ROWS / CELLS AFFECTED") + lab_cards.change_log(
            shown["change_log"]))  # fmt: skip
        before, after = st.columns(2)
        with before:
            st.html(label("Before", "FIRST 10 ROWS"))
            st.dataframe(pd.DataFrame(shown["sample_before"]), width="stretch")
        with after:
            st.html(label("After", "FIRST 10 ROWS"))
            st.dataframe(pd.DataFrame(shown["sample_rows"]), width="stretch")


def _target(prof: dict, original_df: pd.DataFrame) -> None:
    """Target picker. SS['studio_target']: absent = use the suggestion, None = no target."""
    suggested = [t["column"] for t in prof["targets"]]
    others = [str(c) for c in original_df.columns if str(c) not in suggested]
    options = [NO_TARGET] + suggested + others
    explicit_none = "studio_target" in SS and SS["studio_target"] is None
    current = None if explicit_none else prof.get("target")
    index = options.index(current) if current in options else 0
    reasons = {t["column"]: ", ".join(t["reasons"]) for t in prof["targets"]}

    def fmt(opt: str) -> str:
        return f"{opt} · suggested ({reasons[opt]})" if opt in reasons else opt

    with st.container(key="card_lab_target"):
        choice = st.selectbox("Prediction target (for leakage, balance and TSTR)", options,
                              index=index, format_func=fmt)  # fmt: skip
        if current:
            body = lab_cards.target_warnings_card(
                current, prof.get("imbalance"), prof.get("leakage", [])
            )
        else:
            body = lab_cards.target_warnings_card(None, None, [])
        st.html(body)
    chosen = None if choice == NO_TARGET else choice
    if chosen != current:
        SS["studio_target"] = chosen
        st.rerun()


def render(base: str, caps: dict) -> None:
    """Step 2 body. Needs SS['studio_original'] = {'bytes', 'name', 'df'} from step 1."""
    original = SS.get("studio_original")
    if not original:
        st.html('<div class="sg-card empty">LOAD A DATASET IN STEP 1 FIRST</div>')
        return
    if not caps.get("lab"):
        st.html(
            '<div class="sg-note">This API has no Dataset Lab (<code>/lab/*</code>), so '
            "profiling and cleaning are skipped. Continue to step 3 to generate.</div>"
        )
        return
    prof = _profile(base, original, SS.get("studio_target"))
    if not prof:
        return
    applied = SS.get("lab_applied")
    c1, c2 = st.columns([1, 1.5])
    c1.html(lab_cards.health_card(prof["health"], applied["health_after"] if applied else None))
    c2.html(lab_cards.summary_card(prof["profile"]))
    _fixes(base, original, prof)
    _before_after()
    p1, p2 = st.columns(2)
    p1.html(lab_cards.pii_card(prof["pii"]))
    with p2:
        _target(prof, original["df"])
