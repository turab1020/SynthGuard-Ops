"""ui/components and ui/views: pure helpers always; chart and view modules when installed.

The UI image installs streamlit/altair (ui/requirements.txt); CI's light environment does not,
so those tests skip there and run wherever the UI dependencies are present.
"""

import base64
import importlib
import sys
from pathlib import Path

import pandas as pd
import pytest

UI = Path(__file__).resolve().parents[1] / "ui"
sys.path.insert(0, str(UI))

from components import html, lab_cards, theme  # noqa: E402
from components.sample_data import build_sample_dataset  # noqa: E402


def test_label_with_and_without_right_note():
    assert html.label("Input") == '<p class="sg-label"><span>Input</span></p>'
    out = html.label("Input", "14 FEATURES")
    assert '<span class="sg-label-right">14 FEATURES</span>' in out


def test_svg_img_embeds_the_svg_as_base64():
    out = html.svg_img(theme.LOGO, 26, "logo")
    data = out.split("base64,")[1].split('"')[0]
    assert base64.b64decode(data).decode() == theme.LOGO
    assert 'width="26"' in out and 'alt="logo"' in out


@pytest.mark.parametrize("fraction", [0.0, 0.5, 0.873, 1.0])
def test_ring_shows_the_percentage(fraction):
    out = html.ring(fraction)
    assert f"<b>{fraction * 100:.1f}</b>" in out
    assert out.startswith('<div class="sg-ring-box"')


@pytest.mark.parametrize(
    ("api", "ui_env", "expected"),
    [
        ("abcdef1234", "abcdef1999", "SYNCED (abcdef1)"),
        ("abcdef1234", "1234567aaa", "API abcdef1 / UI 1234567"),
        ("abcdef1234", "", "abcdef1"),
        (None, "", "LOCAL DEV"),
    ],
)
def test_commit_sync_status(monkeypatch, api, ui_env, expected):
    monkeypatch.delenv("GIT_COMMIT", raising=False)
    monkeypatch.setenv("RENDER_GIT_COMMIT", ui_env)
    assert html.commit_sync_status(api) == expected


def test_ring_caption_and_color_for_health():
    out = html.ring(0.526, caption="health score", color="#F29B91")
    assert "<b>52.6</b><small>health score</small>" in out
    data = base64.b64decode(out.split("base64,")[1].split('"')[0]).decode()
    assert 'stroke="#F29B91"' in data
    assert 'alt="confidence 50.0%"' in html.ring(0.5)  # default unchanged


def test_stepper_marks_done_active_open_and_locked():
    out = lab_cards.stepper(active=2, reached=3)
    assert out.count('class="sg-step done"') == 1
    assert out.count('class="sg-step active"') == 1
    assert out.count('class="sg-step open"') == 1
    assert out.count('class="sg-step "') == 2  # steps 4 and 5 are still locked
    for name in ("Upload", "Profile &amp; Clean", "Configure", "Generate &amp; Audit"):
        assert name in out


def test_health_card_before_after_and_colors():
    health = {
        "score": 52.6,
        "grade": "poor",
        "breakdown": {
            "identifiers": {"penalty": 15.0},
            "outliers": {"penalty": 11.1},
            "missing": {"penalty": 0},
        },
    }
    after = {"score": 88.4, "grade": "good", "breakdown": {"outliers": {"penalty": 11.6}}}
    first = lab_cards.health_card(health)
    assert "IDENTIFIERS" in first and "MISSING" not in first and ">poor<" in first
    both = lab_cards.health_card(health, after)
    assert "before 52.6" in both and "after 88.4" in both
    assert lab_cards.health_color(90) == theme.GREEN_ACCENT
    assert lab_cards.health_color(70) == lab_cards.AMBER
    assert lab_cards.health_color(10) == theme.RED_ACCENT


def test_lab_cards_escape_user_text():
    issues = [
        {"severity": "high", "column": "<b>x</b>", "message": "m<script>", "suggested_fix": None}
    ]
    out = lab_cards.issues_list(issues)
    assert "<script>" not in out and "&lt;b&gt;x&lt;/b&gt;" in out
    pii = [
        {
            "column": "<i>e</i>",
            "kind": "email",
            "confidence": 1.0,
            "matching_rows": 3,
            "recommendation": "drop",
        }
    ]
    assert "&lt;i&gt;" in lab_cards.pii_card(pii) and "never the values" in lab_cards.pii_card(pii)
    assert "No personal data" in lab_cards.pii_card([])
    leak = [{"column": "c", "metric": "roc_auc", "score": 0.99, "message": "m"}]
    imb = {"applicable": True, "minority_share": 0.1, "minority_label": "Yes", "imbalanced": True}
    warn = lab_cards.target_warnings_card("t", imb, leak)
    assert "LEAK" in warn and "10.0%" in warn and "below 20%" in warn
    assert "No leakage" in lab_cards.target_warnings_card(None, None, [])


def test_action_labels_and_change_log():
    acts = [
        {"type": "drop_column", "column": "id", "reason": "identifier column"},
        {"type": "drop_duplicates", "column": None, "reason": "3 duplicate rows"},
        {"type": "impute", "column": "age", "strategy": "median", "reason": "5 missing"},
        {"type": "clip_outliers", "column": "v", "reason": "2 outliers"},
        {"type": "standardize_categories", "column": "city", "reason": "spellings"},
    ]
    labels = [lab_cards.action_label(a) for a in acts]
    assert labels[0] == "Drop column · id — identifier column"
    assert labels[1] == "Drop duplicate rows — 3 duplicate rows"
    assert "Fill missing (median) · age" in labels[2]
    log = [{"type": "drop_duplicates", "column": None, "message": "Removed 3 duplicate rows."}]
    assert "all rows" in lab_cards.change_log(log) and "No changes" in lab_cards.change_log([])


def test_privacy_gate_limits_prefers_the_api_and_falls_back():
    assert theme.privacy_gate_limits({}) == {"max_mia_auc": 0.60, "max_exact_match_rate": 0.01}
    caps = {"privacy_gate": {"max_mia_auc": 0.6}}
    assert theme.privacy_gate_limits(caps) == {"max_mia_auc": 0.6, "max_exact_match_rate": 0.01}


def test_fallback_caps_match_the_service_limits():
    from synthguard.serving import custom_synth as cs

    assert theme.FALLBACK_CAPS["min_rows"] == cs.MIN_ROWS
    assert theme.FALLBACK_CAPS["max_rows"] == cs.MAX_ROWS
    assert theme.FALLBACK_CAPS["max_columns"] == cs.MAX_COLS
    assert theme.FALLBACK_PRIVACY_GATE == {
        "max_mia_auc": cs.QUICK_GATE_MAX_MIA_AUC,
        "max_exact_match_rate": cs.QUICK_GATE_MAX_EXACT_MATCH,
    }
    assert set(theme.ENGINE_LABELS) == set(cs.SYNTH_ENGINES)


def test_sample_dataset_is_deterministic_and_mixed():
    a, b = build_sample_dataset(), build_sample_dataset()
    pd.testing.assert_frame_equal(a, b)
    assert a.shape == (180, 9)
    assert set(a["churned"]) <= {"Yes", "No"}
    assert a.select_dtypes("number").shape[1] == 5


def test_charts_build_valid_specs():
    pytest.importorskip("altair")
    from components import charts

    shap = pd.DataFrame(
        {
            "feature": ["age = 40", "all other features"],
            "contribution": [0.4, -0.2],
            "direction": ["towards >50K", "towards <=50K"],
        }
    )
    real = build_sample_dataset()
    curve = [
        {"epsilon": e, "overall_fidelity_score": 0.8, "tstr_utility": 0.7, "mia_auc": 0.52}
        for e in (1.0, 3.0, 10.0)
    ]
    timeline = [{"ts": "2026-12-01T00:00", "drift_share": 0.3, "alert_triggered": True}]
    specs = [
        charts.shap_chart(shap),
        charts.distribution_chart(real, real, "customer_age"),
        charts.distribution_chart(real, real, "region"),
        charts.dp_tradeoff_chart(curve),
        charts.drift_timeline_chart(timeline),
    ]
    for chart in specs:
        assert chart.to_dict()["config"]["font"] == "JetBrains Mono"


def test_public_url_for_links(monkeypatch):
    pytest.importorskip("streamlit")
    from components import layout

    monkeypatch.delenv("SYNTHGUARD_PUBLIC_API_URL", raising=False)
    assert layout.public_url("http://lab-api:8000/") == "http://lab-api:8000"
    monkeypatch.setenv("SYNTHGUARD_PUBLIC_API_URL", "http://localhost:8000/")
    assert layout.public_url("http://lab-api:8000") == "http://localhost:8000"


@pytest.mark.parametrize(
    "module",
    ["predictor", "csv_studio", "dataset_lab", "monitor", "generator", "compare", "ml_studio"],
)
def test_views_expose_render(module):
    pytest.importorskip("streamlit")
    pytest.importorskip("requests")
    view = importlib.import_module(f"views.{module}")
    assert callable(view.render)


def test_hero_lists_ml_studio_only_when_enabled(monkeypatch):
    pytest.importorskip("streamlit")
    from components import layout

    seen: list[str] = []
    monkeypatch.setattr(layout.st, "html", seen.append)
    layout.hero()
    assert "3-TAB" in seen[0].upper() and "ML Studio" not in seen[1]
    seen.clear()
    layout.hero(studio=True)
    assert "4-TAB" in seen[0].upper() and "<b>04</b>ML Studio" in seen[1]


def test_ml_studio_ignores_a_stale_synthetic_table(monkeypatch):
    pytest.importorskip("streamlit")
    pytest.importorskip("requests")
    from views import generation, ml_studio

    state = {"gen_result": {"csv_content": "a\n1\n"}}
    monkeypatch.setattr(ml_studio, "SS", state)
    monkeypatch.setattr(generation, "current_result", lambda: None)  # made from another table
    assert ml_studio._synthetic_csv() is None
    monkeypatch.setattr(generation, "current_result", lambda: state["gen_result"])
    assert ml_studio._synthetic_csv() == "a\n1\n"
    state["studio_uploaded_synth_csv"] = "b\n2\n"  # an explicit upload wins
    assert ml_studio._synthetic_csv() == "b\n2\n"
    assert ml_studio.available({"studio": True}) and not ml_studio.available({})


# ------------------------------------------------------------------ M2 generation cards
def _lab_result(with_id: bool) -> dict:
    """A real /lab/generate body (same function the route calls) for a small table."""
    import numpy as np

    from synthguard.lab.generate import run_generation

    rng = np.random.default_rng(0)
    n = 300
    tenure = rng.integers(1, 60, n)
    df = pd.DataFrame(
        {
            "tenure": tenure,
            "plan": rng.choice(["A", "B"], n),
            "spend": np.round(rng.normal(50, 12, n), 2),
            "churn": np.where(rng.random(n) < 1 / (1 + np.exp(0.08 * tenure - 2)), "Y", "N"),
        }
    )
    if with_id:
        df.insert(0, "user_ref", [f"<b>U{i}</b>" for i in range(n)])
    return run_generation(df, "churn", {"engines": ["copula", "dp_copula"]}, "balanced")


def test_preset_mapping_table_shows_every_threshold_and_highlights_active():
    from components import gen_cards

    from synthguard.lab.presets import preset_table

    out = gen_cards.preset_mapping_table(preset_table(), "safer")
    for text in (
        "Safer",
        "Balanced",
        "More accurate",
        "dp_copula ε=0.5",
        "copula",
        "0.550",
        "0.600",
        "0.5%",
        "1.0%",
        "85.0%",
        "90.0%",
        "75.0%",
    ):
        assert text in out
    assert out.count("sg-col-active") == 8  # header + 7 rows, one column


def test_fmt_value_units():
    from components import gen_cards

    assert gen_cards.fmt_value("max_exact_match_rate", 0.01) == "1.0%"
    assert gen_cards.fmt_value("epsilon_range", [0.1, 10.0]) == "0.1–10"
    assert gen_cards.fmt_value("epsilon_range", 3.0) == "3"
    assert gen_cards.fmt_value("max_mia_auc", 0.6) == "0.600"
    assert gen_cards.fmt_value("max_identifier_columns", 1) == "1"
    assert gen_cards.fmt_value("min_dcr_ratio", None) == "—"


def test_rejected_result_renders_fail_banner_and_escapes_names():
    from components import gen_cards

    result = _lab_result(with_id=True)
    banner = gen_cards.verdict_banner(result["verdict"], "Balanced")
    assert 'class="sg-verdict fail"' in banner and "REJECTED" in banner
    assert "How to fix" in banner and "&lt;b&gt;" not in banner  # values never in fixes
    assert "user_ref" in banner
    cards = [gen_cards.candidate_card(c, result["chosen"]) for c in result["candidates"]]
    assert all("NOT RANKED" in c for c in cards)
    table = gen_cards.gates_table(result["candidates"])
    assert "✗" in table and "Direct identifiers" in table and "FAIL" in table


def test_approved_result_renders_chosen_candidate_and_gates():
    from components import gen_cards

    result = _lab_result(with_id=False)
    assert result["verdict"]["status"] in {"APPROVED", "APPROVED_WITH_WARNINGS"}
    cards = [gen_cards.candidate_card(c, result["chosen"]) for c in result["candidates"]]
    assert sum("CHOSEN" in c for c in cards) == 1
    table = gen_cards.gates_table(result["candidates"])
    assert table.count("<th>") >= 4 and "n/a" in table  # epsilon n/a for the plain copula
    assert "TSTR / TRTR" in table and "≤ 0.600" in table
    rec = gen_cards.recommendation_card(result["recommendation"], "Balanced")
    assert "dp_copula" in rec and "ε = 3" in rec
    assert "<li>" in gen_cards.notes_card(result["notes"])


def test_candidate_card_for_skipped_and_gates_table_without_runs():
    from components import gen_cards

    skipped = {"id": "c3", "label": "copula", "status": "skipped", "message": "Skipped: <x>"}
    assert "Skipped: &lt;x&gt;" in gen_cards.candidate_card(skipped, None)
    assert "nothing to gate" in gen_cards.gates_table([skipped])


def test_generation_view_imports():
    pytest.importorskip("streamlit")
    pytest.importorskip("requests")
    view = importlib.import_module("views.generation")
    assert callable(view.configure) and callable(view.generate)
    assert view.available({"lab": {"generate": True}}) and not view.available({})


def test_distribution_chart_bins_dates_as_dates():
    pytest.importorskip("altair")
    from components import charts

    days = pd.date_range("2022-01-01", periods=400, freq="D").strftime("%Y-%m-%d")
    real = pd.DataFrame({"d": days, "c": ["x"] * 400})
    spec = charts.distribution_chart(real, real.iloc[::2], "d").to_dict()
    rows = next(iter(spec["datasets"].values()))
    assert len({r["bucket"] for r in rows}) == 12
    assert rows[0]["bucket"] == "2022-01-01"
    assert charts._as_dates(real["c"]) is None and charts._as_dates(pd.Series([1, 2])) is None


# ------------------------------------------------------------------ M3 compare & report
def _reported(with_id: bool) -> dict:
    from synthguard.lab.report import attach_outputs

    result = _lab_result(with_id)
    # the same table _lab_result generated from, rebuilt for the comparison
    import numpy as np

    rng = np.random.default_rng(0)
    n = 300
    tenure = rng.integers(1, 60, n)
    df = pd.DataFrame(
        {
            "tenure": tenure,
            "plan": rng.choice(["A", "B"], n),
            "spend": np.round(rng.normal(50, 12, n), 2),
            "churn": np.where(rng.random(n) < 1 / (1 + np.exp(0.08 * tenure - 2)), "Y", "N"),
        }
    )
    return attach_outputs(result, df, df.to_csv(index=False).encode())


def test_stepper_has_compare_and_report_step():
    assert lab_cards.STEPS[-1] == "Compare & Report" and len(lab_cards.STEPS) == 5
    out = lab_cards.stepper(5, 5)
    assert out.count('class="sg-step done"') == 4 and out.count('class="sg-step active"') == 1
    assert "Compare &amp; Report" in out


def test_compare_cards_render_fidelity_and_explained_verdict():
    from components import compare_cards

    out = _reported(with_id=False)
    fid = out["fidelity"]
    summary = compare_cards.fidelity_summary(fid)
    assert "OVERALL" in summary and "columns compared" in summary
    worst = compare_cards.worst_columns(fid)
    assert worst.count("<tr>") == len(fid["worst_columns"]) + 1 and "sg-simbar" in worst
    stats = compare_cards.column_stats(fid["columns"][0])
    assert "MISSING REAL" in stats and "1 − " in stats
    banner = compare_cards.explained_verdict(out["verdict"], out["explanation"], "Balanced")
    assert "What this means" in banner and "Utility gate passed" in banner
    assert "Mean absolute difference" in compare_cards.correlation_note(fid["correlation"])
    assert "no correlations" in compare_cards.correlation_note(None)


def test_compare_cards_tiers_escape_and_empty_cases():
    from components import compare_cards

    assert [compare_cards.tier(x) for x in (0.95, 0.85, 0.5, None)] == [
        "pass", "warn", "fail", "info"]  # fmt: skip
    fid = {"worst_columns": [{"column": "<b>x</b>", "metric": "tvd", "similarity": 0.4}]}
    assert "&lt;b&gt;" in compare_cards.worst_columns(fid)
    assert "No columns" in compare_cards.worst_columns({"worst_columns": []})
    out = _reported(with_id=True)
    assert out["fidelity"] is None
    banner = compare_cards.explained_verdict(out["verdict"], out["explanation"], "Balanced")
    assert "REJECTED" in banner and "Because privacy failed" in banner
    assert "&lt;b&gt;U1" not in banner and "<b>U1" not in banner


def test_fidelity_charts_build_from_json_only():
    pytest.importorskip("altair")
    from components import charts

    fid = _reported(with_id=False)["fidelity"]
    col = fid["columns"][0]
    spec = charts.histogram_chart(col["histogram"], col["column"]).to_dict()
    rows = next(iter(spec["datasets"].values()))
    assert len(rows) == 2 * len(col["histogram"]["labels"])
    assert {r["source"] for r in rows} == {"Real", "Synthetic"}
    heat = charts.correlation_heatmap(fid["correlation"]).to_dict()
    cells = next(iter(heat["datasets"].values()))
    assert len(cells) == len(fid["correlation"]["columns"]) ** 2
    assert heat["config"]["font"] == "JetBrains Mono"
    cls = charts.histogram_chart(fid["class_distribution"], "churn", height=220).to_dict()
    assert cls["height"] == 220


def test_compare_view_needs_a_current_result():
    pytest.importorskip("streamlit")
    pytest.importorskip("requests")
    view = importlib.import_module("views.compare")
    gen = importlib.import_module("views.generation")
    assert set(view.KEYS) == {"cmp_fidelity", "cmp_bundle", "cmp_error"}
    assert callable(gen.current_result)
    key = view._run_key({"provenance": {"output": {"sha256": "ab"}, "created_utc": "t"}})
    assert key == "ab:t"
