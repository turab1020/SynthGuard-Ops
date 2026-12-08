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

from components import html, theme  # noqa: E402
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


def test_privacy_gate_limits_prefers_the_api_and_falls_back():
    assert theme.privacy_gate_limits({}) == {"max_mia_auc": 0.65, "max_exact_match_rate": 0.01}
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


@pytest.mark.parametrize("module", ["predictor", "csv_studio", "monitor", "generator"])
def test_views_expose_render(module):
    pytest.importorskip("streamlit")
    pytest.importorskip("requests")
    view = importlib.import_module(f"views.{module}")
    assert callable(view.render)
