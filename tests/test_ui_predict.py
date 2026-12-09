"""M5 UI pieces: predict cards, the sample batch, the client methods and the extras view."""

import importlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from conftest import make_raw
from fastapi.testclient import TestClient

from synthguard.data.prepare import clean
from synthguard.serving import app as service
from synthguard.serving.classifier import train

UI = Path(__file__).resolve().parents[1] / "ui"
sys.path.insert(0, str(UI))
import client as ui  # noqa: E402
from components import predict_cards  # noqa: E402
from components.sample_data import build_batch_sample  # noqa: E402


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("model")
    df = clean(make_raw(n=600, seed=4)).drop_duplicates().reset_index(drop=True)
    df["income"] = np.where(df["education_num"] >= 12, ">50K", "<=50K")
    pipe = train(df, {"n_estimators": 30, "max_depth": 3, "learning_rate": 0.2}, seed=0)
    joblib.dump(pipe, d / "classifier.joblib")
    (d / "meta.json").write_text(json.dumps({"classifier": {"version": "7"}}))
    return d


@pytest.fixture
def api(model_dir, monkeypatch, tmp_path):
    monkeypatch.setattr(service, "MODEL_DIR", model_dir)
    monkeypatch.setenv("SYNTHGUARD_REQUEST_LOG", str(tmp_path / "requests.jsonl"))
    service.load_model.cache_clear()
    yield ui.Api("http://testserver", session=TestClient(service.app))
    service.load_model.cache_clear()


def test_sample_batch_always_validates(api):
    specs = ui.field_specs(api.openapi())
    sample = build_batch_sample(specs)
    pd.testing.assert_frame_equal(sample, build_batch_sample(specs))  # seeded
    res = api.predict_batch(sample.to_csv(index=False).encode())
    assert res["rows"] == res["predicted"] == 25 and res["errors"] == []
    csv_text = api.predict_batch(sample.to_csv(index=False).encode(), "csv")
    assert csv_text.startswith("row,label,probability_gt_50k")


def test_client_what_if_counterfactual_freshness_and_errors(api):
    person = {**service.EXAMPLE, "education": "HS-grad", "education_num": 9}
    res = api.what_if(person, {"education": "Masters", "education_num": 14})
    assert res["flipped"] and res["scenario"]["label"] == ">50K"
    cf = api.counterfactual(person)
    assert cf["target_label"] == ">50K" and cf["suggestions"]
    assert api.freshness()["model_version"] == "7"
    with pytest.raises(ValueError, match="unknown input"):
        api.what_if(person, {"salary": 3})
    with pytest.raises(ValueError, match="missing required columns"):
        api.predict_batch(b"age,sex\n30,Male\n")


def test_freshness_chip_text():
    assert [predict_cards.fmt_age(x) for x in (None, 0.2, 12, 150, 900)] == [
        "unknown", "today", "12 d", "5 mo", "2.5 y"]  # fmt: skip
    fresh = {"model_version": "7", "age_days": 11.4, "model_name": "clf", "trained_on": "x",
             "model_commit": "abcdef123", "deployed_commit": None,
             "model_date": "2026-11-28", "age_source": "git"}  # fmt: skip
    assert predict_cards.freshness_value(fresh) == "v7 · 11 d"
    title = predict_cards.freshness_title(fresh)
    assert "model commit abcdef1" in title and "(git)" in title
    assert predict_cards.freshness_value(None) == "—"
    assert "unavailable" in predict_cards.freshness_title(None)


def test_what_if_and_counterfactual_cards(api):
    person = {**service.EXAMPLE, "education": "HS-grad", "education_num": 9}
    res = api.what_if(person, {"education": "Masters", "education_num": 14})
    out = predict_cards.what_if_summary(res)
    assert "CLASS FLIPPED" in out and "pts" in out and "EDUCATION" in out
    assert "<td" in predict_cards.moves_table(res["contribution_moves"])
    card = predict_cards.counterfactual_card(api.counterfactual(person))
    assert "not advice" in card and "education_num" not in card
    empty = {"target_label": ">50K", "searched": 9, "seconds": 0.01, "suggestions": [],
             "message": "No change <b>"}  # fmt: skip
    assert "No change &lt;b&gt;" in predict_cards.counterfactual_card(empty)


def test_batch_cards(api):
    specs = ui.field_specs(api.openapi())
    df = build_batch_sample(specs, n=6)
    df.loc[0, "age"] = 400
    res = api.predict_batch(df.to_csv(index=False).encode())
    out = predict_cards.batch_summary(res)
    assert "INVALID ROWS" in out and "sg-flag fail" in out and "MODEL v7" in out
    rows = predict_cards.batch_rows(res)
    assert len(rows) == 5 and rows[0]["row"] == 2 and "reason 3" in rows[0]


def test_predict_extras_view_imports():
    pytest.importorskip("streamlit")
    view = importlib.import_module("views.predict_extras")
    assert callable(view.what_if_panel) and callable(view.batch_panel)
    assert view.available({}) == {} and view.available({"predict_tools": {"batch": True}})
    assert view._key({"a": 1}, {}) == view._key({"a": 1}, {})
