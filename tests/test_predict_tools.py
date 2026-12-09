"""M5: /predict/batch, /predict/what-if, /predict/counterfactual and /model/freshness."""

import builtins
import io
import json
import logging
import sys
import tempfile
from datetime import UTC, datetime

import joblib
import numpy as np
import pandas as pd
import pytest
from conftest import make_raw
from fastapi.testclient import TestClient

from synthguard.data.prepare import clean
from synthguard.data.schema import CATEGORIES, RANGES
from synthguard.serving import app as service
from synthguard.serving import predict_tools as tools
from synthguard.serving.classifier import train
from synthguard.serving.explain import FEATURES

# A toy model where income depends only on education_num >= 12, so the answers are known.
MODEL_DATE = "2026-11-28T09:40:27Z"


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("model")
    df = clean(make_raw(n=800, seed=4)).drop_duplicates().reset_index(drop=True)
    df["income"] = np.where(df["education_num"] >= 12, ">50K", "<=50K")
    pipe = train(df, {"n_estimators": 40, "max_depth": 3, "learning_rate": 0.3}, seed=0)
    joblib.dump(pipe, d / "classifier.joblib")
    meta = {"classifier": {"name": "synthguard-classifier", "version": "7",
                           "trained_on": "synthetic:tvae"}, "git_commit": "abc1234def"}  # fmt: skip
    (d / "meta.json").write_text(json.dumps(meta))
    return d, pipe, df


@pytest.fixture
def client(model_dir, monkeypatch, tmp_path):
    d, _, _ = model_dir
    monkeypatch.setattr(service, "MODEL_DIR", d)
    monkeypatch.setenv("SYNTHGUARD_REQUEST_LOG", str(tmp_path / "requests.jsonl"))
    monkeypatch.delenv("DATABASE_URL", raising=False)
    service.load_model.cache_clear()
    service.RECENT.clear()
    yield TestClient(service.app)
    service.load_model.cache_clear()


def person(**over) -> dict:
    return {**service.EXAMPLE, **over}


def batch_frame(model_dir, n: int = 50) -> pd.DataFrame:
    _, _, df = model_dir
    return df.head(n).copy()


def upload(df: pd.DataFrame) -> dict:
    return {"file": ("batch.csv", df.to_csv(index=False).encode(), "text/csv")}


# ------------------------------------------------------------------ batch
def test_batch_scores_every_row_with_three_reasons(client, model_dir):
    df = batch_frame(model_dir)
    body = client.post("/predict/batch", files=upload(df)).json()
    assert body["rows"] == body["predicted"] == 50 and body["invalid_rows"] == 0
    assert body["model_version"] == "7"
    first = body["predictions"][0]
    assert first["row"] == 1 and len(first["reasons"]) == 3
    single = client.post("/predict", json=df[FEATURES].iloc[0].to_dict()).json()
    assert abs(single["probability_gt_50k"] - first["probability_gt_50k"]) < 1e-6
    assert first["label"] == single["label"]


def test_batch_reports_bad_rows_by_column_without_values(client, model_dir):
    df = batch_frame(model_dir, 10)
    df["age"] = df["age"].astype(object)
    df.loc[1, "age"] = 412
    df.loc[3, "occupation"] = "Secret-Agent-007"
    df.loc[5, "hours_per_week"] = None
    df.loc[6, "workclass"] = " ?"  # "?" is Adult's missing marker -> "Unknown"
    body = client.post("/predict/batch", files=upload(df)).json()
    assert body["predicted"] == 7 and body["invalid_rows"] == 3
    got = {(e["row"], e["column"]) for e in body["errors"]}
    assert got == {(2, "age"), (4, "occupation"), (6, "hours_per_week")}
    text = json.dumps(body["errors"])
    assert "412" not in text and "Secret-Agent" not in text
    assert [p["row"] for p in body["predictions"]] == [1, 3, 5, 7, 8, 9, 10]


def test_batch_csv_output_has_one_line_per_input_row(client, model_dir):
    df = batch_frame(model_dir, 5)
    df.loc[2, "age"] = 5
    r = client.post("/predict/batch", files=upload(df), data={"output": "csv"})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/csv")
    out = pd.read_csv(io.StringIO(r.text))
    assert list(out.columns) == ["row", "label", "probability_gt_50k", "reason_1", "reason_2",
                                 "reason_3", "error"]  # fmt: skip
    assert len(out) == 5 and out.loc[2, "error"].startswith("age:")
    assert out["label"].notna().sum() == 4


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda df: df.drop(columns=["age", "sex"]), "missing required columns: age, sex"),
        (lambda df: pd.concat([df] * 21), "at most 1000"),
        (lambda df: df.head(0), "no rows"),
    ],
)
def test_batch_limits(client, model_dir, mutate, message):
    r = client.post("/predict/batch", files=upload(mutate(batch_frame(model_dir))))
    assert r.status_code == 422 and message in r.json()["detail"]


def test_batch_rejects_empty_and_unparseable_files_and_bad_output(client, model_dir):
    r = client.post("/predict/batch", files={"file": ("b.csv", b"  ", "text/csv")})
    assert r.status_code == 422 and "empty" in r.json()["detail"]
    r = client.post("/predict/batch", files={"file": ("b.csv", b'"a,b\n"x', "text/csv")})
    assert r.status_code == 422
    r = client.post("/predict/batch", files=upload(batch_frame(model_dir)), data={"output": "xml"})
    assert r.status_code == 422


def test_batch_keeps_rows_out_of_logs_drift_log_metrics_and_disk(client, model_dir, monkeypatch,
                                                                 caplog):  # fmt: skip
    caplog.set_level(logging.DEBUG)
    df = batch_frame(model_dir, 20)
    client.post("/predict/batch", files=upload(df))  # warm up lazy imports
    before = len(service.RECENT)
    real_open, writes = builtins.open, []

    def guarded_open(file, mode="r", *args, **kwargs):
        if any(ch in mode for ch in "wax+"):
            writes.append(str(file))
        return real_open(file, mode, *args, **kwargs)

    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    monkeypatch.setattr(builtins, "open", guarded_open)
    monkeypatch.setattr(io, "open", guarded_open)
    monkeypatch.setattr(tempfile, "mkstemp", lambda *a, **k: writes.append("mkstemp"))
    assert client.post("/predict/batch", files=upload(df)).status_code == 200
    assert client.post("/predict/what-if", json={"person": person(), "changes": {}}).status_code
    assert writes == []
    assert len(service.RECENT) == before  # simulations and batches are not drift traffic
    metrics = client.get("/metrics").text
    assert 'synthguard_predict_tools_requests_total{endpoint="batch",outcome="ok"}' in metrics
    for value in df["occupation"].unique():
        assert value not in caplog.text and f'"{value}"' not in metrics


# ------------------------------------------------------------------ what-if
def test_what_if_is_deterministic_and_reports_delta(client):
    req = {"person": person(education="HS-grad", education_num=9),
           "changes": {"education": "Masters", "education_num": 14}}  # fmt: skip
    a = client.post("/predict/what-if", json=req).json()
    b = client.post("/predict/what-if", json=req).json()
    assert a == b
    assert a["base"]["label"] == "<=50K" and a["scenario"]["label"] == ">50K"
    assert a["flipped"] is True
    assert a["delta_probability"] == pytest.approx(
        a["scenario"]["probability_gt_50k"] - a["base"]["probability_gt_50k"]
    )
    assert {c["feature"] for c in a["changed"]} == {"education", "education_num"}
    assert a["contribution_moves"][0]["feature"] in {"education", "education_num"}


def test_what_if_matches_predict_for_the_scenario(client):
    changes = {"hours_per_week": 20, "occupation": "Sales"}
    res = client.post("/predict/what-if", json={"person": person(), "changes": changes}).json()
    direct = client.post("/predict", json=person(**changes)).json()
    assert res["scenario"]["probability_gt_50k"] == pytest.approx(direct["probability_gt_50k"])


def test_what_if_rejects_unknown_and_out_of_range_changes(client):
    r = client.post("/predict/what-if",
                    json={"person": person(), "changes": {"salary": 1, "age": 300}})  # fmt: skip
    assert r.status_code == 422
    assert r.json()["detail"] == (
        "Cannot apply the changes: unknown input(s): salary; value not allowed for: age."
    )
    r = client.post("/predict/what-if", json={"person": person(age=5), "changes": {}})
    assert r.status_code == 422


# ------------------------------------------------------------------ counterfactual
def _valid(feature: str, value) -> bool:
    if feature in CATEGORIES:
        return value in CATEGORIES[feature]
    if feature in RANGES:
        lo, hi = RANGES[feature]
        return lo <= value <= hi
    return value >= 0


def test_counterfactual_flips_with_education_and_stays_in_valid_ranges(client):
    body = client.post("/predict/counterfactual",
                       json=person(education="HS-grad", education_num=9)).json()  # fmt: skip
    assert body["current_label"] == "<=50K" and body["target_label"] == ">50K"
    assert body["suggestions"] and body["seconds"] < tools.COUNTERFACTUAL_BUDGET_S
    for s in body["suggestions"]:
        assert s["label"] == ">50K" and 1 <= s["n_features"] <= 2
        for c in s["changes"]:
            assert c["feature"] not in tools.NEVER_CHANGED
            assert _valid(c["feature"], c["to"]), c
    first = {c["feature"]: c["to"] for c in body["suggestions"][0]["changes"]}
    assert first["education_num"] == tools.EDUCATION_NUM[first["education"]] >= 12
    assert "not advice" in body["note"]


def test_counterfactual_candidates_never_touch_protected_features():
    p = person()
    for change in tools.candidate_changes(p):
        assert not set(change) & set(tools.NEVER_CHANGED)
        for f, v in change.items():
            assert _valid(f, v) and v != p[f] or f == "education_num"


def test_counterfactual_reports_when_nothing_flips():
    class Stuck:  # a model that always says <=50K
        def predict_proba(self, x):
            return np.tile([0.99, 0.01], (len(x), 1))

    body = tools.counterfactual(Stuck(), person())
    assert body["suggestions"] == [] and "No change" in body["message"]
    assert body["searched"] > len(tools.candidate_changes(person()))


def test_counterfactual_respects_the_time_budget(model_dir):
    _, pipe, _ = model_dir
    p = person(education="Masters", education_num=14, occupation="Sales")
    ticks = iter([0.0, 100.0, 100.0, 100.0])
    body = tools.counterfactual(pipe, p, budget_s=1.0, clock=lambda: next(ticks))
    assert body["complete"] is False  # the pair search was skipped, not run late
    assert body["searched"] == len(tools.candidate_changes(p))


# ------------------------------------------------------------------ freshness
def test_freshness_endpoint_and_age(client, monkeypatch):
    monkeypatch.setenv("SYNTHGUARD_MODEL_DATE", MODEL_DATE)
    monkeypatch.setenv("GIT_COMMIT", "feedbeef")
    monkeypatch.delenv("RENDER_GIT_COMMIT", raising=False)
    body = client.get("/model/freshness").json()
    assert body["model_version"] == "7" and body["trained_on"] == "synthetic:tvae"
    assert body["model_commit"] == "abc1234def" and body["deployed_commit"] == "feedbeef"
    assert body["age_source"] == "git" and body["age_days"] >= 0
    caps = client.get("/capabilities").json()["predict_tools"]
    assert caps["max_batch_rows"] == 1000 and caps["education_num"]["Masters"] == 14


def test_freshness_sources_and_unknown_age():
    now = datetime(2026, 12, 9, tzinfo=UTC)
    meta = {"classifier": {"version": "3"}, "exported_at": "2026-12-01T00:00:00Z"}
    out = tools.freshness(meta, None, MODEL_DATE, now)
    assert out["age_source"] == "meta.json" and out["age_days"] == 8.0
    out = tools.freshness({"classifier": {}}, None, MODEL_DATE, now)
    assert out["age_source"] == "git" and out["age_days"] == pytest.approx(10.6, abs=0.1)
    out = tools.freshness({}, None, None, now)
    assert out["age_days"] is None and out["age_source"] is None
    assert tools.freshness({}, None, "not a date", now)["age_days"] is None


def test_new_routes_are_in_the_latency_route_set():
    for path in ("/predict/batch", "/predict/what-if", "/predict/counterfactual",
                 "/model/freshness"):  # fmt: skip
        assert path in service._ROUTES
