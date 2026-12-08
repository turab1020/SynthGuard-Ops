"""Unit and FastAPI integration tests for arbitrary CSV synthesis (/capabilities & /synthesize)."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import requests
from conftest import make_raw
from fastapi.testclient import TestClient

from synthguard.data.prepare import clean
from synthguard.serving import app as service
from synthguard.serving import custom_synth
from synthguard.serving.classifier import train

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ui"))
import client as ui  # noqa: E402


def make_mixed_df(n: int = 80, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    age = rng.integers(20, 70, size=n)
    spend = np.round(age * 3.2 + rng.normal(0, 10, size=n), 2)
    tier = rng.choice(["Basic", "Pro", "Enterprise"], size=n, p=[0.5, 0.3, 0.2])
    df = pd.DataFrame(
        {
            "age": age,
            "monthly_spend": spend,
            "plan_tier": tier,
            "active": rng.choice(["yes", "no"], size=n),
        }
    )
    # Sprinkle a few missing values to verify clean imputation
    df.loc[0, "monthly_spend"] = np.nan
    df.loc[1, "plan_tier"] = None
    return df


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("model_custom")
    df = clean(make_raw(n=600, seed=4)).drop_duplicates().reset_index(drop=True)
    df["income"] = np.where(df["education_num"] >= 12, ">50K", "<=50K")
    pipe = train(df, {"n_estimators": 20, "max_depth": 3, "learning_rate": 0.2}, seed=0)
    joblib.dump(pipe, d / "classifier.joblib")
    (d / "meta.json").write_text(json.dumps({"classifier": {"version": "1"}}))
    return d


@pytest.fixture
def client(model_dir, monkeypatch):
    monkeypatch.setattr(service, "MODEL_DIR", model_dir)
    monkeypatch.delenv("SYNTHGUARD_REQUEST_LOG", raising=False)
    service.load_model.cache_clear()
    return TestClient(service.app)


def test_capabilities_always_includes_copula(client, monkeypatch):
    r = client.get("/capabilities")
    assert r.status_code == 200
    body = r.json()
    assert "copula" in body["engines"]
    assert body["min_rows"] == 20 and body["max_rows"] == 5000 and body["max_columns"] == 100
    assert body["max_upload_mb"] == 10
    assert body["privacy_gate"] == {"max_mia_auc": 0.65, "max_exact_match_rate": 0.01}

    monkeypatch.setattr(service, "sdv_available", lambda: False)
    monkeypatch.setattr(service, "snsynth_available", lambda: False)
    cloud_body = client.get("/capabilities").json()
    assert cloud_body["engines"] == ["copula", "dp_copula"]
    assert cloud_body["tvae_available"] is False


def test_synthesize_copula_returns_audit_preview_and_csv(client):
    df = make_mixed_df(n=90)
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    r = client.post(
        "/synthesize",
        files={"file": ("customers.csv", csv_bytes, "text/csv")},
        data={"n_rows": "120", "engine": "copula"},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["engine_used"] == "copula"
    assert body["rows_generated"] == 120
    assert len(body["preview"]) == 10
    assert body["schema_summary"]["rows"] == 90
    assert set(body["schema_summary"]["numeric_columns"]) == {"age", "monthly_spend"}
    assert set(body["schema_summary"]["categorical_columns"]) == {"plan_tier", "active"}

    audit = body["audit"]
    expected_keys = {
        "exact_match_rate",
        "privacy_gate",
        "numeric_ks_similarity",
        "categorical_tvd_similarity",
        "correlation_similarity",
        "overall_fidelity_score",
    }
    assert expected_keys <= set(audit)
    assert isinstance(audit["exact_match_rate"], float)
    assert 0.0 <= audit["exact_match_rate"] <= 1.0
    assert audit["privacy_gate"] in {"passed", "failed"}
    assert 0.5 <= audit["overall_fidelity_score"] <= 1.0

    parsed = pd.read_csv(io.StringIO(body["csv_content"]))
    assert len(parsed) == 120
    assert list(parsed.columns) == list(df.columns)

    metrics_text = client.get("/metrics").text
    assert 'synthguard_custom_synth_requests_total{engine="copula",status="ok"}' in metrics_text


def test_synthesize_rejects_too_small_too_wide_or_invalid_csv(client):
    small_csv = make_mixed_df(n=10).to_csv(index=False).encode("utf-8")
    r_small = client.post(
        "/synthesize",
        files={"file": ("small.csv", small_csv, "text/csv")},
        data={"n_rows": "50", "engine": "copula"},
    )
    assert r_small.status_code in (400, 422)

    wide_df = pd.DataFrame(np.ones((25, 105)), columns=[f"c{i}" for i in range(105)])
    r_wide = client.post(
        "/synthesize",
        files={"file": ("wide.csv", wide_df.to_csv(index=False).encode("utf-8"), "text/csv")},
        data={"n_rows": "50", "engine": "copula"},
    )
    assert r_wide.status_code in (400, 422)

    r_empty = client.post(
        "/synthesize",
        files={"file": ("empty.csv", b"", "text/csv")},
        data={"n_rows": "50", "engine": "copula"},
    )
    assert r_empty.status_code in (400, 422)

    valid_csv = make_mixed_df(n=30).to_csv(index=False).encode("utf-8")
    r_eng = client.post(
        "/synthesize",
        files={"file": ("ok.csv", valid_csv, "text/csv")},
        data={"n_rows": "50", "engine": "unknown_engine"},
    )
    assert r_eng.status_code in (400, 422)


def test_tvae_returns_400_when_sdv_not_installed(client, monkeypatch):
    monkeypatch.setattr(custom_synth, "sdv_available", lambda: False)
    csv_bytes = make_mixed_df(n=30).to_csv(index=False).encode("utf-8")
    r = client.post(
        "/synthesize",
        files={"file": ("customers.csv", csv_bytes, "text/csv")},
        data={"n_rows": "40", "engine": "tvae"},
    )
    assert r.status_code == 400
    assert "copula" in r.json()["detail"].lower()


def test_tvae_local_generation_smoke():
    if not custom_synth.sdv_available():
        pytest.skip("sdv not installed")
    df = make_mixed_df(n=40)
    synth = custom_synth.generate_synthetic_tvae(df, n_rows=25, epochs=2)
    assert len(synth) == 25
    assert list(synth.columns) == list(df.columns)


def test_ui_client_capabilities_and_synthesize_with_wake_retry(client):
    api = ui.Api("http://testserver", session=client)
    caps = api.get_capabilities(timeout=5, pause=0)
    assert "copula" in caps["engines"]

    csv_bytes = make_mixed_df(n=50).to_csv(index=False).encode("utf-8")
    out = api.synthesize_csv(csv_bytes, "demo.csv", n_rows=60, engine="copula", timeout=10, pause=0)
    assert out["rows_generated"] == 60
    assert out["audit"]["privacy_gate"] in {"passed", "failed"}

    # Verify cold-start retry behaviour on transient connection failures
    calls = {"n": 0}

    class WakingSession:
        def get(self, url, params=None, timeout=None):
            calls["n"] += 1
            if calls["n"] < 3:
                raise requests.ConnectionError("render container waking")
            return client.get("/capabilities")

    waking_api = ui.Api("http://testserver", session=WakingSession())
    assert "copula" in waking_api.get_capabilities(timeout=5, pause=0)["engines"]
    assert calls["n"] == 3
