"""Tests for persistent TelemetryStore (SQLite / memory fallback) and /monitoring/history."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pytest
from conftest import make_raw
from fastapi.testclient import TestClient

from synthguard.data.prepare import clean
from synthguard.monitoring.store import TelemetryStore
from synthguard.serving import app as service
from synthguard.serving.classifier import train

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ui"))
import client as ui  # noqa: E402

PERSON = {
    "age": 45, "workclass": "Private", "fnlwgt": 190000, "education": "Masters",
    "education_num": 14, "marital_status": "Married-civ-spouse", "occupation": "Exec-managerial",
    "relationship": "Husband", "race": "White", "sex": "Male", "capital_gain": 0,
    "capital_loss": 0, "hours_per_week": 50, "native_country": "United-States",
}  # fmt: skip


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("model_store")
    df = clean(make_raw(n=600, seed=4)).drop_duplicates().reset_index(drop=True)
    df["income"] = np.where(df["education_num"] >= 12, ">50K", "<=50K")
    pipe = train(df, {"n_estimators": 20, "max_depth": 3, "learning_rate": 0.2}, seed=0)
    joblib.dump(pipe, d / "classifier.joblib")
    (d / "meta.json").write_text(
        json.dumps({"classifier": {"version": "1", "trained_on": "synthetic:tvae"}})
    )
    return d


def test_telemetry_store_memory_and_sqlite_persistence(tmp_path):
    # 1. Default empty DATABASE_URL -> in-memory fallback
    mem = TelemetryStore("")
    assert mem.backend == "memory"
    mem.record_inference(PERSON, ">50K", 0.91, model_version="1")
    assert mem.request_count() == 1
    assert mem.recent_requests(10)[0]["age"] == 45
    mem.close()

    # 2. Persistent SQLite file survives re-instantiation (simulating container sleep/restart)
    db_url = f"sqlite:///{tmp_path / 'telemetry.db'}"
    store1 = TelemetryStore(db_url)
    assert store1.backend == "sqlite"
    store1.record_inference({**PERSON, "age": 38}, "<=50K", 0.22, model_version="1")
    store1.record_drift_event(
        drifted_columns=4,
        total_columns=14,
        drift_share=0.2857,
        alert_triggered=True,
        retrain_dispatched=True,
        prediction_drift_score=0.14,
    )
    store1.close()

    store2 = TelemetryStore(db_url)
    reqs = store2.recent_requests(10)
    assert len(reqs) == 1 and reqs[0]["age"] == 38 and reqs[0]["prediction"] == "<=50K"
    drifts = store2.recent_drift_events(10)
    assert len(drifts) == 1 and drifts[0]["alert_triggered"] is True
    assert drifts[0]["drifted_columns"] == 4
    store2.close()


def test_unreachable_postgres_url_degrades_gracefully_to_memory():
    store = TelemetryStore("postgresql://invalid_user:bad@127.0.0.1:1/nonexistent_db")
    assert store.backend == "memory"
    store.record_inference(PERSON, ">50K", 0.85)
    assert store.request_count() == 1
    store.close()


def test_api_persists_predictions_and_serves_monitoring_history(model_dir, tmp_path, monkeypatch):
    db_url = f"sqlite:///{tmp_path / 'api_telemetry.db'}"
    monkeypatch.setattr(service, "MODEL_DIR", model_dir)
    monkeypatch.setenv("DATABASE_URL", db_url)
    monkeypatch.setenv("SYNTHGUARD_DRIFT_TOKEN", "tok123")
    monkeypatch.delenv("SYNTHGUARD_REQUEST_LOG", raising=False)
    service.load_model.cache_clear()
    service.reset_store()
    service.RECENT.clear()

    client = TestClient(service.app)
    assert client.get("/health").json()["storage_backend"] == "sqlite"

    assert client.post("/predict", json={**PERSON, "age": 52}).status_code == 200

    # Simulate container sleep wiping in-memory deque + reconnecting store
    service.RECENT.clear()
    service.reset_store()

    persisted = client.get("/monitoring/requests").json()
    assert persisted["count"] == 1
    assert persisted["requests"][0]["age"] == 52

    drift_payload = {
        "share_of_drifted_columns": 0.357,
        "dataset_drift": True,
        "prediction_drift_score": 0.19,
        "alert": True,
        "drifted_columns": 5,
        "total_columns": 14,
        "retrain_dispatched": True,
    }
    r_drift = client.post(
        "/monitoring/drift", json=drift_payload, headers={"X-Drift-Token": "tok123"}
    )
    assert r_drift.status_code == 200

    api = ui.Api("http://testserver", session=client)
    history = api.get_monitoring_history(limit=20, timeout=5, pause=0)
    assert history["storage_backend"] == "sqlite"
    assert history["persisted_requests"] == 1
    assert len(history["live_drift_events"]) == 1
    assert history["live_drift_events"][0]["drifted_columns"] == 5
    assert len(history["leaderboard"]) >= 3
    assert len(history["lifecycle_events"]) >= 3
    service.reset_store()
