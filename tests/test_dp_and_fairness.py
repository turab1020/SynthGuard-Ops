"""Tests for Differential Privacy synthesis, TSTR/MIA audit, HTML certificate and Fairness gate."""

from __future__ import annotations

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
from synthguard.evaluation.fairness import (
    audit_fairness,
    audit_predictions,
    demographic_parity_difference,
    equalized_odds_difference,
)
from synthguard.serving import app as service
from synthguard.serving import custom_synth
from synthguard.serving.classifier import train
from synthguard.tracking.mlflow_utils import mlflow_config_summary

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ui"))
import client as ui  # noqa: E402


def make_customer_df(n: int = 160, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    age = rng.integers(20, 70, size=n)
    income = np.round(25_000 + age * 950 + rng.normal(0, 6000, size=n), 2)
    segment = rng.choice(["Retail", "SMB", "Enterprise"], size=n, p=[0.5, 0.3, 0.2])
    logits = -2.2 + 0.03 * age + np.where(segment == "Enterprise", 1.1, 0.0)
    approved = np.where(rng.random(size=n) < (1 / (1 + np.exp(-logits))), "yes", "no")
    return pd.DataFrame(
        {"age": age, "annual_income": income, "segment": segment, "approved": approved}
    )


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("model_dp_fair")
    df = clean(make_raw(n=600, seed=4)).drop_duplicates().reset_index(drop=True)
    df["income"] = np.where(df["education_num"] >= 12, ">50K", "<=50K")
    pipe = train(df, {"n_estimators": 20, "max_depth": 3, "learning_rate": 0.2}, seed=0)
    joblib.dump(pipe, d / "classifier.joblib")
    (d / "meta.json").write_text(
        json.dumps({"classifier": {"version": "1", "trained_on": "synthetic:tvae"}})
    )
    return d, pipe, df


@pytest.fixture
def client(model_dir, monkeypatch):
    d, _, _ = model_dir
    monkeypatch.setattr(service, "MODEL_DIR", d)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("SYNTHGUARD_REQUEST_LOG", raising=False)
    service.load_model.cache_clear()
    service.reset_store()
    service.RECENT.clear()
    return TestClient(service.app)


@pytest.mark.parametrize("epsilon", [1.0, 3.0, 10.0])
def test_dp_copula_across_epsilons_and_tradeoff_curve(epsilon):
    df = make_customer_df(n=150)
    synth = custom_synth.generate_synthetic_dp_copula(df, n_rows=120, epsilon=epsilon, seed=5)
    assert len(synth) == 120
    assert list(synth.columns) == list(df.columns)
    assert synth["age"].between(df["age"].min(), df["age"].max()).all()

    audit = custom_synth.compute_quick_audit(df, synth, target_col="approved", seed=5)
    assert 0.0 <= audit["overall_fidelity_score"] <= 1.0
    assert 0.0 <= audit["mia_auc"] <= 1.0
    assert audit["tstr_utility"] is not None and 0.0 <= audit["tstr_utility"] <= 1.0


def test_privacy_utility_curve_Shows_higher_fidelity_at_high_epsilon():
    df = make_customer_df(n=200, seed=19)
    curve = custom_synth.compute_privacy_utility_curve(
        df, target_col="approved", epsilons=[1.0, 3.0, 10.0], seed=19
    )
    assert [pt["epsilon"] for pt in curve] == [1.0, 3.0, 10.0]
    assert curve[-1]["overall_fidelity_score"] >= curve[0]["overall_fidelity_score"] - 0.05
    assert all(pt["tstr_utility"] is not None for pt in curve)


def test_synthesize_dp_endpoint_returns_tstr_mia_curve_and_certificate(client):
    df = make_customer_df(n=140)
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    api = ui.Api("http://testserver", session=client)
    res = api.synthesize_csv(
        file_bytes=csv_bytes,
        filename="credit_apps.csv",
        n_rows=100,
        engine="dp_copula",
        epsilon=3.0,
        target_col="approved",
        timeout=15,
        pause=0,
    )
    assert res["engine_used"] == "dp_copula"
    assert res["epsilon"] == 3.0
    assert res["target_col"] == "approved"
    assert res["rows_generated"] == 100
    assert isinstance(res["audit"]["tstr_utility"], float)
    assert isinstance(res["audit"]["mia_auc"], float)
    assert isinstance(res["dp_curve"], list) and len(res["dp_curve"]) == 3
    cert = res["certificate_html"]
    assert "<!DOCTYPE html>" in cert
    assert "credit_apps.csv" in cert
    assert "DP_COPULA" in cert
    assert "SHA-256 Digest" in cert
    assert "Exact Match Rate &le; 1.00%" in cert and "MIA AUC &le; 0.650" in cert


def test_fairness_metrics_and_model_audit_endpoint(client, model_dir):
    _, pipe, df = model_dir
    groups = pd.Series(["Male"] * 50 + ["Female"] * 50)
    y_true = np.array([1, 0] * 50)
    # Biased predictions: Male 80% positive, Female 20% positive -> DP diff = 0.60
    y_pred = np.array([1] * 40 + [0] * 10 + [1] * 10 + [0] * 40)
    assert demographic_parity_difference(y_pred, groups) == pytest.approx(0.60, abs=1e-6)
    assert 0.0 <= equalized_odds_difference(y_true, y_pred, groups) <= 1.0

    verdict_fail = audit_predictions(
        y_true, y_pred, pd.DataFrame({"sex": groups, "race": groups}), max_dp_diff=0.25
    )
    assert verdict_fail["fairness_gate"] == "failed"

    fair_holdout = audit_fairness(pipe, df, max_dp_diff=0.35)
    assert {"sex_dp_diff", "race_dp_diff", "sex_eo_diff", "race_eo_diff", "fairness_gate"} <= set(
        fair_holdout
    )

    api = ui.Api("http://testserver", session=client)
    audit_resp = api.get_model_audit(timeout=5, pause=0)
    assert audit_resp["dataset_profile"] in {"uci_adult", "credit_default"}
    assert "sex_dp_diff" in audit_resp["fairness"]
    assert "race_dp_diff" in audit_resp["fairness"]


def test_mlflow_remote_dagshub_env_and_local_fallback(monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.delenv("MLFLOW_TRACKING_USERNAME", raising=False)
    monkeypatch.delenv("MLFLOW_TRACKING_PASSWORD", raising=False)
    local_cfg = mlflow_config_summary()
    assert local_cfg["backend"] == "sqlite"
    assert local_cfg["auth_configured"] is False

    monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://dagshub.com/demo/SynthGuard-Ops.mlflow")
    monkeypatch.setenv("MLFLOW_TRACKING_USERNAME", "nufil")
    monkeypatch.setenv("MLFLOW_TRACKING_PASSWORD", "secret_token")
    remote_cfg = mlflow_config_summary()
    assert remote_cfg["backend"] == "remote"
    assert remote_cfg["auth_configured"] is True
