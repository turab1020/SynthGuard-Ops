"""ML Studio: feature engineering, AutoML real-vs-synthetic comparison, exports, routes."""

from __future__ import annotations

import io
import json
import zipfile

import numpy as np
import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from prometheus_client import CollectorRegistry

from synthguard.serving import studio_routes
from synthguard.serving.app import capabilities
from synthguard.studio import automl, exports
from synthguard.studio.automl import train_compare
from synthguard.studio.exports import build_pdf, build_project_zip
from synthguard.studio.features import apply_features, suggest_features

# the routes on their own app: the main app only mounts them when SYNTHGUARD_ENABLE_STUDIO=1
_studio_app = FastAPI()
_studio_app.include_router(studio_routes.build_router(CollectorRegistry()))
client = TestClient(_studio_app)


def _table(n: int = 400, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    age = rng.integers(18, 70, n)
    income = np.exp(rng.normal(10, 1.0, n)).round(2)
    hours = rng.integers(10, 60, n)
    city = rng.choice(["A", "B", "C", "D"], n)
    noise = rng.normal(size=n)
    y = ((age / 70 + np.log(income) / 14 + rng.normal(0, 0.15, n)) > 1.0).astype(int)
    return pd.DataFrame(
        {
            "age": age,
            "income": income,
            "income2": income * 1.0001,
            "hours": hours,
            "city": city,
            "const": 1,
            "noise": noise,
            "joined": pd.date_range("2020-01-01", periods=n, freq="D").astype(str),
            "label": np.where(y == 1, "yes", "no"),
        }
    )


def test_suggest_features_finds_the_obvious_things():
    out = suggest_features(_table(), "label")
    ops = {f["op"] for f in out["new_features"]}
    assert {"datetime_parts", "log1p"} <= ops
    dropped = {d["column"] for d in out["drop"]}
    assert "const" in dropped
    assert out["task"] == "classification"
    assert out["split"]["strategy"] == "time_based"
    assert any(p["abs_corr"] > 0.99 for p in out["correlated_pairs"])
    assert out["selection"]


def test_suggest_rejects_unknown_target():
    with pytest.raises(ValueError):
        suggest_features(_table(), "nope")


def test_apply_features_logs_and_changes_columns():
    df = _table()
    out, log = apply_features(
        df,
        [
            {"op": "datetime_parts", "columns": ["joined"]},
            {"op": "log1p", "columns": ["income"]},
            {"op": "ratio", "columns": ["income", "age"]},
            {"op": "drop", "columns": ["const"]},
        ],
    )
    assert "joined" not in out and "joined_year" in out
    assert "income_log" in out and "income_per_age" in out and "const" not in out
    assert len(log) == 4
    with pytest.raises(ValueError):
        apply_features(df, [{"op": "explode", "columns": ["age"]}])


def test_train_compare_classification_reports_retained_utility():
    real = _table(500, 0).drop(columns=["joined", "income2", "const"])
    synth = _table(500, 1).drop(columns=["joined", "income2", "const"])
    res = train_compare(real, synth, "label")
    assert res["task"] == "classification" and res["primary_metric"] == "roc_auc"
    assert len(res["models"]) >= 4
    assert 0 < res["best"]["retained"] <= 1.5
    assert res["curves"]["roc"]["real"] and res["confusion"]["labels"] == ["no", "yes"]
    assert res["importance"]["rows"]
    assert res["explanation"] and "privacy gate" in res["explanation"][-1]
    assert res["recommendation"]


def test_train_compare_regression_and_tuning():
    real = _table(300, 0).drop(columns=["joined", "label", "income2", "const"])
    synth = _table(300, 2).drop(columns=["joined", "label", "income2", "const"])
    res = train_compare(real, synth, "income", tune=True)
    assert res["task"] == "regression" and res["primary_metric"] == "r2"
    assert res["regression_scatter"]["actual"]
    assert res["tuning"] is None or "params" in res["tuning"]


def test_train_compare_needs_target_in_both():
    real = _table(100)
    with pytest.raises(ValueError):
        train_compare(real, real.drop(columns=["label"]), "label")


def test_pdf_report():
    pytest.importorskip("reportlab")
    pdf = build_pdf(
        {
            "title": "T",
            "verdict": "APPROVED",
            "facts": [["k", "v"]],
            "tables": [{"title": "t", "columns": ["a", "b"], "rows": [[1, 2]]}],
            "paragraphs": [{"title": "p", "text": "x < y"}],
        }
    )
    assert pdf.startswith(b"%PDF")


def test_project_zip():
    synth = _table(200, 3).drop(columns=["joined", "income2", "const"])
    z = zipfile.ZipFile(io.BytesIO(build_project_zip(synth, "label", "random_forest")))
    names = set(z.namelist())
    assert {
        "data/synthetic.csv",
        "model.joblib",
        "train.py",
        "predict.py",
        "project.ipynb",
    } <= names
    json.loads(z.read("project.ipynb"))
    compile(z.read("train.py").decode(), "train.py", "exec")
    compile(z.read("predict.py").decode(), "predict.py", "exec")


def test_assistant_answers_from_context_only():
    from synthguard.studio.assistant import answer

    verdict = {"status": "REJECTED", "reasons": ["MIA too high"], "fixes": ["Use Safer"]}
    out = answer("Why did privacy fail?", {"verdict": verdict})
    assert (
        out["intent"] == "privacy" and "REJECTED" in out["answer"] and "Use Safer" in out["answer"]
    )
    assert "Upload" in answer("how good is my data", {})["answer"]
    assert "rows" in answer("it failed", {"error": "CSV has 5 rows"})["answer"]
    with pytest.raises(ValueError):
        answer("  ")
    r = client.post(
        "/studio/assistant",
        data={"question": "what next?", "context": "{}"},
    )
    assert r.status_code == 200 and r.json()["suggestions"]
    assert (
        client.post("/studio/assistant", data={"question": "x", "context": "oops"}).status_code
        == 422
    )


def _csv(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode()


def test_studio_is_opt_in(monkeypatch):
    monkeypatch.delenv("SYNTHGUARD_ENABLE_STUDIO", raising=False)
    assert studio_routes.studio_available() is False
    assert capabilities()["studio"] is False
    monkeypatch.setenv("SYNTHGUARD_ENABLE_STUDIO", "1")
    assert studio_routes.studio_available() is True
    assert capabilities()["studio"] is True


def test_pdf_without_reportlab_uses_the_builtin_writer(monkeypatch):
    monkeypatch.setattr(exports, "pdf_available", lambda: False)
    payload = {
        "title": "Report (draft)",
        "verdict": "APPROVED",
        "facts": [["epsilon", "ε = 3"]],
        "tables": [{"title": "t", "columns": ["a", "b"], "rows": [[1, 2]]}],
        "paragraphs": [{"title": "p", "text": "back\\slash"}],
    }
    pdf = build_pdf(payload)
    assert pdf.startswith(b"%PDF-1.4") and pdf.rstrip().endswith(b"%%EOF")
    assert b"Report \\(draft\\)" in pdf  # parentheses escaped
    assert b"epsilon: ? = 3" in pdf  # non-Latin-1 replaced, not crashing
    xref = int(pdf.rsplit(b"startxref", 1)[1].split()[0])
    assert pdf[xref : xref + 4] == b"xref"  # offsets are right
    r = client.post("/studio/export/pdf", data={"payload": json.dumps(payload)})
    assert r.status_code == 200 and r.content.startswith(b"%PDF")


def test_shap_without_the_shap_package():
    real = _table(400, 0).drop(columns=["joined", "income2", "const"])
    feats = [c for c in real.columns if c != "label"]
    x, y = real[feats], (real["label"] == "yes").astype(int).to_numpy()
    pre = automl._preprocessor(x)
    for name in ("xgboost", "logistic_regression"):
        est = automl._estimators("classification", len(x))[name]
        pipe = automl.Pipeline([("pre", pre), ("model", est)]).fit(x, y)
        out = automl._shap_rows(pipe, x, name)
        assert out is not None and {r["feature"] for r in out["rows"]} <= set(feats)
        assert all(r["mean_abs_shap"] >= 0 for r in out["rows"])
    # xgboost: contributions + bias reproduce the model margin exactly (TreeSHAP property)
    pipe = automl.Pipeline(
        [
            ("pre", automl._preprocessor(x)),
            ("model", automl._estimators("classification", 400)["xgboost"]),
        ]
    ).fit(x, y)
    xt = pipe.named_steps["pre"].transform(x.head(20)).astype(float)
    vals = automl._shap_values(pipe.named_steps["model"], xt, "xgboost")
    margin = pipe.named_steps["model"].predict(xt, output_margin=True)
    base = margin - vals.sum(axis=1)
    assert np.allclose(base, base[0], atol=1e-4)
    assert automl._shap_values(pipe.named_steps["model"], xt, "svm") is None


def test_routes_end_to_end():
    df = _table(300).drop(columns=["income2"])
    r = client.post(
        "/studio/features/suggest",
        files={"file": ("d.csv", _csv(df), "text/csv")},
        data={"target": "label"},
    )
    assert r.status_code == 200 and r.json()["new_features"]
    r = client.post(
        "/studio/features/apply",
        files={"file": ("d.csv", _csv(df), "text/csv")},
        data={"ops": json.dumps([{"op": "drop", "columns": ["const"]}])},
    )
    assert r.status_code == 200 and "const" not in r.json()["csv_content"].splitlines()[0]
    bad = client.post(
        "/studio/features/apply",
        files={"file": ("d.csv", _csv(df), "text/csv")},
        data={"ops": "not json"},
    )
    assert bad.status_code == 422
    work = df.drop(columns=["joined", "const"])
    r = client.post(
        "/studio/train",
        files={
            "real": ("r.csv", _csv(work), "text/csv"),
            "synthetic": (
                "s.csv",
                _csv(_table(300, 5).drop(columns=["income2", "joined", "const"])),
                "text/csv",
            ),
        },
        data={"target": "label"},
    )
    assert r.status_code == 200 and r.json()["best"]["name"]
    r = client.post("/studio/export/pdf", data={"payload": json.dumps({"title": "x"})})
    assert r.status_code == 200 and r.content.startswith(b"%PDF")
    r = client.post(
        "/studio/export/project",
        files={"synthetic": ("s.csv", _csv(work), "text/csv")},
        data={"target": "label", "model": "random_forest"},
    )
    assert r.status_code == 200 and zipfile.is_zipfile(io.BytesIO(r.content))
