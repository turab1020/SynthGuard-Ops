"""FastAPI inference service: live predictions with TreeSHAP explanations and Prometheus metrics.

Environment:
  SYNTHGUARD_MODEL_DIR        exported model folder (default: <repo>/deploy/model)
  SYNTHGUARD_ENABLE_GENERATE  "1" to enable /generate (needs torch + SDV; off on Render)
  SYNTHGUARD_GENERATOR_PATH   pickled generator for /generate (default: models/<champion>.pkl)
  SYNTHGUARD_REQUEST_LOG      optional JSONL file, one line per prediction (for drift checks)
  SYNTHGUARD_REQUEST_BUFFER   how many recent predictions /monitoring/requests keeps (default 5000)
  SYNTHGUARD_DRIFT_TOKEN      token the drift job must send to POST /monitoring/drift (unset = off)
"""

from __future__ import annotations

import io
import json
import os
import time
from collections import deque
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, File, Form, Header, HTTPException, Query, Request, Response, UploadFile
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel, ConfigDict, Field, create_model

from synthguard.data.schema import CATEGORIES, MISSING_CLEAN, RANGES
from synthguard.serving.custom_synth import (
    MAX_COLS,
    MAX_ROWS,
    MIN_ROWS,
    compute_quick_audit,
    generate_synthetic_copula,
    generate_synthetic_tvae,
    infer_and_validate_csv,
    sdv_available,
)
from synthguard.serving.explain import FEATURES, explain

PROJECT_ROOT = Path(__file__).resolve().parents[3]
MODEL_DIR = Path(os.environ.get("SYNTHGUARD_MODEL_DIR", PROJECT_ROOT / "deploy" / "model"))


def generate_enabled() -> bool:
    return os.environ.get("SYNTHGUARD_ENABLE_GENERATE", "0").strip().lower() in {"1", "true", "yes"}


# ------------------------------------------------------------------ request schema (from pandera)
def _field(name: str):
    if name in CATEGORIES:
        allowed = tuple(CATEGORIES[name]) + (MISSING_CLEAN,)
        return (Literal.__getitem__(allowed), ...)
    if name in RANGES:
        lo, hi = RANGES[name]
        return (int, Field(..., ge=lo, le=hi))
    if name == "fnlwgt":
        return (int, Field(..., gt=0))
    return (int, Field(..., ge=0))  # capital_gain, capital_loss


EXAMPLE = {
    "age": 45, "workclass": "Private", "fnlwgt": 190000, "education": "Masters",
    "education_num": 14, "marital_status": "Married-civ-spouse", "occupation": "Exec-managerial",
    "relationship": "Husband", "race": "White", "sex": "Male", "capital_gain": 0,
    "capital_loss": 0, "hours_per_week": 50, "native_country": "United-States",
}  # fmt: skip


PersonFeatures = create_model(
    "PersonFeatures",
    __config__=ConfigDict(extra="forbid", json_schema_extra={"examples": [EXAMPLE]}),
    **{f: _field(f) for f in FEATURES},
)


class Contribution(BaseModel):
    feature: str
    value: str | int | float
    contribution: float


class Explanation(BaseModel):
    base_value: float
    logit: float
    top_features: list[Contribution]
    other_features: float


class Prediction(BaseModel):
    label: Literal[">50K", "<=50K"]
    probability_gt_50k: float
    confidence: float
    model_version: str
    explanation: Explanation


# ------------------------------------------------------------------ model + metrics
@lru_cache(maxsize=1)
def load_model():
    pipeline = joblib.load(MODEL_DIR / "classifier.joblib")
    meta_path = MODEL_DIR / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    return pipeline, meta


REGISTRY = CollectorRegistry()
REQUESTS = Counter("synthguard_requests_total", "HTTP requests", ["endpoint", "method", "status"],
                   registry=REGISTRY)  # fmt: skip
ERRORS = Counter("synthguard_errors_total", "Requests that ended in a 5xx error", ["endpoint"],
                 registry=REGISTRY)  # fmt: skip
LATENCY = Histogram("synthguard_request_latency_seconds", "Request latency", ["endpoint"],
                    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5),
                    registry=REGISTRY)  # fmt: skip
PREDICTIONS = Counter("synthguard_predictions_total", "Predictions by label", ["label"],
                      registry=REGISTRY)  # fmt: skip
PROBABILITY = Histogram("synthguard_prediction_probability", "Predicted P(income > 50K)",
                        buckets=[i / 10 for i in range(1, 11)], registry=REGISTRY)  # fmt: skip
DRIFT_SHARE = Gauge("synthguard_drift_share", "Share of drifted input columns (latest check)",
                    registry=REGISTRY)  # fmt: skip
DRIFT_ALERT = Gauge("synthguard_drift_alert", "1 if the latest drift check raised an alert",
                    registry=REGISTRY)  # fmt: skip
PREDICTION_DRIFT = Gauge(
    "synthguard_prediction_drift_score",
    "Drift score of predicted probabilities (latest check)",
    registry=REGISTRY,
)
DRIFT_CHECKED = Gauge(
    "synthguard_drift_last_check_timestamp",
    "Unix time of the latest drift check",
    registry=REGISTRY,
)
CUSTOM_SYNTH = Counter(
    "synthguard_custom_synth_requests_total",
    "Custom CSV synthesis requests",
    ["engine", "status"],
    registry=REGISTRY,
)
RECENT = deque(maxlen=int(os.environ.get("SYNTHGUARD_REQUEST_BUFFER", "5000")))


class DriftStatus(BaseModel):
    share_of_drifted_columns: float = Field(..., ge=0, le=1)
    dataset_drift: bool
    prediction_drift_score: float | None = None
    alert: bool


app = FastAPI(
    title="SynthGuard-Ops inference API",
    description="Income classifier trained only on synthetic data, with TreeSHAP explanations.",
    version="2.0",
)


@app.middleware("http")
async def observe(request: Request, call_next):
    endpoint = request.url.path if request.url.path in _ROUTES else "other"
    start = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        ERRORS.labels(endpoint).inc()
        REQUESTS.labels(endpoint, request.method, "500").inc()
        raise
    LATENCY.labels(endpoint).observe(time.perf_counter() - start)
    REQUESTS.labels(endpoint, request.method, str(response.status_code)).inc()
    if response.status_code >= 500:
        ERRORS.labels(endpoint).inc()
    return response


@app.get("/")
def root():
    links = {"docs": "/docs", "health": "/health", "predict": "/predict", "metrics": "/metrics"}
    return {"service": "synthguard-ops", **links, "generate_enabled": generate_enabled()}


@app.get("/health")
def health():
    try:
        _, meta = load_model()
    except Exception as exc:  # model missing or unreadable
        raise HTTPException(503, f"model not loaded: {exc}") from exc
    commit = os.environ.get("RENDER_GIT_COMMIT") or os.environ.get("GIT_COMMIT")
    return {"status": "ok", "model_version": str(meta.get("classifier", {}).get("version", "?")),
            "trained_on": meta.get("classifier", {}).get("trained_on"),
            "generate_enabled": generate_enabled(), "commit": commit}  # fmt: skip


@app.post("/predict", response_model=Prediction)
def predict(person: PersonFeatures, top_k: int = Query(5, ge=1, le=14)):  # type: ignore[valid-type]
    pipeline, meta = load_model()
    row = pd.DataFrame([person.model_dump()])[FEATURES]
    e = explain(pipeline, row, top_k=top_k)[0]
    p = e["probability"]
    label = ">50K" if p >= 0.5 else "<=50K"
    PREDICTIONS.labels(label).inc()
    PROBABILITY.observe(p)
    _log_request(person.model_dump(), label, p)
    return {
        "label": label, "probability_gt_50k": p, "confidence": max(p, 1 - p),
        "model_version": str(meta.get("classifier", {}).get("version", "?")),
        "explanation": {k: e[k] for k in ("base_value", "logit", "top_features", "other_features")},
    }  # fmt: skip


@app.get("/generate")
def generate(n: int = Query(10, ge=1, le=1000)):
    if not generate_enabled():
        raise HTTPException(404, "/generate is disabled here (set SYNTHGUARD_ENABLE_GENERATE=1)")
    gen = _load_generator()
    rows = gen.sample(n)
    _, meta = load_model()
    return {"generator": meta.get("generator", {}), "rows": rows.to_dict(orient="records")}


@app.get("/capabilities")
def capabilities():
    engines = ["copula", *(["tvae"] if sdv_available() else [])]
    return {
        "engines": engines,
        "default_engine": "copula",
        "tvae_available": "tvae" in engines,
        "min_rows": MIN_ROWS,
        "max_rows": MAX_ROWS,
        "max_columns": MAX_COLS,
    }


@app.post("/synthesize")
async def synthesize(
    file: UploadFile = File(...),  # noqa: B008
    n_rows: int = Form(500),
    engine: str = Form("copula"),
):
    eng = engine.strip().lower()
    if eng not in {"copula", "tvae"}:
        CUSTOM_SYNTH.labels(eng or "unknown", "error").inc()
        raise HTTPException(400, f"Unknown engine '{engine}'. Expected 'copula' or 'tvae'.")
    if not (1 <= n_rows <= MAX_ROWS):
        CUSTOM_SYNTH.labels(eng, "error").inc()
        raise HTTPException(422, f"n_rows must be between 1 and {MAX_ROWS}.")

    raw = await file.read()
    if not raw or not raw.strip():
        CUSTOM_SYNTH.labels(eng, "error").inc()
        raise HTTPException(400, "Uploaded CSV file is empty.")
    if len(raw) > 10 * 1024 * 1024:
        CUSTOM_SYNTH.labels(eng, "error").inc()
        raise HTTPException(422, "Uploaded CSV exceeds the 10 MB limit.")

    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception as exc:
        CUSTOM_SYNTH.labels(eng, "error").inc()
        raise HTTPException(400, f"Could not parse CSV file: {exc}") from exc

    try:
        schema_summary = infer_and_validate_csv(df)
        if eng == "tvae":
            synth_df = generate_synthetic_tvae(df, n_rows=n_rows)
        else:
            synth_df = generate_synthetic_copula(df, n_rows=n_rows)
        audit = compute_quick_audit(df, synth_df)
    except RuntimeError as exc:
        CUSTOM_SYNTH.labels(eng, "error").inc()
        raise HTTPException(400, str(exc)) from exc
    except ValueError as exc:
        CUSTOM_SYNTH.labels(eng, "error").inc()
        raise HTTPException(422, str(exc)) from exc

    CUSTOM_SYNTH.labels(eng, "ok").inc()
    return {
        "engine_used": eng,
        "rows_generated": len(synth_df),
        "schema_summary": schema_summary,
        "audit": audit,
        "preview": json.loads(synth_df.head(10).to_json(orient="records")),
        "csv_content": synth_df.to_csv(index=False),
    }


@app.get("/monitoring/requests")
def recent_requests(limit: int = Query(1000, ge=1, le=5000)):
    """Most recent predictions (inputs + output), newest last, for the drift job."""
    items = list(RECENT)[-limit:]
    return {"count": len(items), "requests": items}


@app.post("/monitoring/drift")
def report_drift(status: DriftStatus, x_drift_token: str | None = Header(default=None)):
    """The drift job reports its latest result here; exported as Prometheus gauges."""
    token = os.environ.get("SYNTHGUARD_DRIFT_TOKEN")
    if not token or x_drift_token != token:
        raise HTTPException(403, "drift reporting is not enabled or the token is wrong")
    DRIFT_SHARE.set(status.share_of_drifted_columns)
    DRIFT_ALERT.set(1 if status.alert else 0)
    if status.prediction_drift_score is not None:
        PREDICTION_DRIFT.set(status.prediction_drift_score)
    DRIFT_CHECKED.set(time.time())
    return {"ok": True}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(REGISTRY), media_type=CONTENT_TYPE_LATEST)


_ROUTES = {
    "/",
    "/health",
    "/predict",
    "/generate",
    "/capabilities",
    "/synthesize",
    "/metrics",
    "/docs",
    "/openapi.json",
    "/monitoring/requests",
    "/monitoring/drift",
}
for _route in ("/health", "/predict", "/generate", "/capabilities", "/synthesize", "/metrics"):
    ERRORS.labels(_route)  # export 0 from the start, so dashboards show 0% instead of "no data"
CUSTOM_SYNTH.labels("copula", "ok")


@lru_cache(maxsize=1)
def _load_generator():
    import pickle  # torch + SDV are imported here, only when /generate is enabled

    default = (
        PROJECT_ROOT / "models" / f"{load_model()[1].get('generator', {}).get('name', 'tvae')}.pkl"
    )
    path = Path(os.environ.get("SYNTHGUARD_GENERATOR_PATH", default))
    with open(path, "rb") as f:
        return pickle.load(f)


def _log_request(features: dict, label: str, probability: float) -> None:
    record = {"ts": datetime.now(UTC).isoformat(), **features,
              "prediction": label, "probability_gt_50k": probability}  # fmt: skip
    RECENT.append(record)
    path = os.environ.get("SYNTHGUARD_REQUEST_LOG")
    if not path:
        return
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")
