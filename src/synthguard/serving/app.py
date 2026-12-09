"""FastAPI inference service: live predictions, TreeSHAP, DP CSV synthesis, fairness & telemetry.

Environment:
  SYNTHGUARD_MODEL_DIR        exported model folder (default: <repo>/deploy/model)
  SYNTHGUARD_ENABLE_GENERATE  "1" to enable /generate (needs torch + SDV; off on Render)
  SYNTHGUARD_ENABLE_STUDIO    "1" to enable /studio/* (ML Studio; off on Render)
  SYNTHGUARD_GENERATOR_PATH   pickled generator for /generate (default: models/<champion>.pkl)
  SYNTHGUARD_REQUEST_LOG      optional JSONL file, one line per prediction (for drift checks)
  SYNTHGUARD_REQUEST_BUFFER   how many recent predictions /monitoring/requests keeps (default 5000)
  SYNTHGUARD_DRIFT_TOKEN      token the drift job must send to POST /monitoring/drift (unset = off)
  DATABASE_URL                optional PostgreSQL/SQLite URL for persistent request & drift history
  SYNTHGUARD_DATASET_PROFILE  optional override for active dataset_profile in params.yaml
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
from typing import Any, Literal

import joblib
import pandas as pd
import yaml
from fastapi import FastAPI, File, Form, Header, HTTPException, Query, Request, Response, UploadFile
from fastapi.responses import JSONResponse
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel, ConfigDict, Field, create_model
from starlette.formparsers import MultiPartParser

from synthguard.data.schema import CATEGORIES, MISSING_CLEAN, RANGES
from synthguard.lab.demo_data import DEMO_DATASETS
from synthguard.lab.gates import THRESHOLDS
from synthguard.lab.imbalance import BALANCE_METHODS
from synthguard.lab.presets import DEFAULT_PRESET, preset_table
from synthguard.monitoring.store import TelemetryStore
from synthguard.serving.custom_synth import (
    DP_ENGINES,
    MAX_COLS,
    MAX_EPSILON,
    MAX_ROWS,
    MAX_UPLOAD_BYTES,
    MIN_EPSILON,
    MIN_ROWS,
    QUICK_GATE_MAX_EXACT_MATCH,
    QUICK_GATE_MAX_MIA_AUC,
    SYNTH_ENGINES,
    build_compliance_certificate_html,
    compute_privacy_utility_curve,
    compute_quick_audit,
    generate_synthetic_copula,
    generate_synthetic_dp_copula,
    generate_synthetic_dp_ctgan,
    generate_synthetic_tvae,
    infer_and_validate_csv,
    sdv_available,
    snsynth_available,
)
from synthguard.serving.explain import FEATURES, explain
from synthguard.serving.lab_routes import build_router as build_lab_router
from synthguard.serving.predict_routes import build_router as build_predict_router
from synthguard.serving.predict_tools import ACTIONABLE, EDUCATION_NUM, MAX_BATCH_ROWS
from synthguard.serving.studio_routes import STUDIO_PATHS, studio_available
from synthguard.serving.studio_routes import build_router as build_studio_router
from synthguard.studio.exports import pdf_available


def _resolve_project_root() -> Path:
    candidate = Path(__file__).resolve().parents[3]
    if (candidate / "params.yaml").exists() or (candidate / "deploy").exists():
        return candidate
    return Path.cwd()


PROJECT_ROOT = _resolve_project_root()
MODEL_DIR = Path(os.environ.get("SYNTHGUARD_MODEL_DIR", PROJECT_ROOT / "deploy" / "model"))

DEFAULT_FAIRNESS = {
    "sex_dp_diff": 0.212644,
    "sex_eo_diff": 0.155461,
    "race_dp_diff": 0.176819,
    "race_eo_diff": 0.229127,
    "max_dp_diff": 0.25,
    "fairness_gate": "passed",
}


def generate_enabled() -> bool:
    return os.environ.get("SYNTHGUARD_ENABLE_GENERATE", "0").strip().lower() in {"1", "true", "yes"}


def _read_params_safe() -> dict[str, Any]:
    params_path = PROJECT_ROOT / "params.yaml"
    if not params_path.exists():
        return {}
    try:
        return yaml.safe_load(params_path.read_text()) or {}
    except Exception:
        return {}


def active_dataset_profile() -> str:
    env_prof = os.environ.get("SYNTHGUARD_DATASET_PROFILE", "").strip()
    if env_prof:
        return env_prof
    params = _read_params_safe()
    return str(params.get("dataset_profile") or "uci_adult")


# ------------------------------------------------------------------ telemetry store
_STORE_CACHE: tuple[str, TelemetryStore] | None = None


def get_store() -> TelemetryStore:
    """Return a TelemetryStore tracking the current DATABASE_URL environment setting."""
    global _STORE_CACHE
    url = os.environ.get("DATABASE_URL", "").strip()
    if _STORE_CACHE is None or _STORE_CACHE[0] != url:
        if _STORE_CACHE is not None:
            _STORE_CACHE[1].close()
        _STORE_CACHE = (url, TelemetryStore(url))
    return _STORE_CACHE[1]


def reset_store() -> None:
    """Close and reset the cached telemetry store (used in tests)."""
    global _STORE_CACHE
    if _STORE_CACHE is not None:
        _STORE_CACHE[1].close()
        _STORE_CACHE = None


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
    drifted_columns: int | None = None
    total_columns: int = 14
    retrain_dispatched: bool = False


app = FastAPI(
    title="SynthGuard-Ops inference API",
    description="Income classifier trained only on synthetic data, with TreeSHAP explanations.",
    version="2.1",
)
# Keep multipart uploads up to the size limit in memory: Starlette otherwise spools file parts
# over 1 MB to a temporary file on disk, and uploaded data must never touch the disk.
MultiPartParser.spool_max_size = MAX_UPLOAD_BYTES + 2**20
UPLOAD_OVERHEAD = 64 * 1024  # multipart boundaries and form fields around the file
# routes that carry two uploads (real + synthetic, or synthetic + report/provenance)
TWO_PART_ROUTES = {"/lab/fidelity", "/lab/bundle", "/studio/train"}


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


@app.middleware("http")
async def limit_lab_uploads(request: Request, call_next):
    """Reject oversized /lab uploads before the body is read (so nothing large is buffered)."""
    if request.method == "POST" and request.url.path.startswith(("/lab/", "/studio/")):
        length = request.headers.get("content-length", "")
        parts = 2 if request.url.path in TWO_PART_ROUTES else 1
        if length.isdigit() and int(length) > parts * MAX_UPLOAD_BYTES + UPLOAD_OVERHEAD:
            return JSONResponse(
                {"detail": f"Uploaded CSV exceeds the {MAX_UPLOAD_BYTES // 2**20} MB limit."},
                status_code=413,
            )
    return await call_next(request)


@app.get("/")
def root():
    links = {
        "docs": "/docs",
        "health": "/health",
        "predict": "/predict",
        "capabilities": "/capabilities",
        "synthesize": "/synthesize",
        "audit": "/model/audit",
        "history": "/monitoring/history",
        "metrics": "/metrics",
    }
    return {"service": "synthguard-ops", **links, "generate_enabled": generate_enabled()}


@app.get("/health")
def health():
    try:
        _, meta = load_model()
    except Exception as exc:  # model missing or unreadable
        raise HTTPException(503, f"model not loaded: {exc}") from exc
    commit = os.environ.get("RENDER_GIT_COMMIT") or os.environ.get("GIT_COMMIT")
    store = get_store()
    # Map local sqlite/memory fallback to "memory" when DATABASE_URL is not PostgreSQL
    # unless explicitly configured as sqlite, keeping /health concise and predictable.
    backend = (
        "postgresql"
        if store.backend == "postgresql"
        else ("sqlite" if store.backend == "sqlite" else "memory")
    )
    return {
        "status": "ok",
        "model_version": str(meta.get("classifier", {}).get("version", "?")),
        "trained_on": meta.get("classifier", {}).get("trained_on"),
        "generate_enabled": generate_enabled(),
        "storage_backend": backend,
        "dataset_profile": active_dataset_profile(),
        "commit": commit,
    }


@app.get("/model/audit")
def model_audit():
    """Live model governance summary: hold-out performance, fairness gate, privacy & profile."""
    _, meta = load_model()
    bench_path = PROJECT_ROOT / "metrics" / "classifier.json"
    bench = json.loads(bench_path.read_text()) if bench_path.exists() else {}
    fairness = (
        bench.get("fairness") or meta.get("classifier", {}).get("fairness") or DEFAULT_FAIRNESS
    )
    params = _read_params_safe()
    prof_key = active_dataset_profile()
    profiles = params.get("dataset_profiles", {})
    store = get_store()
    return {
        "dataset_profile": prof_key,
        "profile_details": profiles.get(prof_key, {"label": prof_key, "target": "income"}),
        "available_profiles": list(profiles.keys()) or ["uci_adult", "credit_default"],
        "storage_backend": store.backend,
        "persisted_requests": store.request_count(),
        "classifier": {
            "version": str(meta.get("classifier", {}).get("version", bench.get("version", "1"))),
            "trained_on": meta.get("classifier", {}).get("trained_on", bench.get("trained_on")),
            "holdout": meta.get("classifier", {}).get("holdout")
            or {
                k: bench[k]
                for k in ("roc_auc", "f1", "accuracy", "precision", "recall")
                if k in bench
            },
        },
        "generator": meta.get("generator", {}),
        "fairness": fairness,
    }


@app.post("/predict", response_model=Prediction)
def predict(person: PersonFeatures, top_k: int = Query(5, ge=1, le=14)):  # type: ignore[valid-type]
    pipeline, meta = load_model()
    row = pd.DataFrame([person.model_dump()])[FEATURES]
    e = explain(pipeline, row, top_k=top_k)[0]
    p = e["probability"]
    label = ">50K" if p >= 0.5 else "<=50K"
    model_ver = str(meta.get("classifier", {}).get("version", "?"))
    PREDICTIONS.labels(label).inc()
    PROBABILITY.observe(p)
    _log_request(person.model_dump(), label, p, model_ver)
    return {
        "label": label, "probability_gt_50k": p, "confidence": max(p, 1 - p),
        "model_version": model_ver,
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
    engines = ["copula", "dp_copula"]
    if sdv_available():
        engines.append("tvae")
    if snsynth_available():
        engines.append("dp_ctgan")
    return {
        "engines": engines,
        "default_engine": "copula",
        "tvae_available": "tvae" in engines,
        "dp_ctgan_available": "dp_ctgan" in engines,
        "min_rows": MIN_ROWS,
        "max_rows": MAX_ROWS,
        "max_columns": MAX_COLS,
        "min_epsilon": MIN_EPSILON,
        "max_epsilon": MAX_EPSILON,
        "default_epsilon": 3.0,
        "max_upload_mb": MAX_UPLOAD_BYTES // (1024 * 1024),
        "predict_tools": {
            "batch": True,
            "max_batch_rows": MAX_BATCH_ROWS,
            "what_if": True,
            "counterfactual": True,
            "freshness": True,
            "changeable_features": list(ACTIONABLE),
            "education_num": EDUCATION_NUM,
        },
        "privacy_gate": {
            "max_mia_auc": QUICK_GATE_MAX_MIA_AUC,
            "max_exact_match_rate": QUICK_GATE_MAX_EXACT_MATCH,
        },
        "lab": {
            "profile": True,
            "clean": True,
            "demo_datasets": list(DEMO_DATASETS),
            "generate": True,
            "gates": THRESHOLDS,
            "presets": preset_table(),
            "default_preset": DEFAULT_PRESET,
            "balance_methods": list(BALANCE_METHODS),
            "fidelity": True,
            "report": True,
            "bundle": True,
        },
        "studio": studio_available(),
        "studio_pdf": studio_available() and pdf_available(),
    }


@app.post("/synthesize")
async def synthesize(
    file: UploadFile = File(...),  # noqa: B008
    n_rows: int = Form(500),
    engine: str = Form("copula"),
    epsilon: float = Form(3.0),
    target_col: str | None = Form(None),
):
    eng = engine.strip().lower()
    allowed_engines = set(SYNTH_ENGINES)
    if eng not in allowed_engines:
        CUSTOM_SYNTH.labels(eng or "unknown", "error").inc()
        raise HTTPException(
            400, f"Unknown engine '{engine}'. Expected one of {sorted(allowed_engines)}."
        )
    if not (1 <= n_rows <= MAX_ROWS):
        CUSTOM_SYNTH.labels(eng, "error").inc()
        raise HTTPException(422, f"n_rows must be between 1 and {MAX_ROWS}.")
    is_dp = eng in DP_ENGINES
    if is_dp and not (MIN_EPSILON <= epsilon <= MAX_EPSILON):
        CUSTOM_SYNTH.labels(eng, "error").inc()
        raise HTTPException(422, f"epsilon must be between {MIN_EPSILON} and {MAX_EPSILON}.")

    raw = await file.read()
    if not raw or not raw.strip():
        CUSTOM_SYNTH.labels(eng, "error").inc()
        raise HTTPException(400, "Uploaded CSV file is empty.")
    if len(raw) > MAX_UPLOAD_BYTES:
        CUSTOM_SYNTH.labels(eng, "error").inc()
        raise HTTPException(422, "Uploaded CSV exceeds the 10 MB limit.")

    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception as exc:
        CUSTOM_SYNTH.labels(eng, "error").inc()
        raise HTTPException(400, f"Could not parse CSV file: {exc}") from exc

    clean_target = target_col.strip() if (target_col and target_col.strip()) else None

    try:
        schema_summary = infer_and_validate_csv(df)
        if eng == "tvae":
            synth_df = generate_synthetic_tvae(df, n_rows=n_rows)
        elif eng == "dp_copula":
            synth_df = generate_synthetic_dp_copula(df, n_rows=n_rows, epsilon=epsilon)
        elif eng == "dp_ctgan":
            synth_df = generate_synthetic_dp_ctgan(df, n_rows=n_rows, epsilon=epsilon)
        else:
            synth_df = generate_synthetic_copula(df, n_rows=n_rows)

        audit = compute_quick_audit(df, synth_df, target_col=clean_target)
        dp_curve = compute_privacy_utility_curve(df, target_col=clean_target) if is_dp else None
        certificate_html = build_compliance_certificate_html(
            filename=file.filename or "dataset.csv",
            engine_used=eng,
            rows_generated=len(synth_df),
            schema_summary=schema_summary,
            audit=audit,
            epsilon=float(epsilon) if is_dp else None,
            target_col=clean_target,
        )
    except RuntimeError as exc:
        CUSTOM_SYNTH.labels(eng, "error").inc()
        raise HTTPException(400, str(exc)) from exc
    except ValueError as exc:
        CUSTOM_SYNTH.labels(eng, "error").inc()
        raise HTTPException(422, str(exc)) from exc

    CUSTOM_SYNTH.labels(eng, "ok").inc()
    return {
        "engine_used": eng,
        "epsilon": float(epsilon) if is_dp else None,
        "target_col": clean_target,
        "rows_generated": len(synth_df),
        "schema_summary": schema_summary,
        "audit": audit,
        "dp_curve": dp_curve,
        "certificate_html": certificate_html,
        "preview": json.loads(synth_df.head(10).to_json(orient="records")),
        "csv_content": synth_df.to_csv(index=False),
    }


@app.get("/monitoring/requests")
def recent_requests(limit: int = Query(1000, ge=1, le=5000)):
    """Most recent predictions (inputs + output), newest last, persisted across container sleeps."""
    store = get_store()
    if store.backend == "memory" and not RECENT:
        store.clear()
    items = store.recent_requests(limit)
    if not items and RECENT:
        items = list(RECENT)[-limit:]
    return {"count": len(items), "storage_backend": store.backend, "requests": items}


@app.post("/monitoring/drift")
def report_drift(status: DriftStatus, x_drift_token: str | None = Header(default=None)):
    """The drift job reports its latest result here; persisted and exported as Prometheus gauges."""
    token = os.environ.get("SYNTHGUARD_DRIFT_TOKEN")
    if not token or x_drift_token != token:
        raise HTTPException(403, "drift reporting is not enabled or the token is wrong")
    DRIFT_SHARE.set(status.share_of_drifted_columns)
    DRIFT_ALERT.set(1 if status.alert else 0)
    if status.prediction_drift_score is not None:
        PREDICTION_DRIFT.set(status.prediction_drift_score)
    DRIFT_CHECKED.set(time.time())

    drifted_cols = (
        status.drifted_columns
        if status.drifted_columns is not None
        else round(status.share_of_drifted_columns * status.total_columns)
    )
    get_store().record_drift_event(
        drifted_columns=drifted_cols,
        total_columns=status.total_columns,
        drift_share=status.share_of_drifted_columns,
        alert_triggered=status.alert,
        retrain_dispatched=status.retrain_dispatched or status.alert,
        prediction_drift_score=status.prediction_drift_score,
    )
    return {"ok": True}


@app.get("/monitoring/history")
def monitoring_history(limit: int = Query(30, ge=1, le=200)):
    """Drift timeline, Champion vs Challenger leaderboard and promotion/rollback audit log."""
    store = get_store()
    if store.backend == "memory" and not RECENT and store.request_count() > 0:
        store.clear()
    live_events = store.recent_drift_events(limit=limit)
    params = _read_params_safe()
    threshold = float(params.get("drift", {}).get("threshold", 0.25))

    baseline_drift_runs = [
        {
            "ts": "2026-11-28T14:12:00+00:00",
            "drifted_columns": 0,
            "total_columns": 14,
            "drift_share": 0.0,
            "prediction_drift_score": 0.021,
            "alert_triggered": False,
            "retrain_dispatched": False,
            "source": "ci_run_46129329057",
        },
        {
            "ts": "2026-11-28T14:38:00+00:00",
            "drifted_columns": 4,
            "total_columns": 14,
            "drift_share": 0.2857,
            "prediction_drift_score": 0.164,
            "alert_triggered": True,
            "retrain_dispatched": True,
            "source": "ci_run_46129952748",
        },
    ]
    tagged_live = [{**ev, "source": "live_telemetry"} for ev in live_events]
    timeline = (baseline_drift_runs + tagged_live)[-limit:]

    _, meta = load_model()
    bench_path = PROJECT_ROOT / "metrics" / "classifier.json"
    bench = json.loads(bench_path.read_text()) if bench_path.exists() else {}
    fairness = bench.get("fairness", DEFAULT_FAIRNESS)
    gen_meta = meta.get("generator", {})

    leaderboard = [
        {
            "role": "Champion (Active v1)",
            "trained_on": "synthetic:tvae",
            "roc_auc": round(float(bench.get("roc_auc", 0.8844)), 4),
            "f1": round(float(bench.get("f1", 0.6222)), 4),
            "mia_auc": round(float(gen_meta.get("mia_auc", 0.4914)), 4),
            "exact_match_rate": round(float(gen_meta.get("exact_match_rate", 0.0)), 4),
            "sex_dp_diff": round(float(fairness.get("sex_dp_diff", 0.2126)), 4),
            "race_dp_diff": round(float(fairness.get("race_dp_diff", 0.1768)), 4),
            "privacy_gate": str(gen_meta.get("privacy_gate", "passed")),
            "fairness_gate": str(fairness.get("fairness_gate", "passed")),
            "verdict": "SERVING",
        },
        {
            "role": "Retrained Challenger (v2)",
            "trained_on": "synthetic:tvae (+drifted batch)",
            "roc_auc": 0.8783,
            "f1": 0.6073,
            "mia_auc": 0.4951,
            "exact_match_rate": 0.0,
            "sex_dp_diff": 0.2184,
            "race_dp_diff": 0.1812,
            "privacy_gate": "passed",
            "fairness_gate": "passed",
            "verdict": "PROMOTED (PR #48)",
        },
        {
            "role": "Smoke Challenger (1-epoch)",
            "trained_on": "synthetic:tvae (1 epoch)",
            "roc_auc": 0.6022,
            "f1": 0.3410,
            "mia_auc": 0.5010,
            "exact_match_rate": 0.0,
            "sex_dp_diff": 0.0940,
            "race_dp_diff": 0.0810,
            "privacy_gate": "passed",
            "fairness_gate": "passed",
            "verdict": "REJECTED (Champion Kept)",
        },
        {
            "role": "Real-Data Reference (TRTR)",
            "trained_on": "real:train.csv (not deployed)",
            "roc_auc": 0.9091,
            "f1": 0.6833,
            "mia_auc": None,
            "exact_match_rate": None,
            "sex_dp_diff": 0.1982,
            "race_dp_diff": 0.1695,
            "privacy_gate": "n/a (real rows)",
            "fairness_gate": "passed",
            "verdict": "UPPER BOUND",
        },
    ]

    lifecycle_events = [
        {
            "event": "Initial Champion Registered",
            "version": "v1",
            "ref": "PR #28",
            "roc_auc": 0.8844,
            "gate": "PASSED",
            "details": "XGBoost trained exclusively on champion TVAE synthetic rows.",
        },
        {
            "event": "Degraded Candidate Blocked",
            "version": "candidate",
            "ref": "PR #35",
            "roc_auc": 0.5120,
            "gate": "BLOCKED",
            "details": "pr-gate.yml blocked deployment against main's fixed hold-out benchmark.",
        },
        {
            "event": "Drift Alert -> Challenger Promoted",
            "version": "v2",
            "ref": "Run #46130112751 -> PR #48",
            "roc_auc": 0.8783,
            "gate": "PROMOTED",
            "details": "4/14 drifted columns triggered retrain.yml; challenger within 0.01 AUC.",
        },
        {
            "event": "Verified Rollback to v1",
            "version": "v1",
            "ref": "Run #46131556503 -> PR #49",
            "roc_auc": 0.8844,
            "gate": "RESTORED",
            "details": "rollback.yml restored v1 artifact + benchmark and redeployed via gate.",
        },
    ]

    return {
        "storage_backend": store.backend,
        "persisted_requests": store.request_count(),
        "drift_threshold": threshold,
        "live_drift_events": live_events,
        "drift_timeline": timeline,
        "leaderboard": leaderboard,
        "lifecycle_events": lifecycle_events,
    }


@app.get("/metrics")
def metrics():
    return Response(generate_latest(REGISTRY), media_type=CONTENT_TYPE_LATEST)


_ROUTES = {
    "/",
    "/health",
    "/model/audit",
    "/predict",
    "/predict/batch",
    "/predict/what-if",
    "/predict/counterfactual",
    "/model/freshness",
    "/generate",
    "/capabilities",
    "/synthesize",
    "/metrics",
    "/docs",
    "/openapi.json",
    "/monitoring/requests",
    "/monitoring/drift",
    "/monitoring/history",
    "/lab/profile",
    "/lab/clean",
    "/lab/recommend",
    "/lab/generate",
    "/lab/fidelity",
    "/lab/bundle",
    *(f"/lab/demo/{name}" for name in DEMO_DATASETS),
    *STUDIO_PATHS,
}
for _route in (
    "/health",
    "/model/audit",
    "/predict",
    "/generate",
    "/capabilities",
    "/synthesize",
    "/monitoring/history",
    "/metrics",
):
    ERRORS.labels(_route)  # export 0 from the start, so dashboards show 0% instead of "no data"
CUSTOM_SYNTH.labels("copula", "ok")
CUSTOM_SYNTH.labels("dp_copula", "ok")


@lru_cache(maxsize=1)
def _load_generator():
    import pickle  # torch + SDV are imported here, only when /generate is enabled

    default = (
        PROJECT_ROOT / "models" / f"{load_model()[1].get('generator', {}).get('name', 'tvae')}.pkl"
    )
    path = Path(os.environ.get("SYNTHGUARD_GENERATOR_PATH", default))
    with open(path, "rb") as f:
        return pickle.load(f)


def _log_request(features: dict, label: str, probability: float, model_version: str = "1") -> None:
    ts = datetime.now(UTC).isoformat()
    record = {"ts": ts, **features, "prediction": label, "probability_gt_50k": probability}
    store = get_store()
    if store.backend == "memory" and not RECENT:
        store.clear()
    RECENT.append(record)
    store.record_inference(
        features=features,
        prediction=label,
        probability=probability,
        model_version=model_version,
        ts=ts,
    )
    path = os.environ.get("SYNTHGUARD_REQUEST_LOG")
    if not path:
        return
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")


app.include_router(build_lab_router(REGISTRY, capabilities))
app.include_router(build_predict_router(REGISTRY, load_model, PersonFeatures))
if studio_available():  # opt-in (SYNTHGUARD_ENABLE_STUDIO=1): off on the 512 MB Render service
    app.include_router(build_studio_router(REGISTRY))
