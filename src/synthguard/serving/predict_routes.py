"""Prediction conveniences: POST /predict/batch, /predict/what-if, /predict/counterfactual and
GET /model/freshness. All additive; /predict itself is unchanged.

Batch files are parsed in memory and never written to disk, the request log or metrics labels.
What-if and counterfactual inputs are simulations, so they are not added to the drift log either.
The only metric is a request counter with fixed labels (endpoint, outcome).
"""

# No `from __future__ import annotations`: the request models are built inside build_router, and
# FastAPI must see the real classes (not strings) in the route signatures.
import os
from collections.abc import Callable
from typing import Any

from fastapi import APIRouter, File, Form, HTTPException, Response, UploadFile
from prometheus_client import CollectorRegistry, Counter
from pydantic import BaseModel, ConfigDict, ValidationError, create_model
from starlette.concurrency import run_in_threadpool

from synthguard.serving.custom_synth import MAX_UPLOAD_BYTES
from synthguard.serving.predict_tools import (
    BATCH_REASONS,
    batch_csv,
    batch_predict,
    counterfactual,
    freshness,
    read_batch,
    what_if,
)

ENDPOINTS = ("batch", "what_if", "counterfactual", "freshness")


def build_router(
    registry: CollectorRegistry,
    load_model: Callable[[], tuple[Any, dict]],
    schema: type[BaseModel],
) -> APIRouter:
    """Router with its request counter registered on the service's registry.

    `load_model` returns (pipeline, meta); `schema` is the /predict input model (PersonFeatures)."""
    router = APIRouter(tags=["prediction tools"])
    calls = Counter(
        "synthguard_predict_tools_requests_total",
        "Batch / what-if / counterfactual / freshness requests by outcome",
        ["endpoint", "outcome"],
        registry=registry,
    )
    for endpoint in ENDPOINTS:
        calls.labels(endpoint, "ok")
        calls.labels(endpoint, "error")

    def counted(endpoint: str, fn: Callable[[], Any]) -> Any:
        try:
            result = fn()
        except HTTPException:
            calls.labels(endpoint, "error").inc()
            raise
        except ValueError as exc:  # messages are phrased without data values
            calls.labels(endpoint, "error").inc()
            raise HTTPException(422, str(exc)) from exc
        calls.labels(endpoint, "ok").inc()
        return result

    WhatIfRequest = create_model(  # noqa: N806 - a pydantic model class
        "WhatIfRequest",
        __config__=ConfigDict(extra="forbid"),
        person=(schema, ...),
        changes=(dict[str, str | int], ...),
    )

    @router.post("/predict/batch")
    async def predict_batch(
        file: UploadFile = File(...),  # noqa: B008
        output: str = Form("json"),
        top_k: int = Form(BATCH_REASONS),
    ):
        """Score a CSV of up to 1000 people (the 14 /predict columns; extra columns ignored).
        Returns label, probability and the top SHAP reasons per row, and the bad rows with the
        column at fault. output=csv returns the same as a CSV file."""
        raw = await file.read()
        if len(raw) > MAX_UPLOAD_BYTES:
            calls.labels("batch", "error").inc()
            raise HTTPException(422, f"File exceeds the {MAX_UPLOAD_BYTES // 2**20} MB limit.")
        if output not in {"json", "csv"}:
            calls.labels("batch", "error").inc()
            raise HTTPException(422, "output must be 'json' or 'csv'.")
        k = max(1, min(int(top_k), 5))

        def run() -> dict[str, Any]:
            pipeline, meta = load_model()
            body = batch_predict(pipeline, read_batch(raw), schema, top_k=k)
            return {"model_version": str(meta.get("classifier", {}).get("version", "?")), **body}

        body = await run_in_threadpool(counted, "batch", run)
        if output == "csv":
            return Response(
                batch_csv(body),
                media_type="text/csv",
                headers={"Content-Disposition": 'attachment; filename="predictions.csv"'},
            )
        return body

    @router.post("/predict/what-if")
    def predict_what_if(req: WhatIfRequest, top_k: int = 5):  # type: ignore[valid-type]
        """Re-score a person with some inputs changed: both predictions, the probability delta,
        whether the class flipped, and how each feature's SHAP contribution moved."""

        def run() -> dict[str, Any]:
            base = req.person.model_dump()
            try:
                scenario = schema(**{**base, **req.changes}).model_dump()
            except ValidationError as exc:
                errs = [e for e in exc.errors() if e.get("loc")]
                unknown = sorted({str(e["loc"][0]) for e in errs if e["type"] == "extra_forbidden"})
                bad = sorted({str(e["loc"][0]) for e in errs if e["type"] != "extra_forbidden"})
                parts = [f"unknown input(s): {', '.join(unknown)}"] if unknown else []
                parts += [f"value not allowed for: {', '.join(bad)}"] if bad else []
                raise HTTPException(
                    422, "Cannot apply the changes: " + "; ".join(parts) + "."
                ) from exc
            pipeline, _ = load_model()
            return what_if(pipeline, base, scenario, top_k=max(1, min(top_k, 14)))

        return counted("what_if", run)

    @router.post("/predict/counterfactual")
    def predict_counterfactual(person: schema):  # type: ignore[valid-type]
        """Smallest one- or two-feature changes (education, occupation, workclass, hours,
        capital gain) that flip the prediction. Illustrative, not advice."""

        def run() -> dict[str, Any]:
            pipeline, _ = load_model()
            return counterfactual(pipeline, person.model_dump())

        return counted("counterfactual", run)

    @router.get("/model/freshness")
    def model_freshness():
        """Model version, training data, model and deployed commits, and the model's age."""

        def run() -> dict[str, Any]:
            _, meta = load_model()
            deployed = os.environ.get("RENDER_GIT_COMMIT") or os.environ.get("GIT_COMMIT")
            return freshness(meta, deployed, os.environ.get("SYNTHGUARD_MODEL_DATE"))

        return counted("freshness", run)

    return router
