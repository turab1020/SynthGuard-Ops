"""ML Studio routes: /studio/features/*, /studio/train, /studio/export/*.

Same privacy stance as /lab: uploads are parsed in memory, never written to disk or logged, and
error messages do not echo column names or values. Registered only when
SYNTHGUARD_ENABLE_STUDIO=1 (set by the local demo stack), so the 512 MB Render service is unchanged.
The PDF export also needs reportlab (lab image only); without it /studio/export/pdf answers 503.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from typing import Any

import pandas as pd
from fastapi import APIRouter, File, Form, HTTPException, Response, UploadFile
from prometheus_client import CollectorRegistry, Counter
from starlette.concurrency import run_in_threadpool

from synthguard.serving.lab_routes import parse_upload, records
from synthguard.studio.assistant import answer as assistant_answer
from synthguard.studio.automl import train_compare
from synthguard.studio.exports import build_pdf, build_project_zip, pdf_available
from synthguard.studio.features import apply_features, suggest_features

ENDPOINTS = ("suggest", "apply", "train", "pdf", "project", "assistant")
STUDIO_PATHS = tuple(
    f"/studio/{p}"
    for p in (
        "features/suggest",
        "features/apply",
        "train",
        "export/pdf",
        "export/project",
        "assistant",
    )
)
TWO_PART_STUDIO = {"/studio/train"}


def studio_available() -> bool:
    """ML Studio is opt-in: AutoML is too heavy for the 512 MB Render instance."""
    return os.environ.get("SYNTHGUARD_ENABLE_STUDIO", "0").strip().lower() in {"1", "true", "yes"}


def _target(df: pd.DataFrame, target: str | None) -> str | None:
    t = target.strip() if target and target.strip() else None
    if t and t not in df.columns:
        raise HTTPException(422, "The selected target column is not in the table.")
    return t


def build_router(registry: CollectorRegistry) -> APIRouter:
    router = APIRouter(prefix="/studio", tags=["ml studio"])
    calls = Counter(
        "synthguard_studio_requests_total",
        "ML Studio requests by outcome",
        ["endpoint", "outcome"],
        registry=registry,
    )
    for e in ENDPOINTS:
        calls.labels(e, "ok")
        calls.labels(e, "error")

    def counted(endpoint: str, fn: Callable[[], Any]):
        try:
            result = fn()
        except HTTPException:
            calls.labels(endpoint, "error").inc()
            raise
        except ValueError as exc:
            calls.labels(endpoint, "error").inc()
            raise HTTPException(422, str(exc)) from exc
        calls.labels(endpoint, "ok").inc()
        return result

    @router.post("/features/suggest")
    async def features_suggest(
        file: UploadFile = File(...),  # noqa: B008
        target: str | None = Form(None),
    ):
        """Feature engineering ideas, drop list, encoding/scaling advice and split strategy."""
        raw = await file.read()

        def run():
            df = parse_upload(raw)
            return suggest_features(df, _target(df, target))

        return counted("suggest", run)

    @router.post("/features/apply")
    async def features_apply(
        file: UploadFile = File(...),  # noqa: B008
        ops: str = Form("[]"),
    ):
        """Apply accepted suggestions; returns the new CSV, a change log and 10 sample rows."""
        raw = await file.read()

        def run():
            df = parse_upload(raw)
            try:
                parsed = json.loads(ops)
            except json.JSONDecodeError as exc:
                raise HTTPException(422, "ops must be valid JSON.") from exc
            out, log = apply_features(df, parsed)
            return {
                "columns_before": int(df.shape[1]),
                "columns_after": int(out.shape[1]),
                "change_log": log,
                "sample_rows": records(out),
                "csv_content": out.to_csv(index=False),
            }

        return counted("apply", run)

    @router.post("/train")
    async def train(
        real: UploadFile = File(...),  # noqa: B008
        synthetic: UploadFile = File(...),  # noqa: B008
        target: str = Form(...),
        tune: bool = Form(False),
    ):
        """Train every model on real and on synthetic data, test both on a real hold-out."""
        real_raw, synth_raw = await real.read(), await synthetic.read()

        def run():
            r = parse_upload(real_raw)
            s = parse_upload(synth_raw)
            return train_compare(r, s, _target(r, target) or "", tune=tune)

        return await run_in_threadpool(counted, "train", run)

    @router.post("/export/pdf")
    async def export_pdf(payload: str = Form(...)):
        """Render a report payload (title, facts, tables, paragraphs) to PDF."""

        if not pdf_available():
            calls.labels("pdf", "error").inc()
            raise HTTPException(503, "PDF export is not available on this server.")

        def run():
            try:
                body = json.loads(payload)
            except json.JSONDecodeError as exc:
                raise HTTPException(422, "payload must be valid JSON.") from exc
            return build_pdf(body)

        data = counted("pdf", run)
        return Response(
            data,
            media_type="application/pdf",
            headers={"Content-Disposition": 'attachment; filename="synthguard_report.pdf"'},
        )

    @router.post("/export/project")
    async def export_project(
        synthetic: UploadFile = File(...),  # noqa: B008
        target: str = Form(...),
        model: str = Form("random_forest"),
        params: str = Form("{}"),
        result: str = Form("{}"),
    ):
        """Zip with the synthetic CSV, a model trained on it, scripts, notebook, requirements."""
        raw = await synthetic.read()

        def run():
            df = parse_upload(raw)
            try:
                p, res = json.loads(params), json.loads(result)
            except json.JSONDecodeError as exc:
                raise HTTPException(422, "params and result must be valid JSON.") from exc
            return build_project_zip(df, _target(df, target) or "", model, res or None, p or None)

        data = counted("project", run)
        return Response(
            data,
            media_type="application/zip",
            headers={"Content-Disposition": 'attachment; filename="synthguard_project.zip"'},
        )

    @router.post("/assistant")
    async def assistant(question: str = Form(...), context: str = Form("{}")):
        """Offline rule-based answer about data quality, privacy, models or errors."""

        def run():
            try:
                ctx = json.loads(context)
            except json.JSONDecodeError as exc:
                raise HTTPException(422, "context must be valid JSON.") from exc
            return assistant_answer(question, ctx if isinstance(ctx, dict) else {})

        return counted("assistant", run)

    return router
