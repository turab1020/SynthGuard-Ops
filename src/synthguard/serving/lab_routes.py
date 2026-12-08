"""Dataset Lab routes: POST /lab/profile, /lab/clean, /lab/recommend, /lab/generate,
/lab/fidelity, /lab/bundle and GET /lab/demo/{name}.

Uploads are parsed in memory and never written to disk, logs or metrics. Error messages say
what is wrong without echoing column names or values. The only metric is a request counter whose
labels are fixed strings (endpoint, outcome), never derived from the data.
"""

from __future__ import annotations

import io
import json
from collections.abc import Callable
from typing import Any

import pandas as pd
from fastapi import APIRouter, File, Form, HTTPException, Response, UploadFile
from prometheus_client import CollectorRegistry, Counter
from starlette.concurrency import run_in_threadpool

from synthguard.lab.cleaning import apply_cleaning, suggest_cleaning
from synthguard.lab.demo_data import DEMO_DATASETS
from synthguard.lab.fidelity import compare
from synthguard.lab.generate import run_generation
from synthguard.lab.health import health_score
from synthguard.lab.imbalance import class_balance
from synthguard.lab.pii import detect_pii
from synthguard.lab.presets import DEFAULT_PRESET, PRESETS, preset_table
from synthguard.lab.profile import profile_dataframe
from synthguard.lab.recommend import recommend_engine, sensitive_columns
from synthguard.lab.report import attach_outputs, build_bundle, sha256
from synthguard.lab.target import detect_leakage, suggest_targets
from synthguard.serving.custom_synth import MAX_COLS, MAX_ROWS, MAX_UPLOAD_BYTES, MIN_ROWS

SAMPLE_ROWS = 10
ENDPOINTS = ("profile", "clean", "demo", "recommend", "generate", "fidelity", "bundle")
BUNDLE_NAME = "synthguard_bundle.zip"


def parse_upload(raw: bytes) -> pd.DataFrame:
    """Bytes of an uploaded CSV -> DataFrame, with the same limits as /synthesize."""
    if not raw or not raw.strip():
        raise HTTPException(400, "Uploaded CSV file is empty.")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(422, f"Uploaded CSV exceeds the {MAX_UPLOAD_BYTES // 2**20} MB limit.")
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception as exc:  # parser messages can quote file content, so they are not echoed
        raise HTTPException(400, "Could not parse the file as CSV.") from exc
    n_rows, n_cols = df.shape
    if n_cols == 0:
        raise HTTPException(422, "CSV must contain at least 1 column.")
    if n_rows < MIN_ROWS or n_rows > MAX_ROWS:
        raise HTTPException(
            422, f"CSV has {n_rows} rows; between {MIN_ROWS} and {MAX_ROWS} rows are required."
        )
    if n_cols > MAX_COLS:
        raise HTTPException(422, f"CSV has {n_cols} columns; at most {MAX_COLS} are allowed.")
    df.columns = [str(c).strip() for c in df.columns]
    if any(not c for c in df.columns):
        raise HTTPException(422, "CSV contains an empty column name.")
    return df


def records(df: pd.DataFrame, n: int = SAMPLE_ROWS) -> list[dict[str, Any]]:
    """First n rows as JSON-safe records (NaN -> null)."""
    return json.loads(df.head(n).to_json(orient="records", date_format="iso"))


def analyse(df: pd.DataFrame, target: str | None) -> dict[str, Any]:
    """Profile, health, PII, target suggestions, imbalance, leakage and suggested fixes."""
    profile = profile_dataframe(df)
    pii = detect_pii(df)
    targets = suggest_targets(df, profile)
    source = "user" if target else "suggested" if targets else None
    chosen = target or (targets[0]["column"] if targets else None)
    return {
        "profile": profile,
        "health": health_score(profile),
        "pii": pii,
        "targets": targets,
        "target": chosen,
        "target_source": source,
        "imbalance": class_balance(df, chosen) if chosen else None,
        "leakage": detect_leakage(df, chosen) if chosen else [],
        "suggested_actions": suggest_cleaning(df, profile, pii),
    }


def _target_or_none(df: pd.DataFrame, target: str | None) -> str | None:
    chosen = target.strip() if target and target.strip() else None
    if chosen and chosen not in df.columns:
        raise HTTPException(422, "The selected target column is not in the table.")
    return chosen


def build_router(
    registry: CollectorRegistry, capabilities: Callable[[], dict[str, Any]]
) -> APIRouter:
    """Router for /lab/*, with its request counter registered on the service's registry.

    `capabilities` returns the service's /capabilities body (available engines)."""
    router = APIRouter(prefix="/lab", tags=["dataset lab"])
    calls = Counter(
        "synthguard_lab_requests_total",
        "Dataset Lab requests by outcome",
        ["endpoint", "outcome"],
        registry=registry,
    )
    for endpoint in ENDPOINTS:
        calls.labels(endpoint, "ok")
        calls.labels(endpoint, "error")

    def counted(endpoint: str, fn, *args):
        try:
            result = fn(*args)
        except HTTPException:
            calls.labels(endpoint, "error").inc()
            raise
        except ValueError as exc:  # lab functions phrase these without data values
            calls.labels(endpoint, "error").inc()
            raise HTTPException(422, str(exc)) from exc
        calls.labels(endpoint, "ok").inc()
        return result

    @router.post("/profile")
    async def lab_profile(
        file: UploadFile = File(...),  # noqa: B008
        target: str | None = Form(None),
    ):
        """Profile an uploaded CSV: column types and stats, health score with issues, PII
        findings, target suggestions, class balance, leakage and suggested cleaning actions."""
        raw = await file.read()

        def run() -> dict[str, Any]:
            df = parse_upload(raw)
            return analyse(df, _target_or_none(df, target))

        return counted("profile", run)

    @router.post("/clean")
    async def lab_clean(
        file: UploadFile = File(...),  # noqa: B008
        actions: str = Form("[]"),
        preview: bool = Form(True),
    ):
        """Apply cleaning actions. preview=true returns the change log and 10 sample rows;
        preview=false also returns the cleaned CSV. Health is scored before and after."""
        raw = await file.read()

        def run() -> dict[str, Any]:
            df = parse_upload(raw)
            try:
                parsed = json.loads(actions)
            except json.JSONDecodeError as exc:
                raise HTTPException(422, "actions must be valid JSON.") from exc
            cleaned, log = apply_cleaning(df, parsed)
            body: dict[str, Any] = {
                "preview": preview,
                "rows_before": int(len(df)),
                "rows_after": int(len(cleaned)),
                "columns_before": int(df.shape[1]),
                "columns_after": int(cleaned.shape[1]),
                "change_log": log,
                "sample_before": records(df),
                "sample_rows": records(cleaned),
                "health_before": health_score(profile_dataframe(df)),
                "health_after": health_score(profile_dataframe(cleaned)),
            }
            if not preview:
                body["csv_content"] = cleaned.to_csv(index=False)
            return body

        return counted("clean", run)

    @router.post("/recommend")
    async def lab_recommend(file: UploadFile = File(...)):  # noqa: B008
        """Engine recommendation with reasons for each Safer / Balanced / More accurate preset,
        plus the preset table (candidates, ε and gate thresholds)."""
        raw = await file.read()

        def run() -> dict[str, Any]:
            df = parse_upload(raw)
            profile = profile_dataframe(df)
            pii = detect_pii(df)
            caps = capabilities()
            return {
                "default_preset": DEFAULT_PRESET,
                "presets": preset_table(),
                "recommendations": {
                    name: recommend_engine(profile, caps, pii, name) for name in PRESETS
                },
                "sensitive_columns": sensitive_columns(profile, pii),
                "datetime_columns": profile["kinds"].get("datetime", 0),
            }

        return counted("recommend", run)

    @router.post("/generate")
    async def lab_generate(
        file: UploadFile = File(...),  # noqa: B008
        target: str | None = Form(None),
        preset: str = Form(DEFAULT_PRESET),
        n_rows: int | None = Form(None),
        balance: str | None = Form(None),
    ):
        """Generate 3 fixed-seed candidates for the preset, audit each against a real hold-out,
        apply the privacy and utility gates, rank only privacy-passing candidates and return
        the verdict (APPROVED / APPROVED_WITH_WARNINGS / REJECTED) with reasons and fixes.
        Also returns fidelity (binned, no rows), the plain-language explanation, provenance and
        the HTML report."""
        raw = await file.read()

        def run() -> dict[str, Any]:
            df = parse_upload(raw)
            result = run_generation(
                df,
                _target_or_none(df, target),
                capabilities(),
                preset_name=preset,
                n_rows=n_rows,
                balance=balance.strip() if balance and balance.strip() else None,
            )
            return attach_outputs(result, df, raw)

        return await run_in_threadpool(counted, "generate", run)

    @router.post("/fidelity")
    async def lab_fidelity(
        real: UploadFile = File(...),  # noqa: B008
        synthetic: UploadFile = File(...),  # noqa: B008
        target: str | None = Form(None),
    ):
        """Real-vs-synthetic fidelity: per-column KS / TVD with binned histograms, the
        correlation-difference matrix, class distribution and worst columns. No rows."""
        raw_real, raw_synth = await real.read(), await synthetic.read()

        def run() -> dict[str, Any]:
            df, synth = parse_upload(raw_real), parse_upload(raw_synth)
            if set(synth.columns) != set(df.columns):
                raise HTTPException(422, "The two tables must have the same columns.")
            return compare(df, synth, _target_or_none(df, target))

        return await run_in_threadpool(counted, "fidelity", run)

    @router.post("/bundle")
    async def lab_bundle(
        synthetic: UploadFile = File(...),  # noqa: B008
        report_html: str = Form(...),
        provenance: str = Form(...),
    ):
        """Zip (built in memory) with synthetic_data.csv, report.html and provenance.json.
        The synthetic file must match the output hash recorded in the provenance."""
        raw = await synthetic.read()

        def run() -> bytes:
            try:
                prov = json.loads(provenance)
            except json.JSONDecodeError as exc:
                raise HTTPException(422, "provenance must be valid JSON.") from exc
            expected = (prov.get("output") or {}).get("sha256") if isinstance(prov, dict) else None
            if not expected or sha256(raw) != expected:
                raise HTTPException(
                    422, "The synthetic file does not match the provenance output hash."
                )
            return build_bundle(raw.decode("utf-8"), report_html, prov)

        data = counted("bundle", run)
        return Response(
            data,
            media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="{BUNDLE_NAME}"'},
        )

    @router.get("/demo/{name}")
    def lab_demo(name: str):
        """A seeded, fully synthetic demo table as CSV text (generated in memory)."""

        def run() -> dict[str, Any]:
            if name not in DEMO_DATASETS:
                choices = list(DEMO_DATASETS)
                raise HTTPException(404, f"Unknown demo dataset. Choose from {choices}.")
            df = DEMO_DATASETS[name]()
            return {
                "name": name,
                "filename": f"{name}.csv",
                "rows": int(len(df)),
                "columns": int(df.shape[1]),
                "csv_content": df.to_csv(index=False),
            }

        return counted("demo", run)

    return router
