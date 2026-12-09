"""HTTP client for the SynthGuard-Ops API, used by the Streamlit UI (ui/app.py).

Only needs `requests`: the form is built from the API's own OpenAPI schema, so the UI never
imports the model, pandera or the training code, and it always matches the deployed API.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass

import requests

DEFAULT_API = "https://synthguard-ops.onrender.com"
WAKE_TIMEOUT = 180  # seconds; a sleeping free Render instance takes about a minute to start
TIMEOUT = 30
SYNTH_TIMEOUT = 180
LAB_TIMEOUT = 60
STUDIO_TIMEOUT = 300  # AutoML trains several models twice


def api_url() -> str:
    return os.environ.get("SYNTHGUARD_API_URL", DEFAULT_API).rstrip("/")


@dataclass(frozen=True)
class FieldSpec:
    name: str
    label: str
    kind: str  # "category" or "int"
    options: tuple[str, ...] = ()
    minimum: int | None = None
    maximum: int | None = None
    default: str | int | None = None


def field_specs(openapi: dict) -> list[FieldSpec]:
    """One FieldSpec per /predict input, in the API's order, with the schema example as default."""
    schema = openapi["components"]["schemas"]["PersonFeatures"]
    example = (schema.get("examples") or [{}])[0]
    specs = []
    for name, prop in schema["properties"].items():
        label = prop.get("title", name)
        if "enum" in prop:
            options = tuple(prop["enum"])
            default = example.get(name, options[0])
            specs.append(FieldSpec(name, label, "category", options=options, default=default))
            continue
        lo = prop.get("minimum")
        if lo is None and "exclusiveMinimum" in prop:
            lo = prop["exclusiveMinimum"] + 1
        hi = prop.get("maximum")
        lo = None if lo is None else int(lo)
        hi = None if hi is None else int(hi)
        default = example.get(name, lo if lo is not None else 0)
        specs.append(FieldSpec(name, label, "int", minimum=lo, maximum=hi, default=int(default)))
    return specs


def contribution_rows(explanation: dict) -> list[dict]:
    """SHAP bars for the chart: the top features plus one bar for all other features."""
    rows = [
        {
            "feature": f"{c['feature']} = {c['value']}",
            "contribution": float(c["contribution"]),
            "direction": "towards >50K" if c["contribution"] >= 0 else "towards <=50K",
        }
        for c in explanation["top_features"]
    ]
    other = float(explanation.get("other_features", 0.0))
    if other:
        direction = "towards >50K" if other >= 0 else "towards <=50K"
        rows.append(
            {"feature": "all other features", "contribution": other, "direction": direction}
        )
    return rows


class Api:
    def __init__(self, base: str | None = None, session: requests.Session | None = None):
        self.base = (base or api_url()).rstrip("/")
        self.http = session or requests.Session()

    def _get(self, path: str, timeout: float = TIMEOUT, **params) -> dict:
        r = self.http.get(f"{self.base}{path}", params=params or None, timeout=timeout)
        r.raise_for_status()
        return r.json()

    def _with_wake_retry(self, fn, timeout: float = WAKE_TIMEOUT, pause: float = 5.0):
        """Retry transient network or 502/503 cold-start errors while a Render instance wakes."""
        deadline = time.monotonic() + timeout
        while True:
            try:
                return fn()
            except requests.HTTPError as exc:
                code = exc.response.status_code if exc.response is not None else 500
                if code < 500 or time.monotonic() + pause > deadline:
                    raise
                time.sleep(pause)
            except requests.RequestException:
                if time.monotonic() + pause > deadline:
                    raise
                time.sleep(pause)

    def wake(self, timeout: float = WAKE_TIMEOUT, pause: float = 5.0) -> dict:
        """GET /health until it answers (a sleeping Render instance needs time to start)."""
        return self._with_wake_retry(
            lambda: self._get("/health", timeout=min(60, timeout)), timeout=timeout, pause=pause
        )

    def info(self) -> dict:
        return self._get("/")

    def openapi(self) -> dict:
        return self._get("/openapi.json")

    def predict(self, features: dict, top_k: int = 5) -> dict:
        r = self.http.post(f"{self.base}/predict", params={"top_k": top_k}, json=features,
                           timeout=TIMEOUT)  # fmt: skip
        if r.status_code == 422:
            raise ValueError(_validation_message(r.json()))
        r.raise_for_status()
        return r.json()

    def _post_json(self, path: str, body: dict, **params) -> dict:
        """POST JSON; 4xx errors become ValueError with the API's message."""
        r = self.http.post(f"{self.base}{path}", params=params or None, json=body, timeout=TIMEOUT)
        if 400 <= r.status_code < 500:
            try:
                raise ValueError(_validation_message(r.json()))
            except requests.JSONDecodeError:
                raise ValueError(f"HTTP {r.status_code}") from None
        r.raise_for_status()
        return r.json()

    def what_if(self, person: dict, changes: dict, top_k: int = 5) -> dict:
        """POST /predict/what-if: base vs changed prediction, delta and SHAP moves."""
        return self._post_json(
            "/predict/what-if", {"person": person, "changes": changes}, top_k=top_k
        )

    def counterfactual(self, person: dict) -> dict:
        """POST /predict/counterfactual: smallest 1-2 feature changes that flip the class."""
        return self._post_json("/predict/counterfactual", person)

    def predict_batch(self, file_bytes: bytes, output: str = "json") -> dict | str:
        """POST /predict/batch: JSON body, or the CSV text when output="csv"."""
        r = self.http.post(
            f"{self.base}/predict/batch",
            files={"file": ("batch.csv", file_bytes, "text/csv")},
            data={"output": output},
            timeout=TIMEOUT,
        )
        if 400 <= r.status_code < 500:
            try:
                raise ValueError(_validation_message(r.json()))
            except requests.JSONDecodeError:
                raise ValueError(f"HTTP {r.status_code}") from None
        r.raise_for_status()
        return r.text if output == "csv" else r.json()

    def freshness(self) -> dict:
        """GET /model/freshness: model version, data, commits and age."""
        return self._get("/model/freshness")

    def generate(self, n: int = 10) -> dict:
        return self._get("/generate", timeout=120, n=n)

    def get_capabilities(self, timeout: float = WAKE_TIMEOUT, pause: float = 5.0) -> dict:
        """GET /capabilities with cold-start retry handling."""
        return self._with_wake_retry(
            lambda: self._get("/capabilities", timeout=min(60, timeout)),
            timeout=timeout,
            pause=pause,
        )

    def get_model_audit(self, timeout: float = WAKE_TIMEOUT, pause: float = 5.0) -> dict:
        """GET /model/audit returning live fairness & bias gate metrics and profile metadata."""
        return self._with_wake_retry(
            lambda: self._get("/model/audit", timeout=min(60, timeout)),
            timeout=timeout,
            pause=pause,
        )

    def get_monitoring_history(
        self, limit: int = 30, timeout: float = WAKE_TIMEOUT, pause: float = 5.0
    ) -> dict:
        """GET /monitoring/history returning drift timeline, leaderboard & lifecycle events."""
        return self._with_wake_retry(
            lambda: self._get("/monitoring/history", timeout=min(60, timeout), limit=limit),
            timeout=timeout,
            pause=pause,
        )

    def synthesize_csv(
        self,
        file_bytes: bytes,
        filename: str = "dataset.csv",
        n_rows: int = 500,
        engine: str = "copula",
        epsilon: float = 3.0,
        target_col: str | None = None,
        timeout: float = WAKE_TIMEOUT,
        pause: float = 5.0,
    ) -> dict:
        """POST /synthesize with multipart CSV upload, optional DP epsilon & target_col."""
        form_data: dict[str, str] = {
            "n_rows": str(int(n_rows)),
            "engine": engine,
            "epsilon": str(float(epsilon)),
        }
        if target_col and target_col.strip():
            form_data["target_col"] = target_col.strip()

        def _post() -> dict:
            r = self.http.post(
                f"{self.base}/synthesize",
                files={"file": (filename, file_bytes, "text/csv")},
                data=form_data,
                timeout=max(SYNTH_TIMEOUT, min(SYNTH_TIMEOUT, timeout)),
            )
            if r.status_code in (400, 422):
                raise ValueError(_validation_message(r.json()))
            r.raise_for_status()
            return r.json()

        return self._with_wake_retry(_post, timeout=timeout, pause=pause)

    def _post_csv(self, path: str, file_bytes: bytes, filename: str, data: dict) -> dict:
        """POST a CSV as multipart; 4xx errors become ValueError with the API's message."""
        files = {"file": (filename, file_bytes, "text/csv")}
        return self._post_lab(path, files, data).json()

    def lab_profile(
        self, file_bytes: bytes, filename: str = "dataset.csv", target: str | None = None
    ) -> dict:
        """POST /lab/profile: profile, health, PII, targets, imbalance, leakage, fixes."""
        data = {"target": target} if target else {}
        return self._post_csv("/lab/profile", file_bytes, filename, data)

    def lab_clean(
        self,
        file_bytes: bytes,
        actions: list[dict],
        filename: str = "dataset.csv",
        preview: bool = True,
    ) -> dict:
        """POST /lab/clean: change log + samples; with preview=False also the cleaned CSV."""
        data = {"actions": json.dumps(actions), "preview": "true" if preview else "false"}
        return self._post_csv("/lab/clean", file_bytes, filename, data)

    def lab_recommend(self, file_bytes: bytes, filename: str = "dataset.csv") -> dict:
        """POST /lab/recommend: preset table and an engine recommendation per preset."""
        return self._post_csv("/lab/recommend", file_bytes, filename, {})

    def lab_generate(
        self,
        file_bytes: bytes,
        filename: str = "dataset.csv",
        target: str | None = None,
        preset: str = "balanced",
        n_rows: int | None = None,
        balance: str | None = None,
    ) -> dict:
        """POST /lab/generate: candidates, gates, chosen candidate and verdict."""
        data: dict = {"preset": preset}
        if target:
            data["target"] = target
        if n_rows:
            data["n_rows"] = str(int(n_rows))
        if balance:
            data["balance"] = balance
        return self._post_csv("/lab/generate", file_bytes, filename, data)

    def _post_lab(self, path: str, files: dict, data: dict) -> requests.Response:
        """POST multipart to a lab route; 4xx errors become ValueError with the API's message."""
        r = self.http.post(f"{self.base}{path}", files=files, data=data, timeout=LAB_TIMEOUT)
        if 400 <= r.status_code < 500:
            try:
                raise ValueError(_validation_message(r.json()))
            except requests.JSONDecodeError:
                raise ValueError(f"HTTP {r.status_code}") from None
        r.raise_for_status()
        return r

    def lab_fidelity(
        self, real_bytes: bytes, synthetic_bytes: bytes, target: str | None = None
    ) -> dict:
        """POST /lab/fidelity: per-column KS / TVD with binned histograms, correlation
        difference, class distribution and worst columns (no rows)."""
        files = {
            "real": ("real.csv", real_bytes, "text/csv"),
            "synthetic": ("synthetic.csv", synthetic_bytes, "text/csv"),
        }
        return self._post_lab("/lab/fidelity", files, {"target": target} if target else {}).json()

    def lab_bundle(self, csv_content: str, report_html: str, provenance: dict) -> bytes:
        """POST /lab/bundle: zip bytes with synthetic_data.csv, report.html, provenance.json."""
        files = {"synthetic": ("synthetic_data.csv", csv_content.encode(), "text/csv")}
        data = {"report_html": report_html, "provenance": json.dumps(provenance)}
        return self._post_lab("/lab/bundle", files, data).content

    def lab_demo(self, name: str) -> dict:
        """GET /lab/demo/{name}: a seeded synthetic demo table as CSV text."""
        return self._get(f"/lab/demo/{name}", timeout=LAB_TIMEOUT)

    # ------------------------------------------------------------------ ML Studio
    def _post_studio(self, path: str, files: dict, data: dict) -> requests.Response:
        r = self.http.post(f"{self.base}{path}", files=files, data=data, timeout=STUDIO_TIMEOUT)
        if 400 <= r.status_code < 500:
            try:
                raise ValueError(_validation_message(r.json()))
            except requests.JSONDecodeError:
                raise ValueError(f"HTTP {r.status_code}") from None
        r.raise_for_status()
        return r

    def studio_suggest(
        self, file_bytes: bytes, target: str | None = None, filename: str = "dataset.csv"
    ) -> dict:
        """POST /studio/features/suggest."""
        files = {"file": (filename, file_bytes, "text/csv")}
        return self._post_studio(
            "/studio/features/suggest", files, {"target": target} if target else {}
        ).json()

    def studio_apply(
        self, file_bytes: bytes, ops: list[dict], filename: str = "dataset.csv"
    ) -> dict:
        """POST /studio/features/apply: new CSV, change log, sample rows."""
        files = {"file": (filename, file_bytes, "text/csv")}
        return self._post_studio("/studio/features/apply", files, {"ops": json.dumps(ops)}).json()

    def studio_train(
        self, real_bytes: bytes, synthetic_bytes: bytes, target: str, tune: bool = False
    ) -> dict:
        """POST /studio/train: real-vs-synthetic AutoML comparison."""
        files = {
            "real": ("real.csv", real_bytes, "text/csv"),
            "synthetic": ("synthetic.csv", synthetic_bytes, "text/csv"),
        }
        data = {"target": target, "tune": "true" if tune else "false"}
        return self._post_studio("/studio/train", files, data).json()

    def studio_assistant(self, question: str, context: dict) -> dict:
        """POST /studio/assistant: offline rule-based answer + suggested questions."""
        data = {"question": question, "context": json.dumps(context)}
        return self._post_studio("/studio/assistant", {}, data).json()

    def studio_pdf(self, payload: dict) -> bytes:
        """POST /studio/export/pdf: PDF bytes for a report payload."""
        return self._post_studio("/studio/export/pdf", {}, {"payload": json.dumps(payload)}).content

    def studio_project(
        self, synthetic_bytes: bytes, target: str, model: str, params: dict, result: dict
    ) -> bytes:
        """POST /studio/export/project: zip with scripts, notebook and a trained model."""
        files = {"synthetic": ("synthetic.csv", synthetic_bytes, "text/csv")}
        data = {
            "target": target,
            "model": model,
            "params": json.dumps(params or {}),
            "result": json.dumps(result or {}),
        }
        return self._post_studio("/studio/export/project", files, data).content


def _validation_message(body: dict) -> str:
    detail = body.get("detail")
    if not isinstance(detail, list):
        return str(detail)
    parts = []
    for d in detail:
        where = ".".join(str(p) for p in d.get("loc", []) if p != "body")
        parts.append(f"{where}: {d.get('msg')}")
    return "; ".join(parts)
