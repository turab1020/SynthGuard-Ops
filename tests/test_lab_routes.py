"""POST /lab/profile, POST /lab/clean, GET /lab/demo/{name}: in-memory only, no data in errors."""

import builtins
import io
import json
import logging
import os
import sys
import tempfile

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from synthguard.lab.demo_data import make_messy_customers
from synthguard.serving import app as service


@pytest.fixture
def client(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("SYNTHGUARD_REQUEST_LOG", raising=False)
    return TestClient(service.app)


def upload(df: pd.DataFrame, name: str = "data.csv") -> dict:
    return {"file": (name, df.to_csv(index=False).encode(), "text/csv")}


@pytest.fixture
def messy() -> pd.DataFrame:
    return make_messy_customers()


def test_profile_returns_every_section(client, messy):
    r = client.post("/lab/profile", files=upload(messy))
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"profile", "health", "pii", "targets", "target", "target_source",
                         "imbalance", "leakage", "suggested_actions"}  # fmt: skip
    assert body["profile"]["rows"] == 2000 and body["profile"]["columns"] == 15
    assert 0 <= body["health"]["score"] < 70
    assert body["target"] == "churned" and body["target_source"] == "suggested"
    assert {f["kind"] for f in body["pii"]} >= {"email", "phone"}


def test_profile_with_user_target(client):
    from synthguard.lab.demo_data import make_imbalanced_churn

    r = client.post("/lab/profile", files=upload(make_imbalanced_churn()), data={"target": "churn"})
    body = r.json()
    assert body["target_source"] == "user" and body["imbalance"]["imbalanced"] is True
    assert body["leakage"][0]["column"] == "exit_survey_completed"


def test_clean_preview_then_apply(client, messy):
    prof = client.post("/lab/profile", files=upload(messy)).json()
    actions = json.dumps([a for a in prof["suggested_actions"] if a["selected"]])
    preview = client.post("/lab/clean", files=upload(messy), data={"actions": actions}).json()
    assert preview["preview"] is True and "csv_content" not in preview
    assert len(preview["sample_rows"]) == 10 and len(preview["sample_before"]) == 10
    assert preview["rows_after"] == 1940 and preview["columns_after"] < 15
    assert preview["health_after"]["score"] > preview["health_before"]["score"]
    applied = client.post(
        "/lab/clean", files=upload(messy), data={"actions": actions, "preview": "false"}
    ).json()
    cleaned = pd.read_csv(io.StringIO(applied["csv_content"]))
    assert cleaned.shape == (1940, applied["columns_after"])
    assert "email" not in cleaned.columns and cleaned.duplicated().sum() == 0


@pytest.mark.parametrize(
    ("payload", "status", "needle"),
    [
        (b"", 400, "empty"),
        (b"a,b\n1,2\n", 422, "rows"),
        (("x," * 120 + "y\n" + "1," * 120 + "2\n") * 1, 422, "rows"),
    ],
)
def test_profile_rejects_bad_uploads(client, payload, status, needle):
    data = payload.encode() if isinstance(payload, str) else payload
    r = client.post("/lab/profile", files={"file": ("f.csv", data, "text/csv")})
    assert r.status_code == status and needle in r.json()["detail"]


def test_too_many_columns_and_bad_target(client):
    wide = pd.DataFrame(np.ones((25, 105)), columns=[f"c{i}" for i in range(105)])
    r = client.post("/lab/profile", files=upload(wide))
    assert r.status_code == 422 and "columns" in r.json()["detail"]
    small = pd.DataFrame({"secret_name": range(30), "v": range(30)})
    r = client.post("/lab/profile", files=upload(small), data={"target": "secret_target"})
    assert r.status_code == 422 and "secret" not in r.json()["detail"]


def test_clean_rejects_bad_actions_without_echoing_data(client, messy):
    bad = [
        ("not json", "valid JSON"),
        ('[{"type": "impute", "column": "secret_col", "strategy": "median"}]', "Action 1"),
        ('[{"type": "nuke"}]', "unknown type"),
    ]
    for actions, needle in bad:
        r = client.post("/lab/clean", files=upload(messy), data={"actions": actions})
        assert r.status_code == 422 and needle in r.json()["detail"]
        assert "secret" not in r.json()["detail"]


def test_unparseable_csv_message_does_not_quote_content(client):
    raw = b'a,b\n"unterminated secret_value\n' + b"1,2\n" * 30
    r = client.post("/lab/profile", files={"file": ("f.csv", raw, "text/csv")})
    assert r.status_code in (400, 422) and "secret" not in r.json()["detail"]


def test_oversized_upload_is_rejected_before_reading(client):
    big = b"a,b\n" + b"1,2\n" * (3 * 2**20)  # ~12 MB
    r = client.post("/lab/profile", files={"file": ("big.csv", big, "text/csv")})
    assert r.status_code == 413 and "10 MB" in r.json()["detail"]


def test_demo_endpoint_and_capabilities(client):
    caps = client.get("/capabilities").json()
    assert caps["lab"]["demo_datasets"] == ["messy_customers", "imbalanced_churn"]
    body = client.get("/lab/demo/messy_customers").json()
    assert body["rows"] == 2000 and body["csv_content"].startswith("customer_id,")
    assert client.get("/lab/demo/nope").status_code == 404


def test_metrics_labels_never_contain_dataset_names(client, messy):
    client.post("/lab/profile", files=upload(messy))
    text = client.get("/metrics").text
    assert 'synthguard_lab_requests_total{endpoint="profile",outcome="ok"}' in text
    for col in messy.columns:
        assert f'"{col}"' not in text


def test_lab_routes_log_nothing_about_the_data(client, messy, caplog):
    caplog.set_level(logging.DEBUG)
    prof = client.post("/lab/profile", files=upload(messy)).json()
    actions = json.dumps(prof["suggested_actions"])
    client.post("/lab/clean", files=upload(messy), data={"actions": actions, "preview": "false"})
    logged = caplog.text
    for col in messy.columns:
        assert col not in logged
    assert "@example.com" not in logged


def test_lab_routes_write_nothing_to_disk(client, monkeypatch):
    """A > 1 MB upload (Starlette's default spool limit) must stay in memory end to end."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(5000, 30)), columns=[f"c{i}" for i in range(30)])
    files = upload(df)
    assert len(files["file"][1]) > 2**20
    client.post("/lab/profile", files=files)  # warm up lazy imports before guarding

    real_open, real_os_open = builtins.open, os.open
    write_flags = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC
    writes: list[str] = []  # recorded, not raised: an exception inside the server would hang

    def guarded_open(file, mode="r", *args, **kwargs):
        if any(ch in mode for ch in "wax+"):
            writes.append(f"open({file!r}, {mode!r})")
        return real_open(file, mode, *args, **kwargs)

    def guarded_os_open(path, flags, *args, **kwargs):
        if flags & write_flags:
            writes.append(f"os.open({path!r})")
        return real_os_open(path, flags, *args, **kwargs)

    def recorded(name, fn):
        def wrapper(*args, **kwargs):
            writes.append(f"tempfile.{name}")
            return fn(*args, **kwargs)

        return wrapper

    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    monkeypatch.setattr(builtins, "open", guarded_open)
    monkeypatch.setattr(io, "open", guarded_open)
    monkeypatch.setattr(os, "open", guarded_os_open)
    for name in ("TemporaryFile", "NamedTemporaryFile", "mkstemp", "mkdtemp"):
        monkeypatch.setattr(tempfile, name, recorded(name, getattr(tempfile, name)))

    r = client.post("/lab/profile", files=files)
    assert r.status_code == 200
    r = client.post("/lab/clean", files=files, data={"actions": "[]", "preview": "false"})
    assert r.status_code == 200
    assert client.get("/lab/demo/imbalanced_churn").status_code == 200
    assert writes == []


# ------------------------------------------------------------------ M2: recommend and generate
def cleaned_messy(client, messy) -> pd.DataFrame:
    prof = client.post("/lab/profile", files=upload(messy)).json()
    actions = json.dumps([a for a in prof["suggested_actions"] if a["selected"]])
    body = client.post(
        "/lab/clean", files=upload(messy), data={"actions": actions, "preview": "false"}
    ).json()
    return pd.read_csv(io.StringIO(body["csv_content"]))


def test_capabilities_expose_gates_and_presets(client):
    lab = client.get("/capabilities").json()["lab"]
    assert lab["generate"] is True and lab["default_preset"] == "balanced"
    assert lab["gates"]["privacy"]["max_mia_auc"] == 0.60
    assert lab["gates"]["utility"]["min_utility_ratio"] == 0.85
    assert [p["label"] for p in lab["presets"]] == ["Safer", "Balanced", "More accurate"]
    assert lab["balance_methods"] == ["smote", "oversample"]


def test_recommend_returns_one_recommendation_per_preset(client, messy):
    body = client.post("/lab/recommend", files=upload(messy)).json()
    assert set(body["recommendations"]) == {"safer", "balanced", "accurate"}
    assert all(r["reasons"] for r in body["recommendations"].values())
    assert {"email", "phone"} <= set(body["sensitive_columns"])
    assert body["datetime_columns"] == 1


def test_generate_on_cleaned_messy_file_is_approved(client, messy):
    clean = cleaned_messy(client, messy)
    r = client.post(
        "/lab/generate", files=upload(clean), data={"target": "churned", "preset": "balanced"}
    )
    assert r.status_code == 200
    body = r.json()
    assert body["verdict"]["status"] in {"APPROVED", "APPROVED_WITH_WARNINGS"}
    assert len(body["candidates"]) == 3 and body["chosen"]
    chosen = next(c for c in body["candidates"] if c["id"] == body["chosen"])
    assert chosen["privacy_gate"]["passed"] and chosen["metrics"]["trtr"] >= 0.75
    out = pd.read_csv(io.StringIO(body["csv_content"]))
    assert list(out.columns) == list(clean.columns) and len(out) == len(clean)
    pd.to_datetime(out["signup_date"], format="%Y-%m-%d")  # dates come back as dates


def test_generate_rejects_raw_messy_file_and_names_columns_to_drop(client, messy):
    body = client.post("/lab/generate", files=upload(messy), data={"target": "churned"}).json()
    assert body["verdict"]["status"] == "REJECTED" and body["csv_content"] is None
    assert any("email" in fix for fix in body["verdict"]["fixes"])


def test_generate_errors_are_generic(client, messy):
    r = client.post("/lab/generate", files=upload(messy), data={"target": "secret_column"})
    assert r.status_code == 422 and "secret" not in r.text
    r = client.post("/lab/generate", files=upload(messy), data={"preset": "turbo"})
    assert r.status_code == 422 and "turbo" not in r.text


def test_generate_keeps_names_and_values_out_of_logs_and_metrics(client, messy, caplog):
    caplog.set_level(logging.DEBUG)
    clean = cleaned_messy(client, messy)
    client.post("/lab/generate", files=upload(clean), data={"target": "churned"})
    client.post("/lab/recommend", files=upload(messy))
    text = client.get("/metrics").text
    assert 'synthguard_lab_requests_total{endpoint="generate",outcome="ok"}' in text
    for col in messy.columns:
        assert col not in caplog.text
        assert f'"{col}"' not in text
    assert "@example.com" not in caplog.text
