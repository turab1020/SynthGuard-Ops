"""M3: fidelity JSON, rule-based explainer, report, provenance, bundle and their routes."""

from __future__ import annotations

import builtins
import io
import json
import logging
import os
import sys
import tempfile
import zipfile
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from synthguard.lab import explain, fidelity, report
from synthguard.lab.demo_data import make_messy_customers
from synthguard.lab.generate import run_generation
from synthguard.serving import app as service

CAPS = {"engines": ["copula", "dp_copula"]}
FIXED = datetime(2026, 12, 9, 12, 0, tzinfo=UTC)


def churn_frame(n: int = 400, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    tenure = rng.integers(1, 72, n)
    plan = rng.choice(["Basic", "Plus", "Pro"], n)
    tickets = rng.poisson(1.5, n)
    logit = -0.5 + 0.9 * tickets - 0.06 * tenure + 0.8 * (plan == "Basic")
    churn = np.where(rng.random(n) < 1 / (1 + np.exp(-logit)), "Yes", "No")
    signup = pd.Timestamp("2025-06-30") - pd.to_timedelta(tenure * 30, unit="D")
    return pd.DataFrame(
        {
            "signup_date": signup.strftime("%Y-%m-%d"),
            "tenure": tenure,
            "plan": plan,
            "spend": np.round(rng.normal(50, 10, n), 2),
            "tickets": tickets,
            "churn": churn,
        }
    )


def wide_frame(n: int = 5000, cols: int = 20, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    data = {}
    for i in range(cols):
        if i % 4 == 3:
            data[f"cat_{i}"] = rng.choice([f"level_{k}" for k in range(30)], n)
        else:
            data[f"num_{i}"] = rng.normal(i, 1 + i, n).round(3)
    data["label"] = rng.choice(["a", "b"], n)
    return pd.DataFrame(data)


def generated(df: pd.DataFrame, target: str | None = "churn", **kw) -> dict:
    result = run_generation(df, target, CAPS, "balanced", **kw)
    raw = df.to_csv(index=False).encode()
    return report.attach_outputs(result, df, raw, created=FIXED)


@pytest.fixture(scope="module")
def approved() -> tuple[pd.DataFrame, dict]:
    df = churn_frame()
    return df, generated(df)


@pytest.fixture
def client(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("SYNTHGUARD_REQUEST_LOG", raising=False)
    return TestClient(service.app)


def upload(df: pd.DataFrame, field: str = "file", name: str = "data.csv") -> dict:
    return {field: (name, df.to_csv(index=False).encode(), "text/csv")}


def cleaned_messy(client) -> pd.DataFrame:
    messy = make_messy_customers()
    prof = client.post("/lab/profile", files=upload(messy)).json()
    actions = json.dumps([a for a in prof["suggested_actions"] if a["selected"]])
    body = client.post(
        "/lab/clean", files=upload(messy), data={"actions": actions, "preview": "false"}
    ).json()
    return pd.read_csv(io.StringIO(body["csv_content"]))


# ------------------------------------------------------------------ fidelity
def test_column_fidelity_identical_columns_score_one():
    df = churn_frame()
    num = fidelity.column_fidelity(df["spend"], df["spend"], "numeric")
    cat = fidelity.column_fidelity(df["plan"], df["plan"], "categorical")
    date = fidelity.column_fidelity(df["signup_date"], df["signup_date"], "datetime")
    assert num["metric"] == "ks" and num["similarity"] == 1.0
    assert cat["metric"] == "tvd" and cat["similarity"] == 1.0
    assert date["metric"] == "ks" and date["similarity"] == 1.0
    assert date["histogram"]["labels"][1].count("-") >= 4  # dates shown as YYYY-MM-DD


def test_column_fidelity_detects_shift_and_missing():
    rng = np.random.default_rng(1)
    real = pd.Series(rng.normal(0, 1, 1000), name="x")
    synth = pd.Series(np.r_[rng.normal(1.5, 1, 900), [np.nan] * 100], name="x")
    out = fidelity.column_fidelity(real, synth, "numeric")
    assert out["similarity"] < 0.6
    assert out["missing_real"] == 0.0 and out["missing_synthetic"] == 0.1
    assert len(out["histogram"]["labels"]) == fidelity.BINS + 2
    assert abs(sum(out["histogram"]["real"]) - 1) < 1e-3


def test_numeric_histogram_hides_extremes():
    real = pd.Series(np.r_[np.arange(1000) / 10, [987654.321]], name="income")
    out = fidelity.column_fidelity(real, real, "numeric")
    text = json.dumps(out)
    assert "987654" not in text and "9.88e+05" not in text and "988k" not in text
    assert out["histogram"]["labels"][-1].startswith("≥")


def test_rare_categories_are_merged_and_never_named():
    real = pd.Series(["common"] * 50 + ["also_common"] * 30 + ["Jane Rare"] * 2, name="c")
    synth = pd.Series(["common"] * 60 + ["also_common"] * 20 + ["Jane Rare"] * 2, name="c")
    out = fidelity.column_fidelity(real, synth, "categorical")
    labels = out["histogram"]["labels"]
    assert "Jane Rare" not in json.dumps(out)
    assert labels[-1] == fidelity.RARE_LABEL and "common" in labels


def test_correlation_difference_and_worst_pair():
    rng = np.random.default_rng(0)
    a = rng.normal(size=500)
    real = pd.DataFrame({"a": a, "b": a + rng.normal(0, 0.1, 500), "c": rng.normal(size=500)})
    synth = real.copy()
    synth["b"] = rng.normal(size=500)  # break the a-b link
    kinds = {"a": "numeric", "b": "numeric", "c": "numeric"}
    corr = fidelity.correlation_difference(real, synth, kinds)
    assert set(corr["worst_pair"]) == {"a", "b"}
    assert corr["max_abs_difference"] > 0.8
    assert np.allclose(np.diag(corr["difference"]), 0)
    assert fidelity.correlation_difference(real[["a"]], synth[["a"]], {"a": "numeric"}) is None


def test_compare_summary_class_distribution_and_skips_identifiers():
    df = churn_frame()
    df.insert(0, "user_id", [f"U{i:05d}" for i in range(len(df))])
    out = fidelity.compare(df, df, "churn")
    s = out["summary"]
    assert s["overall"] == 1.0 and s["columns_skipped"] == 1
    assert "user_id" not in json.dumps(out) and "U00001" not in json.dumps(out)
    assert out["class_distribution"]["target"] == "churn"
    assert out["class_distribution"]["max_share_difference"] == 0.0
    assert len(out["worst_columns"]) == fidelity.WORST_COLUMNS


def test_fidelity_json_stays_small_for_5000_by_20():
    df = wide_frame()
    synth = wide_frame(seed=1)
    out = fidelity.compare(df, synth, "label")
    size = len(json.dumps(out))
    assert size < 40_000, size
    assert out["summary"]["columns_compared"] == 21


# ------------------------------------------------------------------ explainer
def _check(key: str, value, threshold, passed=False, applicable=True, note=None) -> dict:
    out = {"check": key, "label": key, "value": value, "threshold": threshold,
           "rule": "≤", "passed": passed, "applicable": applicable}  # fmt: skip
    if note:
        out["note"] = note
    return out


@pytest.mark.parametrize("key", sorted(explain.FAILURES))
def test_explainer_covers_every_failure_path(key):
    values = {"epsilon_range": (20.0, [0.1, 10.0]), "max_identifier_columns": (2, 0)}
    value, threshold = values.get(key, (0.99, 0.5))
    [text] = explain.explain_check(_check(key, value, threshold))
    assert "Why it matters:" in text and "Try next:" in text
    assert "{" not in text  # every placeholder filled


def test_every_gate_check_has_an_explanation():
    from synthguard.lab.gates import THRESHOLDS

    keys = set(THRESHOLDS["privacy"]) | set(THRESHOLDS["utility"]) - {"min_trtr"}
    assert keys <= set(explain.FAILURES)


def test_fmt_value_units():
    assert explain.fmt_value("epsilon_range", 3.0) == "3"
    assert explain.fmt_value("epsilon_range", [0.1, 10.0]) == "0.1–10"
    assert explain.fmt_value("max_exact_match_rate", 0.01) == "1.0%"
    assert explain.fmt_value("min_dcr_ratio", 1.4) == "1.40"
    assert explain.fmt_value("max_mia_auc", None) == "—"


def test_explainer_not_applicable_and_passed_paths():
    assert explain.explain_check(_check("max_mia_auc", 0.5, 0.6, passed=True)) == []
    na = _check("min_utility_ratio", None, 0.85, applicable=False, note="no target selected")
    assert "No target was selected" in explain.explain_check(na)[0]
    other = _check("epsilon_range", None, [0.1, 10], applicable=False, note="not a DP engine")
    assert explain.explain_check(other) == ["epsilon_range was not judged: not a DP engine."]
    assert explain.explain_check(_check("x", 1, 1, applicable=False)) == []


def test_explain_results_privacy_failure_says_nothing_is_released():
    gates = {
        "privacy_gate": {"passed": False, "checks": [_check("max_mia_auc", 0.8, 0.6)]},
        "utility_gate": {"passed": True, "checks": []},
    }
    out = explain.explain_results({"utility_ratio": 0.9, "tstr": 0.7, "trtr": 0.78}, gates, None)
    assert out[0].startswith("Membership inference")
    assert out[-1].startswith("Because privacy failed")


def test_explain_results_mentions_fidelity_problems():
    fid = {
        "worst_columns": [{"column": "spend", "metric": "ks", "similarity": 0.5}],
        "correlation": {
            "mean_abs_difference": 0.2,
            "max_abs_difference": 0.6,
            "worst_pair": ["a", "b"],
        },  # fmt: skip
        "class_distribution": {"target": "churn", "max_share_difference": 0.12},
    }
    gates = {"privacy_gate": {"passed": True, "checks": []},
             "utility_gate": {"passed": True, "checks": []}}  # fmt: skip
    out = explain.explain_results(None, gates, fid)
    assert out[0].startswith("Privacy gate passed")
    joined = " ".join(out)
    assert "'spend' (50%)" in joined and "'a' and 'b'" in joined and "'churn'" in joined


def test_attach_outputs_explains_rejected_runs():
    df = churn_frame()
    df.insert(0, "email", [f"person{i}@example.com" for i in range(len(df))])
    out = generated(df)
    assert out["verdict"]["status"] == "REJECTED" and out["fidelity"] is None
    assert any("identifiers" in x for x in out["explanation"])
    assert out["explanation"][-1].startswith("Because privacy failed")
    assert out["provenance"]["output"] == {"sha256": None, "rows": 0, "released": False}
    assert "@example.com" not in out["report_html"]
    assert "REJECTED" in out["report_html"] and "nothing to compare" not in out["report_html"]


# ------------------------------------------------------------------ provenance and report
def test_provenance_hashes_are_stable_for_same_input_and_seed(approved):
    df, first = approved
    second = generated(df)
    p1, p2 = first["provenance"], second["provenance"]
    assert p1["input"]["sha256"] == p2["input"]["sha256"]
    assert p1["output"]["sha256"] == p2["output"]["sha256"] is not None
    assert p1 == p2  # same created time, so the whole document is identical
    assert p1["output"]["sha256"] == report.sha256(first["csv_content"])
    other = generated(churn_frame(seed=5))
    assert other["provenance"]["input"]["sha256"] != p1["input"]["sha256"]


def test_provenance_records_parameters_and_no_values(approved, monkeypatch):
    df, out = approved
    p = out["provenance"]
    assert p["schema"] == report.SCHEMA and p["created_utc"] == "2026-12-09T12:00:00Z"
    gen = p["generation"]
    assert gen["engine"] in {"copula", "dp_copula"} and gen["seed"] is not None
    assert gen["split_seed"] == 0 and gen["holdout_share"] == 0.3
    assert p["verdict"] == out["verdict"]["status"]
    assert p["gates"]["privacy"]["passed"] is True
    assert {"python", "pandas", "numpy", "scikit-learn"} <= set(p["libraries"])
    text = json.dumps(p)
    for value in ("Basic", "Plus", "2025-", "Yes"):
        assert value not in text
    monkeypatch.setenv("GIT_COMMIT", "abc123")
    monkeypatch.delenv("RENDER_GIT_COMMIT", raising=False)
    assert report.git_commit() == "abc123"


def test_report_has_verdict_first_gates_limits_and_print_css(approved):
    _, out = approved
    html = out["report_html"]
    order = [html.index(x) for x in ("class=\"verdict", "<h2>Gates", "<h2>Fidelity",
                                     "<h2>Utility", "<h2>Limits", "<h2>Provenance")]  # fmt: skip
    assert order == sorted(order)
    assert "Synthetic data reduces but does not remove privacy risk." in html
    assert "@media print" in html and "@page" in html
    assert out["provenance"]["input"]["sha256"] in html
    assert "TSTR" in html and "<script" not in html


def test_report_contains_no_raw_values_or_rows(client):
    clean = cleaned_messy(client)
    raw = clean.to_csv(index=False).encode()
    out = report.attach_outputs(
        run_generation(clean, "churned", CAPS, "balanced"), clean, raw, created=FIXED
    )
    html = out["report_html"]
    synth = pd.read_csv(io.StringIO(out["csv_content"]))
    for frame in (clean, synth):
        for col in frame.select_dtypes(exclude="number").columns:
            for v in frame[col].dropna().astype(str).unique():
                if len(v) > 3 and v not in frame.columns:
                    assert v not in html, "a category or date value leaked into the report"
        for row in frame.head(20).itertuples(index=False):
            assert ",".join(map(str, row)) not in html
    assert "@" not in html.split("<style>")[1].split("</style>")[1].replace("@media", "")


# ------------------------------------------------------------------ bundle
def test_bundle_contents_and_filenames(approved):
    _, out = approved
    data = report.build_bundle(out["csv_content"], out["report_html"], out["provenance"])
    zf = zipfile.ZipFile(io.BytesIO(data))
    assert zf.namelist() == list(report.BUNDLE_FILES)
    assert zf.read("synthetic_data.csv").decode() == out["csv_content"]
    assert zf.read("report.html").decode() == out["report_html"]
    assert json.loads(zf.read("provenance.json")) == out["provenance"]
    again = report.build_bundle(out["csv_content"], out["report_html"], out["provenance"])
    assert data == again  # fixed timestamps: same inputs, same bytes


def test_bundle_route_returns_zip_and_checks_hash(client, approved):
    _, out = approved
    form = {"report_html": out["report_html"], "provenance": json.dumps(out["provenance"])}
    files = {"synthetic": ("s.csv", out["csv_content"].encode(), "text/csv")}
    r = client.post("/lab/bundle", files=files, data=form)
    assert r.status_code == 200 and r.headers["content-type"] == "application/zip"
    assert 'filename="synthguard_bundle.zip"' in r.headers["content-disposition"]
    assert zipfile.ZipFile(io.BytesIO(r.content)).namelist() == list(report.BUNDLE_FILES)
    tampered = {"synthetic": ("s.csv", out["csv_content"].encode() + b"x,y\n", "text/csv")}
    r = client.post("/lab/bundle", files=tampered, data=form)
    assert r.status_code == 422 and "hash" in r.text
    r = client.post("/lab/bundle", files=files, data={**form, "provenance": "{oops"})
    assert r.status_code == 422


def test_fidelity_route_matches_library_and_validates(client):
    df = churn_frame()
    synth = churn_frame(seed=3)
    files = {**upload(df, "real"), **upload(synth, "synthetic")}
    r = client.post("/lab/fidelity", files=files, data={"target": "churn"})
    assert r.status_code == 200
    assert r.json()["summary"] == fidelity.compare(df, synth, "churn")["summary"]
    bad = {**upload(df, "real"), **upload(synth.drop(columns="plan"), "synthetic")}
    r = client.post("/lab/fidelity", files=bad)
    assert r.status_code == 422 and "plan" not in r.text
    r = client.post("/lab/fidelity", files=files, data={"target": "secret_col"})
    assert r.status_code == 422 and "secret" not in r.text


def test_generate_route_returns_report_fields(client):
    df = churn_frame()
    body = client.post("/lab/generate", files=upload(df), data={"target": "churn"}).json()
    assert {"fidelity", "explanation", "provenance", "report_html"} <= set(body)
    assert body["provenance"]["input"]["sha256"] == report.sha256(df.to_csv(index=False))
    caps = client.get("/capabilities").json()["lab"]
    assert caps["fidelity"] and caps["report"] and caps["bundle"]


def test_new_routes_keep_names_and_values_out_of_logs_and_metrics(client, caplog):
    caplog.set_level(logging.DEBUG)
    clean = cleaned_messy(client)
    body = client.post("/lab/generate", files=upload(clean), data={"target": "churned"}).json()
    synth = pd.read_csv(io.StringIO(body["csv_content"]))
    files = {**upload(clean, "real"), **upload(synth, "synthetic")}
    assert client.post("/lab/fidelity", files=files, data={"target": "churned"}).status_code == 200
    form = {"report_html": body["report_html"], "provenance": json.dumps(body["provenance"])}
    bundle = {"synthetic": ("s.csv", body["csv_content"].encode(), "text/csv")}
    assert client.post("/lab/bundle", files=bundle, data=form).status_code == 200
    text = client.get("/metrics").text
    for endpoint in ("fidelity", "bundle"):
        assert f'synthguard_lab_requests_total{{endpoint="{endpoint}",outcome="ok"}}' in text
    for col in clean.columns:
        assert col not in caplog.text
        assert f'"{col}"' not in text
    assert "@example.com" not in caplog.text


def test_generate_fidelity_and_bundle_write_nothing_to_disk(client, monkeypatch):
    df = churn_frame()
    warm = client.post("/lab/generate", files=upload(df), data={"target": "churn"}).json()
    synth = pd.read_csv(io.StringIO(warm["csv_content"]))
    client.post("/lab/fidelity", files={**upload(df, "real"), **upload(synth, "synthetic")})

    real_open, real_os_open = builtins.open, os.open
    write_flags = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC
    writes: list[str] = []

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

    body = client.post("/lab/generate", files=upload(df), data={"target": "churn"}).json()
    files = {**upload(df, "real"), **upload(synth, "synthetic")}
    assert client.post("/lab/fidelity", files=files).status_code == 200
    form = {"report_html": body["report_html"], "provenance": json.dumps(body["provenance"])}
    bundle = {"synthetic": ("s.csv", body["csv_content"].encode(), "text/csv")}
    assert client.post("/lab/bundle", files=bundle, data=form).status_code == 200
    assert writes == []
