"""Dataset Lab pure functions on small synthetic frames."""

import json

import numpy as np
import pandas as pd
import pytest

from synthguard.lab import cleaning, demo_data, health, imbalance, pii, profile, target


def messy_frame(n: int = 200, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "row_id": np.arange(1, n + 1),
            "ref": [f"R{i:05d}" for i in range(n)],
            "country": "PK",
            "age": rng.integers(20, 60, n).astype(float),
            "income": np.round(rng.lognormal(10, 0.3, n), 2),
            "city": rng.choice(["Lahore", "Karachi", "Multan"], n).astype(object),
            "active": rng.choice(["Yes", "No"], n),
            "joined": pd.date_range("2022-01-01", periods=n, freq="D").strftime("%Y-%m-%d"),
            "label": rng.choice(["a", "b"], n),
        }
    )
    df.loc[:9, "age"] = np.nan
    df.loc[10:12, "age"] = [400.0, 500.0, 600.0]
    df.loc[20:29, "city"] = ["lahore", " Lahore "] * 5
    df.loc[30:33, "city"] = np.nan
    return pd.concat([df, df.iloc[:5]], ignore_index=True)


# ------------------------------------------------------------------ profile
def test_profile_detects_kinds_and_counts():
    df = messy_frame()
    p = profile.profile_dataframe(df)
    kinds = {c["name"]: c["kind"] for c in p["column_profiles"]}
    assert kinds["country"] == "constant"
    assert kinds["ref"] == "identifier"
    assert kinds["row_id"] == "identifier"  # near-consecutive integers
    assert kinds["active"] == "boolean"
    assert kinds["joined"] == "datetime"
    assert kinds["age"] == "numeric"
    assert kinds["income"] == "numeric"  # unique floats are measurements, not keys
    assert kinds["city"] == "categorical"
    assert p["duplicate_rows"] == 5 and p["rows"] == 205
    age = next(c for c in p["column_profiles"] if c["name"] == "age")
    assert age["missing"] == 15 and age["outliers"] == 3 and "outliers" in age["flags"]
    city = next(c for c in p["column_profiles"] if c["name"] == "city")
    assert city["inconsistent_levels"] == 2 and "inconsistent_levels" in city["flags"]
    json.dumps(p)  # JSON-serialisable


def test_unique_integer_measurements_are_not_identifiers():
    rng = np.random.default_rng(1)
    s = pd.Series(rng.choice(np.arange(10_000, 900_000), 300, replace=False), name="salary")
    assert profile.column_kind(s, 300) == "numeric"
    assert profile.column_kind(s.rename("customerID"), 300) == "identifier"


def test_high_cardinality_and_rare_levels():
    df = pd.DataFrame({"code": [f"c{i % 80}" for i in range(400)], "x": range(400)})
    col = profile.profile_column(df["code"], 400)
    assert col["kind"] == "categorical" and "high_cardinality" in col["flags"]
    rare = profile.profile_column(pd.Series(["a"] * 50 + ["b"] * 2, name="r"), 52)
    assert rare["rare_levels"] == 1


# ------------------------------------------------------------------ health
def test_health_perfect_table_scores_100():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.normal(size=300), "g": rng.choice(["a", "b"], 300)})
    h = health.health_score(profile.profile_dataframe(df))
    assert h["score"] >= 95 and h["grade"] == "good"


def test_health_penalties_follow_documented_weights():
    prof = {
        "rows": 100,
        "duplicate_rows": 10,  # 10 % -> full 15
        "missing_cells_pct": 10.0,  # 10 % of 20 % -> 12.5
        "column_profiles": [
            {"name": "id", "kind": "identifier", "flags": ["identifier"], "missing": 0,
             "missing_pct": 0.0, "unique": 100},
            {"name": "k", "kind": "constant", "flags": ["constant"], "missing": 0,
             "missing_pct": 0.0, "unique": 1},
        ],
    }  # fmt: skip
    h = health.health_score(prof)
    b = h["breakdown"]
    assert b["duplicates"]["penalty"] == 15.0
    assert b["missing"]["penalty"] == 12.5
    assert b["identifiers"]["penalty"] == 7.5 and b["constants"]["penalty"] == 5.0
    assert h["score"] == pytest.approx(100 - 15 - 12.5 - 7.5 - 5.0)
    assert sum(health.WEIGHTS.values()) == 100


def test_health_issues_are_sorted_and_complete():
    h = health.health_score(profile.profile_dataframe(messy_frame()))
    sev = [i["severity"] for i in h["issues"]]
    assert sev == sorted(sev, key={"high": 0, "medium": 1, "low": 2}.get)
    for issue in h["issues"]:
        assert set(issue) == {"severity", "column", "message", "suggested_fix"}
    fixes = {i["suggested_fix"] for i in h["issues"]}
    assert {"drop_duplicates", "drop_column", "impute", "standardize_categories"} <= fixes


# ------------------------------------------------------------------ cleaning
def test_suggest_cleaning_covers_each_problem():
    df = messy_frame()
    acts = cleaning.suggest_cleaning(df, profile.profile_dataframe(df))
    ids = {a["id"]: a["selected"] for a in acts}
    assert ids["drop_duplicates"] is True
    assert ids["drop_column:country"] is True and ids["drop_column:ref"] is True
    assert ids["impute:age:median"] is True and ids["impute:city:unknown"] is True
    assert ids["standardize_categories:city"] is True
    assert ids["clip_outliers:age"] is False  # offered, off by default


def test_apply_cleaning_reports_every_change_and_keeps_input():
    df = messy_frame()
    original = df.copy()
    suggested = cleaning.suggest_cleaning(df, profile.profile_dataframe(df))
    acts = [a for a in suggested if a["selected"]]
    out, log = cleaning.apply_cleaning(df, list(reversed(acts)))
    pd.testing.assert_frame_equal(df, original)  # input untouched
    by_id = {e["id"]: e for e in log}
    assert by_id["drop_duplicates"]["rows_affected"] == 5
    assert by_id["impute:age:median"]["cells_affected"] == 10
    assert by_id["standardize_categories:city"]["cells_affected"] == 10
    assert "country" not in out and "ref" not in out
    assert out["age"].isna().sum() == 0 and out["city"].isna().sum() == 0
    assert set(out["city"]) == {"Lahore", "Karachi", "Multan", "Unknown"}
    # actions run in the fixed order whatever order they arrive in
    assert [e["type"] for e in log] == sorted(
        (e["type"] for e in log), key=cleaning.APPLY_ORDER.get
    )


def test_impute_keeps_whole_numbers_whole_and_clip_uses_fences():
    df = pd.DataFrame({"n": [1, 2, 3, None, 5] * 10, "v": [1.0] * 49 + [1000.0]})
    out, log = cleaning.apply_cleaning(
        df,
        [
            {"type": "impute", "column": "n", "strategy": "median"},
            {"type": "clip_outliers", "column": "v"},
        ],
    )
    assert out["n"].dtype == "int64" and out["n"].isna().sum() == 0
    assert out["v"].max() == 1.0 and log[1]["cells_affected"] == 1


@pytest.mark.parametrize(
    "bad",
    [
        [{"type": "explode", "column": "secret_column"}],
        [{"type": "impute", "column": "secret_column", "strategy": "median"}],
        [{"type": "impute", "column": "age", "strategy": "secret_strategy"}],
        "not a list",
    ],
)
def test_invalid_actions_never_echo_column_names(bad):
    with pytest.raises(ValueError) as err:
        cleaning.apply_cleaning(messy_frame(), bad)
    assert "secret" not in str(err.value)


# ------------------------------------------------------------------ PII
def pii_frame() -> pd.DataFrame:
    n = 40
    return pd.DataFrame(
        {
            "contact": [f"user{i}@mail.example.org" for i in range(n)],
            "mobile_no": [f"+92 300 {1234500 + i}" for i in range(n)],
            "card": ["4111 1111 1111 1111", "5500 0000 0000 0004"] * (n // 2),
            "fake_card": ["1234 5678 9012 3456"] * n,
            "nid": [f"35202-{1234500 + i}-1" for i in range(n)],
            "host": [f"10.0.0.{i}" for i in range(n)],
            "site": [f"https://example.com/u/{i}" for i in range(n)],
            "Full Name": ["x"] * n,
            "amount": np.arange(n) * 1.5,
            "notes": ["fine"] * n,
        }
    )


def test_detect_pii_finds_each_kind():
    found = {f["column"]: f for f in pii.detect_pii(pii_frame())}
    assert found["contact"]["kind"] == "email" and found["contact"]["matching_rows"] == 40
    assert found["mobile_no"]["kind"] == "phone"
    assert found["card"]["kind"] == "credit_card"
    assert found["nid"]["kind"] == "national_id"
    assert found["host"]["kind"] == "ip_address"
    assert found["site"]["kind"] == "url"
    assert found["Full Name"]["kind"] == "person_name"
    assert found["Full Name"]["source"] == "column_name"
    assert "fake_card" not in found or found["fake_card"]["kind"] != "credit_card"  # Luhn fails
    assert "amount" not in found and "notes" not in found
    for f in found.values():
        assert 0 < f["confidence"] <= 1 and f["recommendation"] in {"drop", "generalize"}


def test_pii_findings_never_contain_values():
    df = pii_frame()
    text = json.dumps(pii.detect_pii(df))
    for col in ["contact", "mobile_no", "card", "nid", "host", "site"]:
        for value in df[col].astype(str).unique():
            assert value not in text
    assert "@" not in text and "4111" not in text and "https" not in text


def test_luhn():
    assert pii.luhn_valid("4111 1111 1111 1111")
    assert not pii.luhn_valid("4111 1111 1111 1112")
    assert not pii.luhn_valid("123")


# ------------------------------------------------------------------ target, leakage, balance
def target_frame(n: int = 600, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    y = np.where(x + rng.normal(0, 1.5, n) > 0, "Yes", "No")
    return pd.DataFrame(
        {
            "tenure": rng.integers(1, 60, n),
            "signal": x,
            "region": rng.choice(["N", "S"], n),
            "refund_issued": np.where(y == "Yes", 1, 0) * 100 + rng.integers(0, 3, n),
            "churned": y,
        }
    )


def test_suggest_targets_ranks_outcome_columns_first():
    df = target_frame()
    sugg = target.suggest_targets(df, profile.profile_dataframe(df))
    assert sugg[0]["column"] == "churned" and sugg[0]["task"] == "classification"
    assert "tenure" not in {s["column"] for s in sugg}  # unnamed numeric = feature


def test_suggest_targets_regression_and_excludes_ids():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {"order_id": range(300), "qty": rng.integers(1, 5, 300), "price": rng.normal(50, 9, 300)}
    )
    sugg = target.suggest_targets(df, profile.profile_dataframe(df))
    cols = {s["column"]: s["task"] for s in sugg}
    assert cols.get("price") == "regression" and "order_id" not in cols


def test_detect_leakage_flags_leaky_and_copies_only():
    df = target_frame()
    df["churn_copy"] = df["churned"]
    found = {f["column"]: f for f in target.detect_leakage(df, "churned")}
    assert found["refund_issued"]["kind"] == "single_feature_predictive"
    assert found["refund_issued"]["score"] > 0.98
    assert found["churn_copy"]["kind"] == "near_copy"
    assert "signal" not in found and "tenure" not in found and "region" not in found


def test_detect_leakage_regression_and_bad_target():
    rng = np.random.default_rng(2)
    x = rng.normal(size=400)
    df = pd.DataFrame({"x": x, "noise": rng.normal(size=400), "price": 3 * x + 10})
    found = {f["column"] for f in target.detect_leakage(df, "price")}
    assert found == {"x"}
    with pytest.raises(ValueError, match="not in the table"):
        target.detect_leakage(df, "missing")


def test_class_balance():
    y = pd.DataFrame({"t": ["no"] * 90 + ["yes"] * 10})
    b = imbalance.class_balance(y, "t")
    assert b["imbalanced"] and b["minority_label"] == "yes" and b["minority_share"] == 0.1
    assert not imbalance.class_balance(pd.DataFrame({"t": ["a", "b"] * 50}), "t")["imbalanced"]
    reg = imbalance.class_balance(pd.DataFrame({"t": np.arange(100) * 1.5}), "t")
    assert reg["applicable"] is False
    with pytest.raises(ValueError):
        imbalance.class_balance(y, "nope")


# ------------------------------------------------------------------ demo data
def test_messy_customers_has_every_problem():
    df = demo_data.make_messy_customers()
    pd.testing.assert_frame_equal(df, demo_data.make_messy_customers())  # seeded
    assert df.shape == (2000, 15) and df.duplicated().sum() == 60
    p = profile.profile_dataframe(df)
    kinds = {c["name"]: c["kind"] for c in p["column_profiles"]}
    assert kinds["customer_id"] == "identifier" and kinds["country"] == "constant"
    assert p["missing_cells"] > 0
    found = {f["kind"] for f in pii.detect_pii(df)}
    assert {"email", "phone", "person_name"} <= found
    age = next(c for c in p["column_profiles"] if c["name"] == "age")
    assert age["outliers"] >= 12


def test_imbalanced_churn_has_minority_and_leak():
    df = demo_data.make_imbalanced_churn()
    assert df.shape == (3000, 10)
    assert imbalance.class_balance(df, "churn")["minority_share"] == pytest.approx(0.10, abs=0.01)
    assert "exit_survey_completed" in {f["column"] for f in target.detect_leakage(df, "churn")}
