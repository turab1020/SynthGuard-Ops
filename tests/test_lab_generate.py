"""M2: gates, presets, recommendation, hold-out audit, ranking, verdict, dates, balancing."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest

from synthguard.lab import datetimes, evaluate, gates, generate, imbalance, presets, recommend
from synthguard.lab.demo_data import DEMO_DATASETS
from synthguard.lab.pii import detect_pii
from synthguard.lab.profile import profile_dataframe

CAPS = {"engines": ["copula", "dp_copula"]}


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


def metrics(**over) -> dict:
    base = {
        "mia_auc": 0.5,
        "exact_match_rate": 0.0,
        "dcr_ratio": 1.0,
        "overall_fidelity_score": 0.9,
        "utility_ratio": 0.95,
        "trtr": 0.8,
        "tstr": 0.76,
    }
    return {**base, **over}


# ------------------------------------------------------------------ gates
def test_default_thresholds_follow_metrics_md():
    p, u = gates.THRESHOLDS["privacy"], gates.THRESHOLDS["utility"]
    assert p["max_mia_auc"] == 0.60 and p["max_exact_match_rate"] == 0.01
    assert p["min_dcr_ratio"] == 0.9 and p["epsilon_range"] == [0.1, 10.0]
    assert u["min_utility_ratio"] == 0.85 and u["min_fidelity"] == 0.75


def test_privacy_gate_boundaries_are_inclusive():
    m = metrics(mia_auc=0.60, exact_match_rate=0.01, dcr_ratio=0.9)
    assert gates.privacy_gate(m, "dp_copula", 10.0, 0)["passed"]
    assert gates.privacy_gate(m, "dp_copula", 0.1, 0)["passed"]


@pytest.mark.parametrize(
    ("over", "check"),
    [
        ({"mia_auc": 0.6001}, "max_mia_auc"),
        ({"exact_match_rate": 0.0101}, "max_exact_match_rate"),
        ({"dcr_ratio": 0.8999}, "min_dcr_ratio"),
    ],
)
def test_privacy_gate_fails_just_past_each_threshold(over, check):
    result = gates.privacy_gate(metrics(**over), "copula", None, 0)
    assert not result["passed"]
    assert [c["check"] for c in result["checks"] if not c["passed"]] == [check]


def test_epsilon_checked_only_for_dp_engines():
    for eps in (0.05, 10.5, None):
        assert not gates.privacy_gate(metrics(), "dp_copula", eps, 0)["passed"]
    plain = gates.privacy_gate(metrics(), "copula", None, 0)
    eps_check = next(c for c in plain["checks"] if c["check"] == "epsilon_range")
    assert plain["passed"] and eps_check["applicable"] is False


def test_identifier_columns_fail_the_privacy_gate():
    assert not gates.privacy_gate(metrics(), "dp_copula", 3.0, 1)["passed"]


def test_utility_gate_cases():
    assert gates.utility_gate(metrics())["passed"]
    assert not gates.utility_gate(metrics(utility_ratio=0.84))["passed"]
    assert not gates.utility_gate(metrics(overall_fidelity_score=0.74))["passed"]
    no_target = gates.utility_gate(metrics(utility_ratio=None, trtr=None))
    assert no_target["passed"] and not no_target["checks"][1]["applicable"]
    unlearnable = gates.utility_gate(metrics(utility_ratio=0.2, trtr=0.55))
    assert unlearnable["passed"] and "hard to predict" in unlearnable["checks"][1]["note"]


def test_utility_can_never_rescue_privacy():
    """The privacy gate does not look at utility numbers at all."""
    bad = metrics(mia_auc=0.9, utility_ratio=1.0, overall_fidelity_score=1.0)
    assert not gates.privacy_gate(bad, "copula", None, 0)["passed"]


def test_merged_thresholds_validates_and_copies():
    merged = gates.merged_thresholds({"privacy": {"max_mia_auc": 0.55}})
    assert merged["privacy"]["max_mia_auc"] == 0.55
    assert gates.THRESHOLDS["privacy"]["max_mia_auc"] == 0.60
    with pytest.raises(ValueError):
        gates.merged_thresholds({"privacy": {"nope": 1}})
    with pytest.raises(ValueError):
        gates.merged_thresholds({"speed": {}})


# ------------------------------------------------------------------ presets
def test_preset_mapping():
    table = presets.preset_table()
    assert [p["name"] for p in table] == ["safer", "balanced", "accurate"]
    assert [p["epsilon"] for p in table] == [1.0, 3.0, 10.0]
    lo, hi = gates.THRESHOLDS["privacy"]["epsilon_range"]
    for p in table:
        assert len(p["candidates"]) == 3
        assert len({c["seed"] for c in p["candidates"]}) == 3
        for c in p["candidates"]:
            assert c["engine"] in {"copula", "dp_copula"}
            assert c["epsilon"] is None or lo <= c["epsilon"] <= hi


def test_presets_never_relax_privacy():
    base = gates.THRESHOLDS["privacy"]
    for p in presets.preset_table():
        t = p["thresholds"]["privacy"]
        assert t["max_mia_auc"] <= base["max_mia_auc"]
        assert t["max_exact_match_rate"] <= base["max_exact_match_rate"]
        assert t["min_dcr_ratio"] >= base["min_dcr_ratio"]
    safer = presets.preset("safer")["thresholds"]["privacy"]
    assert safer["max_mia_auc"] < base["max_mia_auc"]
    with pytest.raises(ValueError):
        presets.preset("turbo")


# ------------------------------------------------------------------ recommendation
def test_recommend_engine_rules():
    df = churn_frame()
    prof = profile_dataframe(df)
    bal = recommend.recommend_engine(prof, CAPS, [], "balanced")
    assert bal["engine"] == "dp_copula" and bal["epsilon"] == 3.0 and bal["reasons"]
    assert any("date column" in r for r in bal["reasons"])
    acc = recommend.recommend_engine(prof, CAPS, [], "accurate")
    assert acc["engine"] == "copula" and acc["epsilon"] is None
    pii = [{"column": "plan", "kind": "email"}]
    assert recommend.recommend_engine(prof, CAPS, pii, "accurate")["engine"] == "dp_copula"
    with pytest.raises(ValueError):
        recommend.recommend_engine(prof, {"engines": ["tvae"]}, [], "balanced")


def test_sensitive_columns_lists_ids_and_pii():
    df = DEMO_DATASETS["messy_customers"]()
    prof = profile_dataframe(df)
    found = recommend.sensitive_columns(prof, detect_pii(df))
    assert {"customer_id", "email", "phone", "full_name"} <= set(found)


# ------------------------------------------------------------------ dates
def test_datetime_round_trip_and_detection():
    df = churn_frame(60)
    assert datetimes.datetime_columns(df) == ["signup_date"]
    enc, meta = datetimes.encode_datetimes(df, ["signup_date"])
    assert pd.api.types.is_float_dtype(enc["signup_date"]) and meta["signup_date"]["unit"] == "D"
    back = datetimes.decode_datetimes(enc, meta)
    assert back["signup_date"].tolist() == df["signup_date"].tolist()


def test_timestamps_keep_seconds_and_bad_values_become_missing():
    df = pd.DataFrame({"t": ["2024-01-01 10:00:05", "2024-01-02 11:30:00", "oops"]})
    enc, meta = datetimes.encode_datetimes(df, ["t"])
    assert meta["t"]["unit"] == "s" and enc["t"].isna().tolist() == [False, False, True]
    assert datetimes.decode_datetimes(enc, meta)["t"].iloc[0] == "2024-01-01 10:00:05"


def test_generated_dates_are_dates_within_the_real_range():
    df = churn_frame()
    result = generate.run_generation(df, "churn", CAPS, "balanced")
    out = pd.read_csv(pd.io.common.StringIO(result["csv_content"]))
    parsed = pd.to_datetime(out["signup_date"], format="%Y-%m-%d")
    real = pd.to_datetime(df["signup_date"])
    assert parsed.min() >= real.min() and parsed.max() <= real.max()
    assert any("date column" in n for n in result["notes"])


# ------------------------------------------------------------------ hold-out audit
def test_split_holdout_is_stratified_and_disjoint():
    df = churn_frame()
    tr, ho = evaluate.split_holdout(df, "churn", seed=0)
    assert len(tr) + len(ho) == len(df) and len(ho) == pytest.approx(0.3 * len(df), abs=1)
    share = (df["churn"] == "Yes").mean()
    assert (ho["churn"] == "Yes").mean() == pytest.approx(share, abs=0.02)


def test_copying_the_training_rows_is_caught():
    df = churn_frame()
    tr, ho = evaluate.split_holdout(df, "churn")
    m = evaluate.audit_candidate(tr, ho, tr.copy(), "churn")
    assert m["exact_match_rate"] == 1.0 and m["dcr_ratio"] == 0.0 and m["mia_auc"] > 0.6
    assert not gates.privacy_gate(m, "copula", None, 0)["passed"]


def test_utility_metrics_compare_tstr_with_trtr():
    df = churn_frame()
    tr, ho = evaluate.split_holdout(df, "churn")
    m = evaluate.utility_metrics(tr, ho, tr, "churn")
    assert m["metric"] == "roc_auc" and m["tstr"] == m["trtr"] and m["utility_ratio"] == 1.0
    assert evaluate.utility_metrics(tr, ho, tr, None)["utility_ratio"] is None
    reg = evaluate.utility_metrics(tr, ho, tr, "spend")
    assert reg["task"] == "regression" and reg["metric"] == "r2"


# ------------------------------------------------------------------ ranking and verdict
def cand(cid: str, score: float, private: bool, mia: float = 0.5) -> dict:
    return {
        "id": cid,
        "label": cid,
        "status": "ok",
        "score": score,
        "metrics": metrics(mia_auc=mia),
        "privacy_gate": {"passed": private, "checks": []},
        "utility_gate": {"passed": True, "checks": []},
    }


def test_privacy_failure_never_wins_on_utility():
    cands = [cand("a", 0.99, False), cand("b", 0.40, True), cand("c", 0.60, True)]
    winner = generate.rank_candidates(cands)
    assert winner["id"] == "c"
    assert [c["rank"] for c in cands] == [None, 2, 1]
    assert cands[0]["eligible"] is False


def test_ranking_ties_break_on_lower_mia_and_none_when_all_fail():
    cands = [cand("a", 0.8, True, mia=0.55), cand("b", 0.8, True, mia=0.51)]
    assert generate.rank_candidates(cands)["id"] == "b"
    assert generate.rank_candidates([cand("a", 0.9, False)]) is None
    skipped = {**cand("s", 1.0, True), "status": "skipped"}
    assert generate.rank_candidates([skipped]) is None


def test_selection_score():
    assert generate.selection_score(metrics()) == pytest.approx(0.5 * 0.9 + 0.5 * 0.95)
    assert generate.selection_score(metrics(utility_ratio=1.4)) == pytest.approx(0.95)
    assert generate.selection_score(metrics(utility_ratio=None)) == pytest.approx(0.9)


def test_ordered_candidates_puts_the_recommendation_first():
    specs = presets.PRESETS["accurate"]["candidates"]
    out = generate.ordered_candidates(specs, {"engine": "dp_copula", "epsilon": 10.0})
    assert (out[0]["engine"], out[0]["epsilon"]) == ("dp_copula", 10.0) and len(out) == 3


def test_reject_when_identifiers_remain_with_drop_fixes():
    df = churn_frame()
    df.insert(0, "customer_id", [f"C-{i}" for i in range(len(df))])
    result = generate.run_generation(df, "churn", CAPS, "balanced")
    v = result["verdict"]
    assert v["status"] == "REJECTED" and result["chosen"] is None
    assert result["csv_content"] is None
    assert any("customer_id" in f for f in v["fixes"])
    assert all(c["rank"] is None for c in result["candidates"])


def test_approved_and_warning_verdicts():
    df = churn_frame(600)
    ok = generate.run_generation(df, "churn", CAPS, "accurate")
    assert ok["verdict"]["status"] in {"APPROVED", "APPROVED_WITH_WARNINGS"}
    chosen = next(c for c in ok["candidates"] if c["id"] == ok["chosen"])
    assert chosen["privacy_gate"]["passed"] and chosen["rank"] == 1
    warn = generate.verdict(
        [cand("a", 0.5, True)] * 1,
        {
            **cand("a", 0.5, True),
            "utility_gate": {
                "passed": False,
                "checks": [
                    {
                        "check": "min_utility_ratio",
                        "value": 0.5,
                        "threshold": 0.85,
                        "passed": False,
                        "applicable": True,
                    }
                ],
            },
        },
        [],
        [],
        imbalanced=True,
    )
    assert warn["status"] == "APPROVED_WITH_WARNINGS"
    assert any("Balance classes" in f for f in warn["fixes"])


# ------------------------------------------------------------------ run_generation
def test_generation_is_deterministic():
    df = churn_frame()
    a = generate.run_generation(df, "churn", CAPS, "balanced")
    b = generate.run_generation(df, "churn", CAPS, "balanced")
    assert a["csv_content"] == b["csv_content"]
    assert [c["metrics"] for c in a["candidates"]] == [c["metrics"] for c in b["candidates"]]


def test_time_budget_skips_later_candidates_but_runs_one():
    ticks = itertools.count(0, 100)  # every clock read is 100 s later
    result = generate.run_generation(
        churn_frame(), "churn", CAPS, "balanced", time_budget=1.0, clock=lambda: next(ticks)
    )
    statuses = [c["status"] for c in result["candidates"]]
    assert statuses == ["ok", "skipped", "skipped"]
    assert result["candidates"][0]["recommended"]
    assert any("time budget" in n or "within 1 s" in n for n in result["notes"])


def test_run_generation_input_errors_do_not_echo_names():
    df = churn_frame()
    for kwargs in (
        {"target": "secret_col"},
        {"target": "churn", "preset_name": "turbo"},
        {"target": "churn", "n_rows": 999_999},
        {"target": "churn", "balance": "magic"},
    ):
        with pytest.raises(ValueError) as err:
            generate.run_generation(df, capabilities=CAPS, **kwargs)
        assert "secret_col" not in str(err.value)
    const = df.assign(flat="x")
    with pytest.raises(ValueError):
        generate.run_generation(const, "flat", CAPS)


def test_balanced_generation_is_opt_in_and_noted():
    df = DEMO_DATASETS["imbalanced_churn"]().drop(columns=["exit_survey_completed"])
    plain = generate.run_generation(df, "churn", CAPS, "balanced")
    assert plain["balance"] is None
    bal = generate.run_generation(df, "churn", CAPS, "balanced", balance="smote")
    assert bal["balance"]["rows_after"] > bal["balance"]["rows_before"]
    assert any("closer to those people" in n for n in bal["notes"])
    out = pd.read_csv(pd.io.common.StringIO(bal["csv_content"]))
    assert (out["churn"] == "Yes").mean() > 0.3


# ------------------------------------------------------------------ balancing helper
def test_balance_training_smote_and_oversample():
    df = DEMO_DATASETS["imbalanced_churn"]()
    for method in imbalance.BALANCE_METHODS:
        out, info = imbalance.balance_training(df, "churn", method=method, seed=3)
        counts = out["churn"].value_counts()
        assert counts["Yes"] == counts["No"] == info["rows_after"] // 2
        assert info["rows_added"] == {"Yes": int(counts["No"] - (df["churn"] == "Yes").sum())}
        assert (
            out["tenure_months"].between(df["tenure_months"].min(), df["tenure_months"].max()).all()
        )
        assert set(out["contract"]) <= set(df["contract"])
    again, _ = imbalance.balance_training(df, "churn", method="smote", seed=3)
    out, _ = imbalance.balance_training(df, "churn", method="smote", seed=3)
    pd.testing.assert_frame_equal(out, again)
    with pytest.raises(ValueError):
        imbalance.balance_training(df, "churn", method="magic")
    with pytest.raises(ValueError):
        imbalance.balance_training(df, "monthly_charges")


# ------------------------------------------------------------------ demo data is learnable
@pytest.mark.parametrize(
    ("name", "target"), [("messy_customers", "churned"), ("imbalanced_churn", "churn")]
)
def test_demo_targets_are_learnable(name, target):
    df = DEMO_DATASETS[name]().drop_duplicates()
    drop = [
        c
        for c in ("customer_id", "full_name", "email", "phone", "country", "exit_survey_completed")
        if c in df
    ]
    df = df.drop(columns=drop)
    enc, _ = datetimes.encode_datetimes(df, datetimes.datetime_columns(df))
    tr, ho = evaluate.split_holdout(enc, target)
    assert evaluate.utility_metrics(tr, ho, tr, target)["trtr"] >= 0.8


def test_numeric_class_labels_and_id_columns_give_sane_metrics():
    """0/1 targets read as integers, and unique IDs, must not break TRTR or the distances."""
    df = churn_frame(500)
    df["churn"] = (df["churn"] == "Yes").astype(int)
    tr, ho = evaluate.split_holdout(df, "churn")
    m = evaluate.utility_metrics(tr, ho, tr, "churn")
    assert m["metric"] == "roc_auc" and 0.6 < m["trtr"] <= 1.0
    df.insert(0, "ref", [f"R{i}" for i in range(len(df))])
    tr, ho = evaluate.split_holdout(df, "churn")
    synth = generate._generate("copula", tr, len(tr), None, 0)
    priv = evaluate.privacy_metrics(tr, ho, synth)
    assert 0.35 <= priv["mia_auc"] <= 0.65 and np.isfinite(priv["dcr_ratio"])
