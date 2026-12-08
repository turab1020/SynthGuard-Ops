"""Seeded, fully synthetic demo tables (no real people). Built in memory; scripts/make_demo_data.py
writes them to disk for manual uploads, and GET /lab/demo/{name} serves them to the UI.

- messy_customers: 2,000 x 15 with missing values, duplicate rows, emails/phones/names, an ID
  column, a constant column, outliers and inconsistent category spellings.
- imbalanced_churn: 3,000 x 10 with a ~10 % minority class and one leaky column
  (exit_survey_completed is only filled in after a customer has left).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

FIRST = [
    "Ayesha",
    "Bilal",
    "Hira",
    "Usman",
    "Sara",
    "Omar",
    "Zara",
    "Ali",
    "Maria",
    "Hamza",
    "Noor",
    "Danish",
    "Fatima",
    "Saad",
    "Iqra",
    "Ahmed",
    "Mehwish",
    "Fahad",
    "Sana",
    "Imran",
]
LAST = [
    "Khan",
    "Ahmed",
    "Malik",
    "Raza",
    "Iqbal",
    "Butt",
    "Chaudhry",
    "Sheikh",
    "Qureshi",
    "Hussain",
    "Siddiqui",
    "Mirza",
    "Javed",
    "Aslam",
    "Farooq",
]
SNAPSHOT = pd.Timestamp("2025-06-30")
CITIES = ["Lahore", "Karachi", "Islamabad", "Rawalpindi", "Faisalabad", "Multan"]


def make_messy_customers(n: int = 2000, seed: int = 7) -> pd.DataFrame:
    """2,000 x 15 customer table with typical data-quality and privacy problems."""
    rng = np.random.default_rng(seed)
    n_dup = int(round(n * 0.03))
    base = n - n_dup
    first = rng.choice(FIRST, base)
    last = rng.choice(LAST, base)
    ids = rng.permutation(np.arange(10_001, 10_001 + base))
    age = rng.integers(18, 75, base).astype(float)
    tenure = np.clip(rng.gamma(2.2, 12, base), 1, 120).round().astype(int)
    plan = rng.choice(["Basic", "Standard", "Premium"], base, p=[0.5, 0.35, 0.15])
    plan_fee = pd.Series(plan).map({"Basic": 20.0, "Standard": 45.0, "Premium": 90.0}).to_numpy()
    spend = np.round(plan_fee + rng.normal(0, 8, base) + 0.15 * tenure, 2)
    income = np.round(rng.lognormal(11.0, 0.45, base), -2)
    tickets = rng.poisson(np.where(plan == "Basic", 2.0, 1.0))
    # Churn is learnable: more tickets, short tenure and the Basic plan raise the risk.
    basic = (plan == "Basic").astype(float)
    churn_p = 1 / (1 + np.exp(-(-0.9 + 0.8 * tickets - 0.07 * tenure + 0.9 * basic)))
    # Sign-up date follows from tenure (months before the snapshot), so the date carries signal.
    signup = SNAPSHOT - pd.to_timedelta(tenure * 30 + rng.integers(0, 30, base), unit="D")
    city = rng.choice(CITIES, base, p=[0.3, 0.3, 0.15, 0.1, 0.1, 0.05]).astype(object)
    df = pd.DataFrame(
        {
            "customer_id": [f"CUST-{i}" for i in ids],
            "full_name": [f"{a} {b}" for a, b in zip(first, last, strict=True)],
            "email": [
                f"{a.lower()}.{b.lower()}{i % 997}@example.com"
                for a, b, i in zip(first, last, ids, strict=True)
            ],
            "phone": [
                f"+92 3{rng.integers(0, 5)}{rng.integers(0, 10)} "
                f"{rng.integers(1_000_000, 9_999_999)}"
                for _ in range(base)
            ],
            "signup_date": signup.strftime("%Y-%m-%d"),
            "age": age,
            "annual_income": income,
            "city": city,
            "plan": plan.astype(object),
            "monthly_spend": spend,
            "tenure_months": tenure,
            "support_tickets": tickets,
            "country": "PK",
            "is_active": np.where(rng.random(base) < 0.85, "True", "False"),
            "churned": np.where(rng.random(base) < churn_p, "Yes", "No"),
        }
    )
    # Inconsistent spellings: lower case or stray spaces in 8 % of cities.
    messy = rng.random(base) < 0.08
    df.loc[messy, "city"] = [
        c.lower() if rng.random() < 0.5 else f" {c} " for c in df.loc[messy, "city"]
    ]
    # Outliers: impossible ages and a few extreme incomes.
    df.loc[rng.choice(base, 12, replace=False), "age"] = rng.integers(150, 250, 12)
    df.loc[rng.choice(base, 15, replace=False), "annual_income"] *= 25
    # Missing values.
    for col, share in {"age": 0.06, "annual_income": 0.10, "city": 0.04, "plan": 0.02}.items():
        df.loc[rng.random(base) < share, col] = np.nan
    # Exact duplicate rows, shuffled in.
    dups = df.iloc[rng.choice(base, n_dup, replace=False)]
    out = pd.concat([df, dups], ignore_index=True)
    return out.iloc[rng.permutation(len(out))].reset_index(drop=True)


def make_imbalanced_churn(n: int = 3000, seed: int = 11) -> pd.DataFrame:
    """3,000 x 10 subscription table: ~10 % churners and one leaky post-outcome column."""
    rng = np.random.default_rng(seed)
    contract = rng.choice(["Month-to-month", "One year", "Two year"], n, p=[0.5, 0.3, 0.2])
    tenure = np.clip(rng.gamma(2.0, 14, n), 1, 72).round().astype(int)
    charges = np.round(rng.normal(65, 22, n).clip(18, 120), 2)
    calls = rng.poisson(1.2, n)
    logit = -3.4 + 1.1 * (contract == "Month-to-month") + 0.35 * calls - 0.02 * tenure
    # Calibrate to ~10 % churners, deterministically.
    order = np.argsort(-(logit + rng.normal(0, 0.5, n)))
    churn = np.zeros(n, dtype=bool)
    churn[order[: int(round(0.10 * n))]] = True
    exit_survey = np.where(churn, rng.random(n) < 0.97, rng.random(n) < 0.004)
    return pd.DataFrame(
        {
            "tenure_months": tenure,
            "contract": contract,
            "monthly_charges": charges,
            "total_charges": np.round(charges * tenure * rng.uniform(0.95, 1.05, n), 2),
            "payment_method": rng.choice(["Card", "Bank transfer", "Wallet", "Cash"], n),
            "internet_service": rng.choice(["Fiber", "DSL", "None"], n, p=[0.45, 0.4, 0.15]),
            "support_calls": calls,
            "auto_pay": np.where(rng.random(n) < 0.55, "Yes", "No"),
            "exit_survey_completed": np.where(exit_survey, "Yes", "No"),
            "churn": np.where(churn, "Yes", "No"),
        }
    )


DEMO_DATASETS: dict[str, Callable[[], pd.DataFrame]] = {
    "messy_customers": make_messy_customers,
    "imbalanced_churn": make_imbalanced_churn,
}
