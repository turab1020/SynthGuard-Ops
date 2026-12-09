"""Built-in demo table for the CSV studio's "Load Sample Dataset" button."""

from __future__ import annotations

import numpy as np
import pandas as pd


def build_sample_dataset(n: int = 180) -> pd.DataFrame:
    """Built-in mixed numeric + categorical tabular dataset for 1-click synthesis testing."""
    rng = np.random.default_rng(42)
    age = rng.integers(21, 72, size=n)
    tenure = np.clip((age - 18) * rng.uniform(0.3, 1.4, size=n), 1, 60).round().astype(int)
    tiers = rng.choice(["Starter", "Growth", "Enterprise"], size=n, p=[0.45, 0.35, 0.20])
    tier_boost = np.where(tiers == "Enterprise", 140.0, np.where(tiers == "Growth", 55.0, 0.0))
    monthly_spend = np.round(
        np.clip(35.0 + tier_boost + 1.35 * tenure + rng.normal(0, 18, size=n), 15.0, 450.0), 2
    )
    credit_score = np.clip(
        (580 + 1.8 * age + 0.35 * monthly_spend + rng.normal(0, 35, size=n)).round(), 350, 850
    ).astype(int)
    tickets = rng.poisson(lam=np.where(tiers == "Starter", 2.2, 1.1), size=n)
    regions = rng.choice(["North", "South", "East", "West"], size=n, p=[0.30, 0.25, 0.25, 0.20])
    payment = rng.choice(["Card", "BankTransfer", "Wallet"], size=n, p=[0.55, 0.30, 0.15])
    churn_prob = 1.0 / (1.0 + np.exp(-(-1.2 + 0.35 * tickets - 0.03 * tenure)))
    churned = np.where(rng.random(size=n) < churn_prob, "Yes", "No")
    return pd.DataFrame(
        {
            "customer_age": age,
            "tenure_months": tenure,
            "plan_tier": tiers,
            "monthly_spend_usd": monthly_spend,
            "credit_score": credit_score,
            "support_tickets": tickets,
            "region": regions,
            "payment_method": payment,
            "churned": churned,
        }
    )


def build_batch_sample(specs: list, n: int = 25, seed: int = 7) -> pd.DataFrame:
    """A small, made-up batch for the income model built from the API's own form schema
    (categories from its enums, numbers inside its ranges), so it always validates."""
    rng = np.random.default_rng(seed)
    data = {}
    for f in specs:
        if f.kind == "category":
            options = [o for o in f.options if o != "Unknown"] or list(f.options)
            data[f.name] = rng.choice(options, size=n)
        else:
            lo = f.minimum if f.minimum is not None else 0
            hi = f.maximum if f.maximum is not None else max(int(f.default or 0) * 2, lo + 10)
            if f.name in {"capital_gain", "capital_loss"}:
                data[f.name] = np.where(rng.random(n) < 0.85, 0, rng.integers(lo, 9000, n))
            else:
                data[f.name] = rng.integers(lo, hi + 1, n)
    return pd.DataFrame(data)
