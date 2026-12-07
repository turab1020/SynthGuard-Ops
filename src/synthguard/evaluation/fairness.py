"""Fairness & bias auditing across protected attributes (Demographic Parity & Equalized Odds)."""

from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_MAX_DP_DIFF = 0.25
MIN_GROUP_SAMPLES = 5


def _group_rates(mask: np.ndarray, values: np.ndarray, groups: pd.Series) -> list[float]:
    sub_vals = values[mask]
    sub_groups = (
        groups.iloc[np.flatnonzero(mask)]
        if isinstance(groups, pd.Series)
        else pd.Series(groups)[mask]
    )
    df = pd.DataFrame({"g": sub_groups.astype(str), "v": sub_vals})
    counts = df.groupby("g")["v"].count()
    eligible = counts[counts >= MIN_GROUP_SAMPLES].index
    if len(eligible) < 2:
        eligible = counts.index
    if len(eligible) < 2:
        return []
    means = df[df["g"].isin(eligible)].groupby("g")["v"].mean()
    return [float(x) for x in means.to_numpy()]


def demographic_parity_difference(y_pred: np.ndarray, groups: pd.Series) -> float:
    """Max difference in positive prediction rate P(y_hat = 1 | G = g) across protected groups."""
    preds = np.asarray(y_pred, dtype="float64")
    all_mask = np.ones(len(preds), dtype=bool)
    rates = _group_rates(all_mask, preds, groups)
    if len(rates) < 2:
        return 0.0
    return float(max(rates) - min(rates))


def equalized_odds_difference(y_true: np.ndarray, y_pred: np.ndarray, groups: pd.Series) -> float:
    """Max of TPR difference and FPR difference across protected groups."""
    truth = np.asarray(y_true, dtype="int64")
    preds = np.asarray(y_pred, dtype="float64")
    pos_rates = _group_rates(truth == 1, preds, groups)
    neg_rates = _group_rates(truth == 0, preds, groups)
    tpr_diff = (max(pos_rates) - min(pos_rates)) if len(pos_rates) >= 2 else 0.0
    fpr_diff = (max(neg_rates) - min(neg_rates)) if len(neg_rates) >= 2 else 0.0
    return float(max(tpr_diff, fpr_diff))


def audit_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    df: pd.DataFrame,
    max_dp_diff: float = DEFAULT_MAX_DP_DIFF,
    protected_cols: tuple[str, ...] = ("sex", "race"),
) -> dict:
    """Compute Demographic Parity and Equalized Odds differences across protected attributes."""
    metrics: dict[str, float | str] = {}
    dp_values: list[float] = []

    for col in protected_cols:
        if col not in df.columns:
            continue
        dp = round(demographic_parity_difference(y_pred, df[col]), 6)
        eo = round(equalized_odds_difference(y_true, y_pred, df[col]), 6)
        metrics[f"{col}_dp_diff"] = dp
        metrics[f"{col}_eo_diff"] = eo
        dp_values.append(dp)

    threshold = float(max_dp_diff)
    passed = all(v <= threshold for v in dp_values)
    metrics["max_dp_diff"] = threshold
    metrics["fairness_gate"] = "passed" if passed else "failed"
    return metrics


def audit_fairness(
    pipeline,
    holdout: pd.DataFrame,
    max_dp_diff: float = DEFAULT_MAX_DP_DIFF,
    protected_cols: tuple[str, ...] = ("sex", "race"),
    target_col: str = "income",
    positive_label: str = ">50K",
) -> dict:
    """Score a trained classifier pipeline on real hold-out rows for group fairness."""
    features = holdout.drop(columns=[target_col]) if target_col in holdout.columns else holdout
    y_true = (holdout[target_col].astype(str) == positive_label).astype("int64").to_numpy()
    probs = pipeline.predict_proba(features)[:, 1]
    y_pred = (probs >= 0.5).astype("int64")
    return audit_predictions(
        y_true=y_true,
        y_pred=y_pred,
        df=holdout,
        max_dp_diff=max_dp_diff,
        protected_cols=protected_cols,
    )
