"""Suggest prediction targets and flag features that leak the target."""

from __future__ import annotations

import re
import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

TARGET_NAME_HINTS = {
    "target",
    "label",
    "class",
    "outcome",
    "churn",
    "churned",
    "default",
    "fraud",
    "income",
    "price",
    "salary",
    "revenue",
    "sales",
    "spend",
    "amount",
    "score",
    "risk",
    "status",
    "converted",
    "survived",
    "approved",
    "result",
    "y",
}
MAX_CLASS_LEVELS = 10
MAX_SUGGESTIONS = 5
LEAK_THRESHOLD = 0.98  # single-feature ROC-AUC (classification) or R² (regression)
COPY_THRESHOLD = 0.98  # share of rows where a feature equals the target / |Pearson r|
MIN_ROWS_FOR_LEAKAGE = 40


def _tokens(name: str) -> set[str]:
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", str(name))
    return {t for t in "".join(ch if ch.isalnum() else " " for ch in spaced).lower().split() if t}


def task_for(series: pd.Series) -> str | None:
    """'classification', 'regression' or None (not usable as a target)."""
    y = series.dropna()
    n = int(y.nunique())
    if n < 2:
        return None
    if pd.api.types.is_bool_dtype(y) or not pd.api.types.is_numeric_dtype(y):
        return "classification" if n <= MAX_CLASS_LEVELS else None
    return "classification" if n <= MAX_CLASS_LEVELS else "regression"


def suggest_targets(df: pd.DataFrame, profile: dict[str, Any]) -> list[dict[str, Any]]:
    """Rank plausible prediction targets with their task type and the reasons for the rank."""
    excluded = {"identifier", "constant", "datetime"}
    suggestions = []
    n_cols = len(profile["column_profiles"])
    for pos, col in enumerate(profile["column_profiles"]):
        if col["kind"] in excluded:
            continue
        task = task_for(df[col["name"]])
        if task is None:
            continue
        score, reasons = 0.0, []
        hinted = bool(_tokens(col["name"]) & TARGET_NAME_HINTS)
        if hinted:
            score += 3
            reasons.append("name suggests an outcome")
        if task == "classification":
            score += 2 if col["unique"] == 2 else 1
            reasons.append(f"{col['unique']} classes")
        elif hinted:
            score += 1
            reasons.append("numeric outcome")
        else:
            continue  # unnamed numeric columns are features, not targets
        if pos == n_cols - 1:
            score += 1
            reasons.append("last column")
        if col["missing"] == 0:
            score += 0.5
        suggestions.append(
            {"column": col["name"], "task": task, "score": score, "reasons": reasons}
        )
    suggestions.sort(key=lambda s: -s["score"])
    return suggestions[:MAX_SUGGESTIONS]


def _encode(feature: pd.Series) -> np.ndarray:
    """One numeric column a tree can split: numbers as-is, categories as codes, NaN -> sentinel."""
    if pd.api.types.is_numeric_dtype(feature) and not pd.api.types.is_bool_dtype(feature):
        x = pd.to_numeric(feature, errors="coerce")
        fill = float(x.min()) - 1 if x.notna().any() else 0.0
        return x.fillna(fill).to_numpy(dtype=float).reshape(-1, 1)
    codes = feature.astype(str).where(feature.notna(), "\0missing").astype("category").cat.codes
    return codes.to_numpy(dtype=float).reshape(-1, 1)


def _single_feature_score(x: np.ndarray, y: pd.Series, task: str, seed: int) -> float | None:
    """Hold-out ROC-AUC (classification, macro one-vs-rest) or R² of a 1-feature tree."""
    strat = y if task == "classification" and y.value_counts().min() >= 2 else None
    try:
        x_tr, x_te, y_tr, y_te = train_test_split(
            x, y, test_size=0.3, random_state=seed, stratify=strat
        )
    except ValueError:
        return None
    if task == "classification":
        if y_tr.nunique() < 2 or y_te.nunique() < 2:
            return None
        tree = DecisionTreeClassifier(min_samples_leaf=5, random_state=seed).fit(x_tr, y_tr)
        proba = tree.predict_proba(x_te)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                if len(tree.classes_) == 2:
                    return float(roc_auc_score(y_te, proba[:, 1], labels=tree.classes_))
                return float(roc_auc_score(y_te, proba, multi_class="ovr", labels=tree.classes_))
            except ValueError:
                return None
    tree = DecisionTreeRegressor(min_samples_leaf=5, random_state=seed).fit(x_tr, y_tr)
    return float(r2_score(y_te, tree.predict(x_te)))


def detect_leakage(df: pd.DataFrame, target: str, seed: int = 0) -> list[dict[str, Any]]:
    """Flag features that predict `target` almost perfectly on their own (hold-out ROC-AUC or
    R² > 0.98 from a one-feature decision tree) or that are near-copies of it."""
    if target not in df.columns:
        raise ValueError("The selected target column is not in the table.")
    task = task_for(df[target])
    data = df[df[target].notna()]
    if task is None or len(data) < MIN_ROWS_FOR_LEAKAGE:
        return []
    y = data[target].astype(str) if task == "classification" else data[target].astype(float)
    findings: list[dict[str, Any]] = []
    for col in data.columns:
        if col == target:
            continue
        feature = data[col]
        same = float((feature.astype(str) == data[target].astype(str)).mean())
        corr = None
        if task == "regression" and pd.api.types.is_numeric_dtype(feature):
            corr = feature.astype(float).corr(y)
        if same >= COPY_THRESHOLD or (corr is not None and abs(corr) >= COPY_THRESHOLD):
            findings.append(
                {
                    "column": str(col),
                    "kind": "near_copy",
                    "metric": "match_share" if same >= COPY_THRESHOLD else "abs_pearson",
                    "score": round(same if same >= COPY_THRESHOLD else abs(corr), 4),
                    "message": "This column is almost identical to the target.",
                }
            )
            continue
        score = _single_feature_score(_encode(feature), y, task, seed)
        if score is not None and score > LEAK_THRESHOLD:
            metric = "roc_auc" if task == "classification" else "r2"
            findings.append(
                {
                    "column": str(col),
                    "kind": "single_feature_predictive",
                    "metric": metric,
                    "score": round(score, 4),
                    "message": f"On its own it predicts the target with {metric} "
                    f"{score:.3f}; it may only be known after the outcome.",
                }
            )
    findings.sort(key=lambda f: -f["score"])
    return findings
