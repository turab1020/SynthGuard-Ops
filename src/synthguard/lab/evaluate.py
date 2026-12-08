"""Audit one synthetic candidate against a real hold-out.

The table is split once into train (generators see only this) and a 30 % hold-out. That makes
the privacy numbers real membership tests and lets utility be compared with a real baseline:

- fidelity and exact-match rate: the existing `compute_quick_audit` (train vs synthetic);
- MIA AUC: members drawn from train, non-members from the hold-out, score = -distance to the
  nearest synthetic row (docs/metrics.md);
- DCR ratio: median distance synthetic->train over median distance hold-out->train
  (≈ 1 good, << 1 suggests copying);
- TSTR vs TRTR: the same small model trained on synthetic vs on real train, both tested on the
  hold-out; utility_ratio = TSTR / TRTR.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, r2_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler

from synthguard.lab.target import task_for
from synthguard.serving.custom_synth import _clean_for_synthesis, compute_quick_audit

HOLDOUT_SHARE = 0.3
MIA_SAMPLE = 500  # members and non-members each
DISTANCE_SAMPLE = 1000  # synthetic / hold-out rows used for the distance statistics
RARE_LEVEL = 5  # categories seen fewer times in train share one "rare" slot in distances


def split_holdout(
    df: pd.DataFrame, target: str | None, seed: int = 0
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """70/30 split, stratified on a classification target when every class has >= 2 rows."""
    strat = None
    if target and task_for(df[target]) == "classification":
        y = df[target].astype(str)
        if int(y.value_counts().min()) >= 2:
            strat = y
    train, holdout = train_test_split(
        df, test_size=HOLDOUT_SHARE, random_state=seed, stratify=strat
    )
    return train.reset_index(drop=True), holdout.reset_index(drop=True)


def _aligned(
    train: pd.DataFrame, *others: pd.DataFrame
) -> tuple[list[pd.DataFrame], list[str], list[str]]:
    """Impute train like the generators do and coerce the other tables to the same types."""
    clean_train, num, cat, _ = _clean_for_synthesis(train)
    frames = [clean_train]
    for other in others:
        o = other[list(clean_train.columns)].copy()
        for c in num:
            filled = pd.to_numeric(o[c], errors="coerce").fillna(clean_train[c].median())
            o[c] = filled.astype("float64")  # same dtype as train, so labels compare equal
        for c in cat:
            o[c] = o[c].where(o[c].notna(), "Unknown").astype(str).str.strip()
        frames.append(o)
    return frames, num, cat


def _encoder(train: pd.DataFrame, num: list[str], cat: list[str]) -> ColumnTransformer:
    """Min-max numbers + one-hot categories for distances. Rare and unseen categories share one
    slot: with plain one-hot an unseen ID encodes as all zeros and looks *closer* to every row,
    which distorts hold-out distances (and ID-like columns would explode the width)."""
    parts = []
    if num:
        parts.append(("num", MinMaxScaler(), num))
    if cat:
        onehot = OneHotEncoder(
            handle_unknown="infrequent_if_exist", min_frequency=RARE_LEVEL, sparse_output=False
        )
        parts.append(("cat", onehot, cat))
    return ColumnTransformer(parts).fit(train)


def privacy_metrics(
    train: pd.DataFrame, holdout: pd.DataFrame, synth: pd.DataFrame, seed: int = 0
) -> dict[str, float]:
    """Hold-out membership-inference AUC and distance-to-closest-record ratio."""
    (tr, ho, sy), num, cat = _aligned(train, holdout, synth)
    rng = np.random.default_rng(seed)
    enc = _encoder(tr, num, cat)

    def sample(frame: pd.DataFrame, n: int) -> np.ndarray:
        idx = rng.permutation(len(frame))[: min(len(frame), n)]
        return enc.transform(frame.iloc[idx])

    x_train = enc.transform(tr)
    x_synth, x_hold = sample(sy, DISTANCE_SAMPLE), sample(ho, DISTANCE_SAMPLE)
    d_synth = NearestNeighbors(n_neighbors=1).fit(x_train).kneighbors(x_synth)[0][:, 0]
    d_hold = NearestNeighbors(n_neighbors=1).fit(x_train).kneighbors(x_hold)[0][:, 0]
    ref = float(np.median(d_hold))
    dcr_ratio = float(np.median(d_synth)) / ref if ref > 0 else (1.0 if np.median(d_synth) else 0.0)

    n = min(MIA_SAMPLE, len(tr), len(ho))
    members, non_members = sample(tr, n), sample(ho, n)
    nn_synth = NearestNeighbors(n_neighbors=1).fit(enc.transform(sy))
    d_mem = nn_synth.kneighbors(members)[0][:, 0]
    d_non = nn_synth.kneighbors(non_members)[0][:, 0]
    y = np.concatenate([np.ones(len(d_mem)), np.zeros(len(d_non))])
    mia = float(roc_auc_score(y, -np.concatenate([d_mem, d_non]))) if n >= 4 else 0.5
    return {"mia_auc": round(mia, 6), "dcr_ratio": round(dcr_ratio, 6)}


def _model_score(
    fit_on: pd.DataFrame,
    test: pd.DataFrame,
    target: str,
    num: list[str],
    cat: list[str],
    task: str,
    seed: int,
) -> float | None:
    feats_num = [c for c in num if c != target]
    feats_cat = [c for c in cat if c != target]
    if not feats_num and not feats_cat:
        return None
    parts = []
    if feats_num:
        parts.append(("num", StandardScaler(), feats_num))
    if feats_cat:
        parts.append(("cat", OneHotEncoder(handle_unknown="ignore"), feats_cat))
    prep = ColumnTransformer(parts)
    x_fit = prep.fit_transform(fit_on)
    x_test = prep.transform(test)
    if task == "regression":
        model = Ridge(alpha=1.0).fit(x_fit, fit_on[target].astype("float64"))
        r2 = r2_score(test[target].astype("float64"), model.predict(x_test))
        return float(max(0.0, r2))
    y_fit, y_test = fit_on[target].astype(str), test[target].astype(str)
    if y_fit.nunique() < 2:
        return 0.5 if y_test.nunique() == 2 else 0.0
    clf = LogisticRegression(max_iter=500, random_state=seed).fit(x_fit, y_fit)
    if y_test.nunique() == 2 and set(clf.classes_) == set(y_test.unique()):
        pos = clf.classes_[1]
        return float(roc_auc_score((y_test == pos).astype(int), clf.predict_proba(x_test)[:, 1]))
    return float(accuracy_score(y_test, clf.predict(x_test)))


def utility_metrics(
    train: pd.DataFrame,
    holdout: pd.DataFrame,
    synth: pd.DataFrame,
    target: str | None,
    seed: int = 0,
) -> dict[str, Any]:
    """TSTR and TRTR on the hold-out (ROC-AUC for binary, accuracy multi-class, R² regression)."""
    empty = {"task": None, "metric": None, "tstr": None, "trtr": None, "utility_ratio": None}
    if not target:
        return empty
    task = task_for(train[target])
    if task is None:
        return empty
    (tr, ho, sy), num, cat = _aligned(train, holdout, synth)
    if task == "classification" and target in num:  # numeric labels: compare as classes
        num = [c for c in num if c != target]
        cat = [*cat, target]
    trtr = _model_score(tr, ho, target, num, cat, task, seed)
    tstr = _model_score(sy, ho, target, num, cat, task, seed)
    if trtr is None or tstr is None or not np.isfinite([trtr, tstr]).all():
        return empty
    binary = task == "classification" and ho[target].astype(str).nunique() == 2
    metric = "roc_auc" if binary else "accuracy" if task == "classification" else "r2"
    ratio = tstr / trtr if trtr > 0 else 0.0
    return {
        "task": task,
        "metric": metric,
        "tstr": round(tstr, 6),
        "trtr": round(trtr, 6),
        "utility_ratio": round(ratio, 6),
    }


def audit_candidate(
    train: pd.DataFrame,
    holdout: pd.DataFrame,
    synth: pd.DataFrame,
    target: str | None,
    seed: int = 0,
) -> dict[str, Any]:
    """All metrics both gates need, for one candidate."""
    quick = compute_quick_audit(train, synth, target_col=None, seed=seed)
    return {
        "overall_fidelity_score": quick["overall_fidelity_score"],
        "numeric_ks_similarity": quick["numeric_ks_similarity"],
        "categorical_tvd_similarity": quick["categorical_tvd_similarity"],
        "correlation_similarity": quick["correlation_similarity"],
        "exact_match_rate": quick["exact_match_rate"],
        **privacy_metrics(train, holdout, synth, seed),
        **utility_metrics(train, holdout, synth, target, seed),
    }
