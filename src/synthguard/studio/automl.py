"""AutoML studio: train several models on real and on synthetic data, test both on the same
real hold-out, and explain the result.

Rules that keep the comparison honest:
- The hold-out is real rows the real-trained models never saw.
- Real-trained and synthetic-trained models use identical settings, so the gap is the data.
- "Retained utility" = synthetic score / real score on the primary metric.
Privacy approval is decided elsewhere (the privacy gate); nothing here changes a verdict.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_curve,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

from synthguard.lab.target import task_for

SEED = 0
HOLDOUT_SHARE = 0.3
SVM_MAX_ROWS = 2000
CURVE_POINTS = 60
PERM_SAMPLE = 500
SHAP_SAMPLE = 150
TOP_FEATURES = 10
TUNE_ITER = 6

LABELS = {
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "hist_gradient_boosting": "Gradient Boosting",
    "svm": "SVM (RBF)",
    "ridge": "Ridge / Linear Regression",
}
TREE_MODELS = {"random_forest", "xgboost"}

PARAM_SPACES: dict[str, dict[str, list]] = {
    "random_forest": {
        "model__n_estimators": [100, 200, 300],
        "model__max_depth": [None, 6, 12],
        "model__min_samples_leaf": [1, 3, 5],
    },
    "xgboost": {
        "model__n_estimators": [100, 200, 300],
        "model__max_depth": [3, 4, 6],
        "model__learning_rate": [0.05, 0.1, 0.2],
    },
    "hist_gradient_boosting": {
        "model__learning_rate": [0.05, 0.1, 0.2],
        "model__max_depth": [None, 3, 6],
        "model__max_leaf_nodes": [15, 31, 63],
    },
    "logistic_regression": {"model__C": [0.1, 1.0, 10.0]},
    "ridge": {"model__alpha": [0.1, 1.0, 10.0, 100.0]},
    "svm": {"model__C": [0.5, 1.0, 5.0]},
}


def xgboost_available() -> bool:
    try:
        import xgboost  # noqa: F401
    except Exception:
        return False
    return True


def _is_number(s: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)


def prepare_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Datetime columns -> numeric seconds; everything else untouched."""
    out = df.copy()
    for c in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[c]):
            out[c] = out[c].astype("int64") / 1e9
    return out


def _preprocessor(x: pd.DataFrame) -> ColumnTransformer:
    num = [c for c in x.columns if _is_number(x[c])]
    cat = [c for c in x.columns if c not in num]
    parts = []
    if num:
        parts.append(
            (
                "num",
                Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]),
                num,
            )
        )
    if cat:
        parts.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="constant", fill_value="Unknown")),
                        (
                            "oh",
                            OneHotEncoder(
                                handle_unknown="infrequent_if_exist",
                                max_categories=20,
                                sparse_output=False,
                            ),
                        ),
                    ]
                ),
                cat,
            )
        )
    return ColumnTransformer(parts)


def _estimators(task: str, n_train: int) -> dict[str, Any]:
    models: dict[str, Any] = {}
    if task == "classification":
        models["logistic_regression"] = LogisticRegression(max_iter=500)
        models["random_forest"] = RandomForestClassifier(
            n_estimators=100, random_state=SEED, n_jobs=1
        )
        models["hist_gradient_boosting"] = HistGradientBoostingClassifier(random_state=SEED)
        if n_train <= SVM_MAX_ROWS:
            models["svm"] = SVC(probability=True, random_state=SEED)
    else:
        models["ridge"] = Ridge()
        models["random_forest"] = RandomForestRegressor(
            n_estimators=100, random_state=SEED, n_jobs=1
        )
        models["hist_gradient_boosting"] = HistGradientBoostingRegressor(random_state=SEED)
    if xgboost_available():
        import xgboost as xgb

        common = dict(
            n_estimators=150, max_depth=4, learning_rate=0.1, n_jobs=1, verbosity=0,
            random_state=SEED,
        )  # fmt: skip
        models["xgboost"] = (
            xgb.XGBClassifier(eval_metric="logloss", **common)
            if task == "classification"
            else xgb.XGBRegressor(**common)
        )
    return models


def _clone_with(est: Any, params: dict[str, Any] | None) -> Any:
    from sklearn.base import clone

    est = clone(est)
    if params:
        est.set_params(**{k.removeprefix("model__"): v for k, v in params.items()})
    return est


def _metrics(task: str, y_true, pred, proba, classes: int, positive: int) -> dict[str, float]:
    if task == "regression":
        return {
            "r2": float(r2_score(y_true, pred)),
            "rmse": float(np.sqrt(mean_squared_error(y_true, pred))),
            "mae": float(mean_absolute_error(y_true, pred)),
        }
    avg = "binary" if classes == 2 else "weighted"
    kw: dict[str, Any] = {"average": avg, "zero_division": 0}
    if avg == "binary":
        kw["pos_label"] = positive
    out = {
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, **kw)),
        "recall": float(recall_score(y_true, pred, **kw)),
        "f1": float(f1_score(y_true, pred, **kw)),
    }
    try:
        if classes == 2:
            out["roc_auc"] = float(roc_auc_score(y_true == positive, proba[:, positive]))
        else:
            out["roc_auc"] = float(roc_auc_score(y_true, proba, multi_class="ovr"))
    except ValueError:
        out["roc_auc"] = float("nan")
    return out


def primary_metric(task: str, classes: int) -> str:
    if task == "regression":
        return "r2"
    return "roc_auc" if classes == 2 else "f1"


def _scoring(task: str, classes: int) -> str:
    if task == "regression":
        return "r2"
    return "roc_auc" if classes == 2 else "f1_macro"


def _fit_eval(pipe: Pipeline, xtr, ytr, xte, yte, task, classes, positive):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pipe.fit(xtr, ytr)
        pred = pipe.predict(xte)
        proba = pipe.predict_proba(xte) if task == "classification" else None
    return _metrics(task, yte, pred, proba, classes, positive), pred, proba


def _curve(y_true: np.ndarray, score: np.ndarray, kind: str) -> list[list[float]]:
    if kind == "roc":
        a, b, _ = roc_curve(y_true, score)
    else:
        b, a, _ = precision_recall_curve(y_true, score)
    idx = np.unique(np.linspace(0, len(a) - 1, CURVE_POINTS).astype(int))
    return [[round(float(a[i]), 4), round(float(b[i]), 4)] for i in idx]


def _aggregate(names: list[str], values: np.ndarray, columns: list[str]) -> dict[str, float]:
    by_len = sorted(columns, key=len, reverse=True)
    totals: dict[str, float] = {c: 0.0 for c in columns}
    for name, v in zip(names, values, strict=True):
        short = name.split("__", 1)[-1]
        for c in by_len:
            if short == c or short.startswith(f"{c}_"):
                totals[c] += float(v)
                break
    return totals


def _shap_values(model: Any, xt: np.ndarray, model_name: str) -> np.ndarray | None:
    """Exact SHAP values per encoded column (rows x columns), or None for unsupported models.

    No `shap` package needed for the common cases:
    - XGBoost: native TreeSHAP (`pred_contribs`), the same method `/predict` uses.
    - Linear models: exact linear SHAP, coef * (x - mean(x)) (features treated as independent).
    - Random forest: the `shap` package's TreeExplainer, only where it is installed.
    """
    if model_name == "xgboost":
        import xgboost as xgb

        contribs = model.get_booster().predict(xgb.DMatrix(xt), pred_contribs=True)
        contribs = np.asarray(contribs)
        if contribs.ndim == 3:  # multi-class: (rows, classes, columns + bias)
            contribs = np.abs(contribs).mean(axis=1)
        return contribs[:, :-1]  # drop the bias column
    if model_name in {"logistic_regression", "ridge"}:
        coef = np.atleast_2d(np.asarray(model.coef_, dtype=float))
        centred = xt - xt.mean(axis=0)
        return np.abs(centred[:, None, :] * coef[None, :, :]).mean(axis=1)
    if model_name == "random_forest":
        try:
            import shap
        except ImportError:
            return None
        values = shap.TreeExplainer(model).shap_values(xt)
        values = np.asarray(values[-1] if isinstance(values, list) else values)
        return values[:, :, -1] if values.ndim == 3 else values
    return None


def _shap_rows(pipe: Pipeline, xte: pd.DataFrame, model_name: str) -> dict[str, Any] | None:
    """Mean |SHAP| per original feature for the best real-trained model, or None."""
    try:
        pre, model = pipe.named_steps["pre"], pipe.named_steps["model"]
        sample = xte.head(SHAP_SAMPLE)
        xt = pre.transform(sample)
        xt = np.asarray(xt.toarray() if hasattr(xt, "toarray") else xt, dtype=float)
        values = _shap_values(model, xt, model_name)
        if values is None:
            return None
        names = [str(n) for n in pre.get_feature_names_out()]
        agg = _aggregate(names, np.abs(values).mean(axis=0), [str(c) for c in xte.columns])
    except Exception:
        return None
    rows = sorted(agg.items(), key=lambda kv: -kv[1])[:TOP_FEATURES]
    return {
        "model": LABELS.get(model_name, model_name),
        "rows": [{"feature": k, "mean_abs_shap": round(v, 5)} for k, v in rows],
    }


def _permutation(real_pipe, synth_pipe, xte, yte, scoring) -> list[dict[str, Any]]:
    n = min(len(xte), PERM_SAMPLE)
    xs, ys = xte.iloc[:n], yte[:n]
    out: dict[str, dict[str, float]] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for key, pipe in (("real", real_pipe), ("synthetic", synth_pipe)):
            r = permutation_importance(
                pipe, xs, ys, scoring=scoring, n_repeats=3, random_state=SEED, n_jobs=1
            )
            for c, v in zip(xs.columns, r.importances_mean, strict=True):
                out.setdefault(str(c), {})[key] = float(v)
    rows = [
        {
            "feature": c,
            "real": round(v.get("real", 0.0), 5),
            "synthetic": round(v.get("synthetic", 0.0), 5),
        }
        for c, v in out.items()
    ]
    rows.sort(key=lambda r: -r["real"])
    return rows[:TOP_FEATURES]


def _rating(retained: float) -> str:
    if retained >= 0.95:
        return "excellent"
    if retained >= 0.85:
        return "good"
    if retained >= 0.70:
        return "fair"
    return "weak"


def explain_performance(result: dict[str, Any]) -> list[str]:
    """Plain-language reading of the numbers (no values from the data, only metrics)."""
    task, pm = result["task"], result["primary_metric"]
    best = result["best"]
    name = LABELS.get(best["name"], best["name"])
    lines = []
    if task == "classification":
        lines.append(
            f"On real hold-out rows the best model ({name}) reaches {pm.upper().replace('_', '-')} "
            f"{best['real_score']:.3f} when trained on real data and {best['synthetic_score']:.3f} "
            "when trained only on the synthetic data."
        )
    else:
        lines.append(
            f"On real hold-out rows the best model ({name}) reaches R² {best['real_score']:.3f} "
            f"trained on real data and {best['synthetic_score']:.3f} trained on synthetic data."
        )
    r = best["retained"]
    lines.append(
        f"The synthetic data keeps {r * 100:.0f}% of the real data's predictive value "
        f"({_rating(r)}). {'Models built on it can stand in for real-data models for this task.' if r >= 0.85 else 'Expect noticeably worse models than with real data; try a more accurate preset or more rows.'}"  # noqa: E501
    )
    if task == "classification":
        real_best = next(m for m in result["models"] if m["name"] == best["name"])
        if real_best["real"].get("recall", 1) < 0.5 and result.get("positive_label") is not None:
            lines.append(
                "Recall on the rare class is low: the model misses many true positives. "
                "Consider balancing the classes (step 3) or choosing a threshold."
            )
    if result.get("tuning"):
        t = result["tuning"]
        lines.append(
            f"Hyperparameter search on {LABELS.get(t['model'], t['model'])} moved the real-data "
            f"score from {t['real_before']:.3f} to {t['real_after']:.3f}."
        )
    lines.append(
        "This describes usefulness only. Whether the data is safe to share is decided by the "
        "privacy gate, not by these scores."
    )
    return lines


def train_compare(
    real: pd.DataFrame,
    synthetic: pd.DataFrame,
    target: str,
    tune: bool = False,
    seed: int = SEED,
) -> dict[str, Any]:
    """Train every model on real-train and on synthetic, test both on the real hold-out."""
    if target not in real.columns or target not in synthetic.columns:
        raise ValueError("The target column must be in both the real and the synthetic table.")
    task = task_for(real[target])
    if task is None:
        raise ValueError("This column cannot be used as a target (too few or too many values).")
    cols = [c for c in real.columns if c in synthetic.columns]
    real, synthetic = prepare_frame(real[cols]), prepare_frame(synthetic[cols])
    real = real.dropna(subset=[target]).reset_index(drop=True)
    synthetic = synthetic.dropna(subset=[target]).reset_index(drop=True)
    feats = [c for c in cols if c != target]
    if not feats:
        raise ValueError("Need at least one feature column besides the target.")

    from sklearn.model_selection import train_test_split

    strat = None
    if task == "classification" and int(real[target].astype(str).value_counts().min()) >= 2:
        strat = real[target].astype(str)
    r_train, r_test = train_test_split(
        real, test_size=HOLDOUT_SHARE, random_state=seed, stratify=strat
    )
    classes_list: list[str] = []
    positive = 1
    if task == "classification":
        counts = r_train[target].astype(str).value_counts()
        classes_list = sorted(counts.index)
        if len(classes_list) > 10:
            raise ValueError("Too many classes for the studio (at most 10).")
        index = {c: i for i, c in enumerate(classes_list)}
        positive = index[str(counts.idxmin())] if len(classes_list) == 2 else 1
        synthetic = synthetic[synthetic[target].astype(str).isin(index)]
        if synthetic[target].nunique() < len(classes_list):
            raise ValueError("The synthetic table is missing some classes of the target.")

        def enc(s: pd.Series) -> np.ndarray:
            return s.astype(str).map(index).to_numpy()
    else:

        def enc(s: pd.Series) -> np.ndarray:
            return s.astype(float).to_numpy()

    xr, yr = r_train[feats], enc(r_train[target])
    xs, ys = synthetic[feats], enc(synthetic[target])
    xt, yt = r_test[feats].reset_index(drop=True), enc(r_test[target])
    n_cls = len(classes_list)
    pm = primary_metric(task, n_cls)

    def build(name: str, est: Any, x: pd.DataFrame) -> Pipeline:
        return Pipeline([("pre", _preprocessor(x)), ("model", est)])

    rows, fitted = [], {}
    for name, est in _estimators(task, min(len(xr), len(xs))).items():
        try:
            pr = build(name, est, xr)
            ps = build(name, _clone_with(est, None), xs)
            mr, pred_r, proba_r = _fit_eval(pr, xr, yr, xt, yt, task, n_cls, positive)
            ms, pred_s, proba_s = _fit_eval(ps, xs, ys, xt, yt, task, n_cls, positive)
        except Exception:  # one failing model must not sink the comparison
            continue
        a, b = mr.get(pm, float("nan")), ms.get(pm, float("nan"))
        retained = float(b / a) if a and np.isfinite(a) and np.isfinite(b) and a > 0 else 0.0
        rows.append(
            {
                "name": name,
                "label": LABELS[name],
                "real": {k: round(v, 4) for k, v in mr.items()},
                "synthetic": {k: round(v, 4) for k, v in ms.items()},
                "retained": round(retained, 4),
                "tuned": False,
            }
        )
        fitted[name] = (pr, ps, pred_r, pred_s, proba_r, proba_s, est)
    if not rows:
        raise ValueError("No model could be trained on this table.")
    rows.sort(key=lambda r: -(r["real"].get(pm) or 0))
    best_name = rows[0]["name"]

    tuning = None
    if tune and best_name in PARAM_SPACES:
        est = fitted[best_name][6]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                search = RandomizedSearchCV(
                    build(best_name, _clone_with(est, None), xr),
                    PARAM_SPACES[best_name],
                    n_iter=min(
                        TUNE_ITER, int(np.prod([len(v) for v in PARAM_SPACES[best_name].values()]))
                    ),
                    cv=3,
                    scoring=_scoring(task, n_cls),
                    random_state=seed,
                    n_jobs=1,
                )
                search.fit(xr, yr)
            params = search.best_params_
            pr = build(best_name, _clone_with(est, params), xr)
            ps = build(best_name, _clone_with(est, params), xs)
            mr, pred_r, proba_r = _fit_eval(pr, xr, yr, xt, yt, task, n_cls, positive)
            ms, pred_s, proba_s = _fit_eval(ps, xs, ys, xt, yt, task, n_cls, positive)
            before = rows[0]["real"].get(pm) or 0.0
            if (mr.get(pm) or 0) >= before:
                a, b = mr.get(pm, 0.0), ms.get(pm, 0.0)
                rows[0].update(
                    {
                        "real": {k: round(v, 4) for k, v in mr.items()},
                        "synthetic": {k: round(v, 4) for k, v in ms.items()},
                        "retained": round(float(b / a) if a > 0 else 0.0, 4),
                        "tuned": True,
                    }
                )
                fitted[best_name] = (pr, ps, pred_r, pred_s, proba_r, proba_s, est)
            tuning = {
                "model": best_name,
                "params": {k.removeprefix("model__"): v for k, v in params.items()},
                "real_before": round(float(before), 4),
                "real_after": round(float(mr.get(pm, 0.0)), 4),
                "applied": bool(rows[0]["tuned"]),
            }
        except Exception:
            tuning = None

    pr, ps, pred_r, pred_s, proba_r, proba_s, _ = fitted[best_name]
    best = {
        "name": best_name,
        "label": LABELS[best_name],
        "real_score": rows[0]["real"].get(pm),
        "synthetic_score": rows[0]["synthetic"].get(pm),
        "retained": rows[0]["retained"],
        "rating": _rating(rows[0]["retained"]),
    }
    result: dict[str, Any] = {
        "task": task,
        "target": target,
        "primary_metric": pm,
        "classes": classes_list,
        "positive_label": classes_list[positive]
        if task == "classification" and n_cls == 2
        else None,
        "rows": {
            "real_train": int(len(xr)),
            "synthetic_train": int(len(xs)),
            "real_test": int(len(xt)),
        },
        "features": feats,
        "models": rows,
        "best": best,
        "tuning": tuning,
        "curves": None,
        "confusion": None,
        "regression_scatter": None,
        "importance": None,
        "shap": None,
    }
    if task == "classification":
        result["confusion"] = {
            "labels": classes_list,
            "real": confusion_matrix(yt, pred_r, labels=range(n_cls)).tolist(),
            "synthetic": confusion_matrix(yt, pred_s, labels=range(n_cls)).tolist(),
        }
        if n_cls == 2:
            truth = (yt == positive).astype(int)
            result["curves"] = {
                kind: {
                    "real": _curve(truth, proba_r[:, positive], kind),
                    "synthetic": _curve(truth, proba_s[:, positive], kind),
                }
                for kind in ("roc", "pr")
            }
    else:
        k = min(len(yt), 200)
        result["regression_scatter"] = {
            "actual": [round(float(v), 4) for v in yt[:k]],
            "real": [round(float(v), 4) for v in pred_r[:k]],
            "synthetic": [round(float(v), 4) for v in pred_s[:k]],
        }
    try:
        result["importance"] = {
            "metric": _scoring(task, n_cls),
            "rows": _permutation(pr, ps, xt, yt, _scoring(task, n_cls)),
        }
    except Exception:
        result["importance"] = None
    result["shap"] = _shap_rows(pr, xt, best_name)
    result["explanation"] = explain_performance(result)
    result["recommendation"] = recommend_models(result)
    return result


def recommend_models(result: dict[str, Any]) -> list[dict[str, str]]:
    """Which model to use and why, from the measured scores only."""
    pm = result["primary_metric"]
    models = result["models"]
    out = []
    top = models[0]
    out.append(
        {
            "model": top["label"],
            "why": f"Highest {pm.upper().replace('_', '-')} on real hold-out rows "
            f"({top['real'].get(pm)}).",
        }
    )
    synth_top = max(models, key=lambda m: m["synthetic"].get(pm) or 0)
    if synth_top["name"] != top["name"]:
        out.append(
            {
                "model": synth_top["label"],
                "why": "Best when trained only on the synthetic data "
                f"({synth_top['synthetic'].get(pm)}); prefer it if you will not use real data.",
            }
        )
    simple = next(
        (m for m in models if m["name"] in {"logistic_regression", "ridge"}),
        None,
    )
    if simple and simple["name"] != top["name"]:
        gap = (top["real"].get(pm) or 0) - (simple["real"].get(pm) or 0)
        if gap < 0.02:
            out.append(
                {
                    "model": simple["label"],
                    "why": f"Within {gap:.3f} of the best and easier to explain.",
                }
            )
    return out


def fit_final(
    synthetic: pd.DataFrame, target: str, model_name: str, params: dict[str, Any] | None = None
) -> tuple[Pipeline, dict[str, Any]]:
    """Fit the chosen model on the synthetic table for export. Returns (pipeline, info)."""
    task = task_for(synthetic[target])
    if task is None:
        raise ValueError("This column cannot be used as a target.")
    data = prepare_frame(synthetic).dropna(subset=[target])
    feats = [c for c in data.columns if c != target]
    est = _estimators(task, len(data)).get(model_name)
    if est is None:
        raise ValueError("Unknown model.")
    classes = sorted(data[target].astype(str).unique()) if task == "classification" else []
    y = (
        data[target].astype(str).map({c: i for i, c in enumerate(classes)}).to_numpy()
        if task == "classification"
        else data[target].astype(float).to_numpy()
    )
    pipe = Pipeline([("pre", _preprocessor(data[feats])), ("model", _clone_with(est, params))])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pipe.fit(data[feats], y)
    return pipe, {"task": task, "features": feats, "classes": classes}
