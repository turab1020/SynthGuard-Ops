"""Real-vs-synthetic fidelity as compact JSON: binned histograms and aggregates, never rows.

Per column: similarity (1 - KS statistic for numbers and dates, 1 - total variation distance for
categories), missing shares and a small histogram. Plus a correlation-difference matrix, the
class distribution of the target and the worst columns.

Disclosure limits, so the JSON (and the report built from it) cannot single out a person:
- numeric/date bins span the 1st-99th percentile of the real data with open-ended end bins,
  so exact minima and maxima (often one person's value) are not shown;
- categories with fewer than RARE_LEVEL real rows are merged into one "rare" bucket.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from synthguard.lab.profile import CATEGORICAL, CONSTANT, DATETIME, IDENTIFIER, NUMERIC, column_kind

BINS = 12  # inner bins between the 1st and 99th percentile (+ 2 open-ended bins)
TOP_LEVELS = 12  # categories shown per column; the rest become "other"
RARE_LEVEL = 5  # categories with fewer real rows are merged (never shown by name)
MAX_CORR_COLUMNS = 15
WORST_COLUMNS = 5
RARE_LABEL = "(rare levels)"
OTHER_LABEL = "(other levels)"
DAY_NS = 86_400 * 10**9
SKIP = "skip"


def _as_days(s: pd.Series) -> pd.Series:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parsed = pd.to_datetime(s, errors="coerce", format="mixed")
    return (parsed.dropna().astype("int64") // DAY_NS).astype("float64")


def _fmt_edge(x: float, kind: str) -> str:
    if kind == DATETIME:
        return f"{pd.Timestamp(int(round(x)), unit='D'):%Y-%m-%d}"
    for scale, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "k")):
        if abs(x) >= scale:
            return f"{x / scale:.3g}{suffix}"
    return f"{x:.3g}"


def _numeric_hist(real: pd.Series, synth: pd.Series, kind: str) -> dict[str, Any]:
    lo, hi = np.percentile(real, [1, 99])
    if not hi > lo:
        lo, hi = float(real.min()), float(real.max()) + 1e-9
    inner = np.linspace(lo, hi, BINS + 1)
    edges = np.concatenate(([-np.inf], inner, [np.inf]))
    r = np.histogram(real, bins=edges)[0] / max(len(real), 1)
    s = np.histogram(synth, bins=edges)[0] / max(len(synth), 1)
    labels = [f"< {_fmt_edge(inner[0], kind)}"]
    labels += [
        f"{_fmt_edge(a, kind)} – {_fmt_edge(b, kind)}"
        for a, b in zip(inner[:-1], inner[1:], strict=True)
    ]
    labels.append(f"≥ {_fmt_edge(inner[-1], kind)}")
    return {"labels": labels, "real": np.round(r, 4).tolist(), "synthetic": np.round(s, 4).tolist()}


def _category_hist(real: pd.Series, synth: pd.Series) -> dict[str, Any]:
    r_counts = real.value_counts()
    common = [k for k, c in r_counts.items() if c >= RARE_LEVEL][:TOP_LEVELS]
    rare = {k for k, c in r_counts.items() if c < RARE_LEVEL}
    r_share = real.value_counts(normalize=True)
    s_share = synth.value_counts(normalize=True)
    labels, rv, sv = [], [], []
    for k in common:
        labels.append(str(k))
        rv.append(float(r_share.get(k, 0.0)))
        sv.append(float(s_share.get(k, 0.0)))
    rare_r = float(r_share[r_share.index.isin(rare)].sum())
    rare_s = float(s_share[s_share.index.isin(rare)].sum())
    other_r = max(0.0, 1.0 - sum(rv) - rare_r)
    other_s = max(0.0, 1.0 - sum(sv) - rare_s)
    for label, a, b in ((OTHER_LABEL, other_r, other_s), (RARE_LABEL, rare_r, rare_s)):
        if a > 1e-9 or b > 1e-9:
            labels.append(label)
            rv.append(a)
            sv.append(b)
    return {
        "labels": labels,
        "real": np.round(rv, 4).tolist(),
        "synthetic": np.round(sv, 4).tolist(),
    }


def column_fidelity(real: pd.Series, synth: pd.Series, kind: str) -> dict[str, Any]:
    """Similarity, missing shares and histogram for one column."""
    out: dict[str, Any] = {
        "column": str(real.name),
        "kind": kind,
        "missing_real": round(float(real.isna().mean()), 4),
        "missing_synthetic": round(float(synth.isna().mean()), 4),
    }
    if kind in {NUMERIC, DATETIME}:
        if kind == DATETIME:
            r, s = _as_days(real), _as_days(synth)
        else:
            r = pd.to_numeric(real, errors="coerce").dropna().astype("float64")
            s = pd.to_numeric(synth, errors="coerce").dropna().astype("float64")
        if r.empty or s.empty:
            return {**out, "metric": "ks", "similarity": 0.0, "histogram": None}
        ks = float(stats.ks_2samp(r, s).statistic)
        return {
            **out,
            "metric": "ks",
            "similarity": round(1 - ks, 4),
            "histogram": _numeric_hist(r.to_numpy(), s.to_numpy(), kind),
        }
    r = real.dropna().astype(str).str.strip()
    s = synth.dropna().astype(str).str.strip()
    p, q = r.value_counts(normalize=True), s.value_counts(normalize=True)
    cats = p.index.union(q.index)
    tvd = 0.5 * float((p.reindex(cats, fill_value=0) - q.reindex(cats, fill_value=0)).abs().sum())
    return {
        **out,
        "metric": "tvd",
        "similarity": round(1 - tvd, 4),
        "histogram": _category_hist(r, s),
    }


def _kinds(real: pd.DataFrame) -> dict[str, str]:
    """numeric / datetime / categorical per column; identifiers and constants are skipped."""
    mapping = {NUMERIC: NUMERIC, DATETIME: DATETIME, IDENTIFIER: SKIP, CONSTANT: SKIP}
    return {str(c): mapping.get(column_kind(real[c], len(real)), CATEGORICAL) for c in real.columns}


def correlation_difference(
    real: pd.DataFrame, synth: pd.DataFrame, kinds: dict[str, str]
) -> dict[str, Any] | None:
    """Pearson correlations (numbers and dates) for real and synthetic, and their difference."""
    cols = [c for c, k in kinds.items() if k in {NUMERIC, DATETIME} and c in synth.columns]
    cols = cols[:MAX_CORR_COLUMNS]
    if len(cols) < 2:
        return None

    def numeric(df: pd.DataFrame) -> pd.DataFrame:
        out = {}
        for c in cols:
            if kinds[c] == DATETIME:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    parsed = pd.to_datetime(df[c], errors="coerce", format="mixed")
                out[c] = parsed.astype("int64").where(parsed.notna()) / DAY_NS
            else:
                out[c] = pd.to_numeric(df[c], errors="coerce")
        return pd.DataFrame(out)

    r = numeric(real).corr().fillna(0.0).to_numpy()
    s = numeric(synth).corr().fillna(0.0).to_numpy()
    d = s - r
    off = ~np.eye(len(cols), dtype=bool)
    worst = np.unravel_index(np.argmax(np.abs(np.where(off, d, 0))), d.shape)
    return {
        "columns": cols,
        "real": np.round(r, 3).tolist(),
        "synthetic": np.round(s, 3).tolist(),
        "difference": np.round(d, 3).tolist(),
        "mean_abs_difference": round(float(np.abs(d[off]).mean()), 4),
        "max_abs_difference": round(float(np.abs(d[off]).max()), 4),
        "worst_pair": [cols[worst[0]], cols[worst[1]]],
        "truncated": len([c for c, k in kinds.items() if k in {NUMERIC, DATETIME}]) > len(cols),
    }


def compare(real: pd.DataFrame, synth: pd.DataFrame, target: str | None = None) -> dict[str, Any]:
    """Full fidelity comparison of a real and a synthetic table with the same columns."""
    kinds = _kinds(real)
    columns = [
        column_fidelity(real[c], synth[c], k)
        for c, k in kinds.items()
        if k != SKIP and c in synth.columns
    ]
    ks = [c["similarity"] for c in columns if c["metric"] == "ks"]
    tvd = [c["similarity"] for c in columns if c["metric"] == "tvd"]
    corr = correlation_difference(real, synth, kinds)
    parts = [np.mean(x) for x in (ks, tvd) if x]
    if corr:
        parts.append(1 - corr["mean_abs_difference"])
    class_dist = None
    if target and target in real.columns:
        tf = next((c for c in columns if c["column"] == target), None)
        if tf and tf["metric"] == "tvd":
            class_dist = {
                "target": target,
                **tf["histogram"],
                "max_share_difference": round(
                    max(
                        abs(a - b)
                        for a, b in zip(
                            tf["histogram"]["real"], tf["histogram"]["synthetic"], strict=True
                        )
                    ),
                    4,
                ),
            }
    worst = sorted(columns, key=lambda c: c["similarity"])[:WORST_COLUMNS]
    return {
        "columns": columns,
        "summary": {
            "numeric_ks_similarity": round(float(np.mean(ks)), 4) if ks else None,
            "categorical_tvd_similarity": round(float(np.mean(tvd)), 4) if tvd else None,
            "correlation_similarity": round(1 - corr["mean_abs_difference"], 4) if corr else None,
            "overall": round(float(np.mean(parts)), 4) if parts else None,
            "columns_compared": len(columns),
            "columns_skipped": sum(k == SKIP for k in kinds.values()),
        },
        "correlation": corr,
        "class_distribution": class_dist,
        "worst_columns": [
            {"column": c["column"], "metric": c["metric"], "similarity": c["similarity"]}
            for c in worst
        ],
    }
