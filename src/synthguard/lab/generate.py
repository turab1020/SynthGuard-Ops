"""Multi-candidate generation for the Dataset Lab: generate, audit, gate, rank, decide.

1. Dates are encoded as numbers; the table is split into train and a 30 % real hold-out.
2. Each preset candidate (engine, ε, fixed seed) is generated from train only, within a time
   budget (the recommended candidate runs first; later ones are skipped when time runs out).
3. Every candidate is audited (evaluate.audit_candidate) and gated (gates.privacy_gate,
   gates.utility_gate).
4. Ranking: ONLY candidates that pass the privacy gate are eligible, ordered by
   selection_score = 0.5 * fidelity + 0.5 * min(TSTR/TRTR, 1) (fidelity alone without a
   target), ties broken by the lower MIA AUC. A privacy failure can never win on utility.
5. Verdict: REJECTED (no eligible candidate), APPROVED_WITH_WARNINGS (chosen candidate fails
   the utility gate) or APPROVED, with plain-language reasons and fix suggestions.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import pandas as pd

from synthguard.lab.datetimes import datetime_columns, decode_datetimes, encode_datetimes
from synthguard.lab.evaluate import audit_candidate, split_holdout
from synthguard.lab.gates import privacy_gate, utility_gate
from synthguard.lab.imbalance import BALANCE_METHODS, balance_training, class_balance
from synthguard.lab.pii import detect_pii
from synthguard.lab.presets import DEFAULT_PRESET, preset
from synthguard.lab.profile import profile_dataframe
from synthguard.lab.recommend import recommend_engine, sensitive_columns
from synthguard.lab.target import task_for
from synthguard.serving.custom_synth import (
    MAX_ROWS,
    generate_synthetic_copula,
    generate_synthetic_dp_copula,
)

TIME_BUDGET_S = 25.0  # whole request; keeps the UI wait under 30 s
SAMPLE_ROWS = 10
APPROVED, WARNINGS, REJECTED = "APPROVED", "APPROVED_WITH_WARNINGS", "REJECTED"
MAX_FIX_COLUMNS = 5


def _generate(engine: str, train: pd.DataFrame, n_rows: int, epsilon: float | None, seed: int):
    if engine == "copula":
        return generate_synthetic_copula(train, n_rows, seed=seed)
    if engine == "dp_copula":
        return generate_synthetic_dp_copula(train, n_rows, epsilon=float(epsilon), seed=seed)
    raise ValueError("This engine is not available in the interactive Dataset Lab.")


def ordered_candidates(specs: list[dict], recommendation: dict) -> list[dict]:
    """Preset candidates with the recommended (engine, ε) first, so it runs before any cut-off."""
    lead = (recommendation["engine"], recommendation["epsilon"])
    first = [s for s in specs if (s["engine"], s["epsilon"]) == lead]
    rest = [s for s in specs if (s["engine"], s["epsilon"]) != lead]
    if not first:  # recommendation outside the preset: add it with the first slot's seed
        first = [{"engine": lead[0], "epsilon": lead[1], "seed": specs[0]["seed"]}]
        rest = rest[:-1] if len(rest) >= len(specs) else rest
    return [*first, *rest]


def selection_score(metrics: dict[str, Any]) -> float:
    """0.5 * fidelity + 0.5 * min(TSTR/TRTR, 1); fidelity alone when there is no target."""
    fid = float(metrics["overall_fidelity_score"])
    ratio = metrics.get("utility_ratio")
    if ratio is None:
        return round(fid, 6)
    return round(0.5 * fid + 0.5 * min(float(ratio), 1.0), 6)


def rank_candidates(candidates: list[dict]) -> dict | None:
    """Set `eligible` and `rank` on each candidate; return the winner or None.

    Only candidates that ran and passed the privacy gate are ranked."""
    for c in candidates:
        c["eligible"] = c["status"] == "ok" and c["privacy_gate"]["passed"]
        c["rank"] = None
    pool = sorted(
        (c for c in candidates if c["eligible"]),
        key=lambda c: (-c["score"], c["metrics"]["mia_auc"], c["id"]),
    )
    for i, c in enumerate(pool, start=1):
        c["rank"] = i
    return pool[0] if pool else None


def _explain(check: dict) -> str:
    v, t = check["value"], check["threshold"]
    key = check["check"]
    if key == "max_mia_auc":
        return (
            f"Membership-inference AUC is {v:.3f} (limit {t:.2f}): an attacker can tell, better "
            "than chance, which real people were used to build the synthetic data."
        )
    if key == "max_exact_match_rate":
        return f"{v:.1%} of synthetic rows are exact copies of real rows (limit {t:.1%})."
    if key == "min_dcr_ratio":
        return (
            f"Synthetic rows sit closer to the real training rows than unseen real rows do "
            f"(distance ratio {v:.2f}, needs ≥ {t:.2f}), a sign of copying."
        )
    if key == "max_identifier_columns":
        return (
            f"{v} column(s) are direct identifiers or personal data. The engines reuse category "
            "values, so real names, emails or IDs would appear in the output."
        )
    if key == "epsilon_range":
        return f"ε = {v} is outside the allowed range {t[0]:g}–{t[1]:g}."
    if key == "min_fidelity":
        return f"Fidelity is {v:.0%} (needs ≥ {t:.0%}): column distributions differ from the data."
    return (
        f"A model trained on synthetic data reaches {v:.0%} of the score of one trained on real "
        f"data (needs ≥ {t:.0%})."
    )


def _privacy_fixes(failed: set[str], sensitive: list[str], high_card: list[str]) -> list[str]:
    fixes = [f"Drop column '{c}' in step 2 (Profile & Clean)." for c in sensitive[:MAX_FIX_COLUMNS]]
    if failed & {"max_mia_auc", "min_dcr_ratio"}:
        fixes.append("Choose 'Safer': a lower ε adds more noise, so records are harder to match.")
        fixes += [
            f"Drop or group the high-cardinality column '{c}'; rare values single people out."
            for c in high_card[:MAX_FIX_COLUMNS]
        ]
    if "max_exact_match_rate" in failed:
        fixes.append(
            "Lower ε ('Safer'), or add more varied columns: with few distinct combinations, "
            "synthetic rows repeat real rows by chance."
        )
    if "epsilon_range" in failed:
        fixes.append("Pick a privacy budget inside the allowed ε range.")
    return list(dict.fromkeys(fixes))


def verdict(
    candidates: list[dict],
    chosen: dict | None,
    sensitive: list[str],
    high_card: list[str],
    imbalanced: bool,
) -> dict[str, Any]:
    """APPROVED / APPROVED_WITH_WARNINGS / REJECTED with reasons and fix suggestions."""
    ran = [c for c in candidates if c["status"] == "ok"]
    if chosen is None:
        if not ran:
            return {
                "status": REJECTED,
                "reasons": ["No candidate could be generated for this table."],
                "fixes": ["Check step 2 for empty or constant columns and try again."],
                "candidate_id": None,
            }
        closest = min(
            ran,
            key=lambda c: (
                sum(not k["passed"] for k in c["privacy_gate"]["checks"]),
                c["metrics"]["mia_auc"],
            ),
        )
        failed = [k for k in closest["privacy_gate"]["checks"] if not k["passed"]]
        reasons = [
            f"None of the {len(ran)} candidates passed the privacy gate, so nothing is released. "
            f"Closest: {closest['label']}."
        ]
        reasons += [_explain(k) for k in failed]
        fixes = _privacy_fixes({k["check"] for k in failed}, sensitive, high_card)
        return {
            "status": REJECTED,
            "reasons": reasons,
            "fixes": fixes,
            "candidate_id": closest["id"],
        }

    m = chosen["metrics"]
    reasons = [
        f"Chosen: {chosen['label']}, the best of {len(ran)} candidate(s) that passed privacy.",
        f"Privacy gate passed: MIA AUC {m['mia_auc']:.3f}, {m['exact_match_rate']:.1%} exact "
        f"copies, distance ratio {m['dcr_ratio']:.2f}.",
    ]
    failed_util = [k for k in chosen["utility_gate"]["checks"] if not k["passed"]]
    skipped_util = [k for k in chosen["utility_gate"]["checks"] if not k["applicable"]]
    if not failed_util:
        if m.get("utility_ratio") is not None and not skipped_util:
            reasons.append(
                f"Utility gate passed: the synthetic-trained model reaches "
                f"{m['utility_ratio']:.0%} of the real-trained one "
                f"(TSTR {m['tstr']:.3f} vs TRTR {m['trtr']:.3f})."
            )
        else:
            reasons.append(f"Utility gate passed: fidelity {m['overall_fidelity_score']:.0%}.")
        reasons += [f"Note: utility ratio not judged, {k['note']}." for k in skipped_util]
        return {"status": APPROVED, "reasons": reasons, "fixes": [], "candidate_id": chosen["id"]}

    reasons += [_explain(k) for k in failed_util]
    fixes = ["Choose 'More accurate' (higher ε) to keep more detail."]
    if any(k["check"] == "min_utility_ratio" for k in failed_util):
        fixes.append("In step 2, drop ID-like or leaky columns and fix outliers, then retry.")
        if imbalanced:
            fixes.append("The target is imbalanced: try 'Balance classes' in step 3.")
    if any(k["check"] == "min_fidelity" for k in failed_util):
        fixes.append("Clip outliers in step 2; extreme values distort the fitted distributions.")
    return {"status": WARNINGS, "reasons": reasons, "fixes": fixes, "candidate_id": chosen["id"]}


def run_generation(
    df: pd.DataFrame,
    target: str | None,
    capabilities: dict[str, Any],
    preset_name: str = DEFAULT_PRESET,
    n_rows: int | None = None,
    balance: str | None = None,
    seed: int = 0,
    time_budget: float = TIME_BUDGET_S,
    clock: Callable[[], float] = time.perf_counter,
) -> dict[str, Any]:
    """Generate the preset's candidates, audit and gate them, rank, and return the verdict."""
    start = clock()
    p = preset(preset_name)
    if target is not None and target not in df.columns:
        raise ValueError("The selected target column is not in the table.")
    if target is not None and task_for(df[target]) is None:
        raise ValueError("The selected target has fewer than 2 values, so it cannot be predicted.")
    if balance is not None and balance not in BALANCE_METHODS:
        raise ValueError(f"Unknown balancing method. Choose from {list(BALANCE_METHODS)}.")
    n_out = int(n_rows or len(df))
    if not 1 <= n_out <= MAX_ROWS:
        raise ValueError(f"Rows to generate must be between 1 and {MAX_ROWS}.")

    profile = profile_dataframe(df)
    pii = detect_pii(df)
    sensitive = sensitive_columns(profile, pii)
    high_card = [c["name"] for c in profile["column_profiles"] if "high_cardinality" in c["flags"]]
    recommendation = recommend_engine(profile, capabilities, pii, preset_name)
    notes: list[str] = []

    dates = [c for c in datetime_columns(df) if c != target]
    encoded, date_meta = encode_datetimes(df, dates)
    if dates:
        notes.append(f"{len(dates)} date column(s) were generated as dates, not as categories.")
    train, holdout = split_holdout(encoded, target, seed)
    notes.append(
        f"Generators saw {len(train):,} training rows; {len(holdout):,} real rows were held out "
        "to test privacy (membership inference) and utility (TSTR vs TRTR)."
    )
    balance_info = None
    imbalanced = bool(target and (class_balance(df, target).get("imbalanced")))
    fit_on = train
    if balance and target:
        fit_on, balance_info = balance_training(train, target, method=balance, seed=seed)
        if len(fit_on) > MAX_ROWS:
            fit_on = fit_on.sample(MAX_ROWS, random_state=seed).reset_index(drop=True)
        notes.append(
            f"Classes balanced with {balance} before generation ({balance_info['rows_before']:,}"
            f" → {balance_info['rows_after']:,} rows). Balanced rows are built from the few real "
            "minority rows, so they sit closer to those people; the privacy gate checks this."
        )

    candidates: list[dict] = []
    for i, spec in enumerate(ordered_candidates(p["candidates"], recommendation)):
        eps = spec["epsilon"]
        cand = {
            "id": f"c{i + 1}",
            "engine": spec["engine"],
            "epsilon": eps,
            "seed": spec["seed"],
            "label": f"{spec['engine']}" + (f" ε={eps:g}" if eps is not None else ""),
            "recommended": i == 0,
        }
        if candidates and clock() - start > time_budget:
            cand.update(status="skipped", message="Skipped: the time budget was used up.")
            candidates.append(cand)
            continue
        t0 = clock()
        try:
            synth = _generate(spec["engine"], fit_on, n_out, eps, spec["seed"])
            metrics = audit_candidate(train, holdout, synth, target, seed)
        except (ValueError, RuntimeError, MemoryError, ArithmeticError):
            cand.update(status="error", message="This engine failed on this table.")
            candidates.append(cand)
            continue
        cand.update(
            status="ok",
            seconds=round(clock() - t0, 3),
            metrics=metrics,
            privacy_gate=privacy_gate(
                metrics, spec["engine"], eps, len(sensitive), p["thresholds"]
            ),
            utility_gate=utility_gate(metrics, p["thresholds"]),
            score=selection_score(metrics),
            _synth=synth,
        )
        candidates.append(cand)
    skipped = sum(c["status"] == "skipped" for c in candidates)
    if skipped:
        notes.append(f"{skipped} candidate(s) skipped to stay within {time_budget:g} s.")

    chosen = rank_candidates(candidates)
    result_verdict = verdict(candidates, chosen, sensitive, high_card, imbalanced)
    body: dict[str, Any] = {
        "preset": {k: p[k] for k in ("name", "label", "summary", "epsilon")},
        "thresholds": p["thresholds"],
        "recommendation": recommendation,
        "target": target,
        "rows_generated": n_out,
        "split_seed": seed,
        "balance": balance_info,
        "notes": notes,
        "chosen": chosen["id"] if chosen else None,
        "verdict": result_verdict,
        "csv_content": None,
        "sample_rows": [],
    }
    if chosen is not None:
        out = decode_datetimes(chosen["_synth"], date_meta)
        body["csv_content"] = out.to_csv(index=False)
        body["sample_rows"] = out.head(SAMPLE_ROWS).astype(object).where(out.notna(), None)
        body["sample_rows"] = body["sample_rows"].to_dict(orient="records")
    for c in candidates:
        c.pop("_synth", None)
    body["candidates"] = candidates
    body["seconds"] = round(clock() - start, 3)
    return body
