"""Offline, rule-based data & model assistant (no API key, nothing leaves the machine).

`answer` reads a small context built by the UI (health, verdict, AutoML result, last error) and
returns a plain-language reply plus suggested follow-up questions. It only restates measured
results and standard guidance; it never invents numbers.
"""

from __future__ import annotations

from typing import Any

SUGGESTIONS = (
    "Why did privacy fail?",
    "How good is my data?",
    "Which model should I use?",
    "How useful is the synthetic data?",
    "What should I do next?",
)

INTENTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("error", ("error", "failed", "not working", "crash", "problem", "wrong")),
    ("privacy", ("privacy", "reject", "leak", "mia", "memor", "exact match", "gate", "safe")),
    ("quality", ("quality", "health", "missing", "duplicate", "outlier", "clean", "good is my")),
    ("target", ("target", "predict", "classification", "regression", "task")),
    ("features", ("feature", "encod", "scal", "select", "correlat")),
    ("model", ("model", "algorithm", "best", "xgboost", "forest", "recommend")),
    ("utility", ("useful", "utility", "accuracy", "retain", "performance", "tstr", "score")),
    ("generation", ("generat", "preset", "epsilon", "engine", "tvae", "ctgan", "rows")),
    ("export", ("export", "download", "report", "notebook", "pdf", "script", "project")),
    ("next", ("next", "what should", "help", "start", "how do")),
)


def _intent(question: str) -> str:
    q = question.lower()
    for name, words in INTENTS:
        if any(w in q for w in words):
            return name
    return "next"


def _bullets(items: list[str]) -> str:
    return "\n".join(f"- {i}" for i in items)


def _privacy(ctx: dict[str, Any]) -> str:
    v = ctx.get("verdict")
    if not v:
        return (
            "No privacy result yet. Run Generate & Audit in CSV Studio: each candidate is "
            "attacked with a membership-inference test and checked for exact copies of real "
            "rows. Only candidates that pass the privacy gate can be released."
        )
    out = f"Verdict: **{v.get('status')}**.\n" + _bullets(v.get("reasons", [])[:4])
    if v.get("fixes"):
        out += "\n\nWhat to try:\n" + _bullets(v["fixes"][:4])
    out += (
        "\n\nThese checks are empirical risk estimates, not proof of safety; "
        "only the differentially private engines carry a mathematical ε guarantee."
    )
    return out


def _quality(ctx: dict[str, Any]) -> str:
    h = ctx.get("health")
    if not h:
        return "Upload a CSV and open Profile & Clean to get a health score and issue list."
    issues = h.get("issues", [])[:5]
    out = f"Dataset health is **{h.get('score')}/100 (grade {h.get('grade')})**."
    if issues:
        out += "\nTop issues:\n" + _bullets(
            [f"{i.get('message')} Fix: {i.get('suggested_fix')}" for i in issues]
        )
    else:
        out += " No issues were flagged."
    return out


def _target(ctx: dict[str, Any]) -> str:
    t = ctx.get("target")
    task = ctx.get("task")
    if not t:
        return (
            "Pick the column you want to predict. Few distinct values means classification; "
            "a continuous number means regression. Profile & Clean suggests likely targets."
        )
    return (
        f"Your target is **{t}**"
        + (f", a **{task}** task." if task else ".")
        + " Check the leakage warnings in Profile & Clean: a column that nearly equals the "
        "target makes scores look better than they are."
    )


def _features(ctx: dict[str, Any]) -> str:
    return (
        "Open ML Studio → Features and press Analyse. It suggests date splits, log transforms "
        "for skewed numbers, frequency encoding for high-cardinality categories, columns to "
        "drop (constant, identifier-like, redundant, low-value) and a train/test split "
        "strategy. Encoding and scaling are applied automatically during AutoML."
    )


def _model(ctx: dict[str, Any]) -> str:
    r = ctx.get("training")
    if not r:
        return "Train models first (ML Studio → AutoML); the recommendation comes from the scores."
    best = r["best"]
    out = (
        f"Best on real hold-out rows: **{best['label']}** "
        f"({r['primary_metric'].upper().replace('_', '-')} {best['real_score']})."
    )
    recs = r.get("recommendation") or []
    if len(recs) > 1:
        out += "\n" + _bullets([f"{x['model']}: {x['why']}" for x in recs[1:]])
    return out


def _utility(ctx: dict[str, Any]) -> str:
    r = ctx.get("training")
    if not r:
        v = ctx.get("verdict") or {}
        return "Run AutoML to compare models trained on real vs synthetic data. " + (
            "The generation audit also reports a utility ratio per candidate." if v else ""
        )
    return "\n".join(r.get("explanation", []))


def _generation(ctx: dict[str, Any]) -> str:
    return (
        "Safer uses a stronger privacy budget (lower ε) and may lose detail; More accurate keeps "
        "more detail but sits closer to real rows. Balanced is the default. Three candidates are "
        "generated, audited against a real hold-out, gated for privacy first, then ranked by "
        "utility. TVAE/CTGAN-style engines appear when the local deep-learning stack is installed."
    )


def _export(ctx: dict[str, Any]) -> str:
    return (
        "ML Studio → Reports & export gives the synthetic CSV, a PDF report and a project zip "
        "(synthetic data, a trained model, train.py, predict.py, notebook, requirements). CSV "
        "Studio → Compare & Report also offers an HTML report with provenance and a bundle. "
        "No real rows are included."
    )


def _error(ctx: dict[str, Any]) -> str:
    e = ctx.get("error")
    if not e:
        return "No error is recorded right now. Paste the message you see and ask again."
    low = str(e).lower()
    tips = []
    if "rows" in low:
        tips.append("Keep the table between 20 and 5,000 rows.")
    if "column" in low:
        tips.append("Check the column limit (100) and that names are not empty.")
    if "target" in low:
        tips.append("Choose a target with 2–10 classes (classification) or a numeric column.")
    if "class" in low:
        tips.append("The synthetic table lost a class; try 'More accurate' or balance classes.")
    if "timeout" in low or "connection" in low:
        tips.append("The API may be busy or stopped; press Reconnect in the sidebar.")
    return f"The last error was: _{e}_\n" + (_bullets(tips) if tips else "Try re-running the step.")


def _next(ctx: dict[str, Any]) -> str:
    steps = []
    if not ctx.get("health"):
        steps.append("Upload a CSV (or load a demo dataset) in CSV Studio.")
    elif not ctx.get("verdict"):
        steps.append("Clean the data, pick a target, then Generate & Audit.")
    elif not ctx.get("training"):
        steps.append("Open ML Studio → AutoML and train models on real vs synthetic data.")
    else:
        steps.append("Review Explain, then export the report and project.")
    steps.append("Use the question buttons below for explanations at any step.")
    return _bullets(steps)


HANDLERS = {
    "error": _error,
    "privacy": _privacy,
    "quality": _quality,
    "target": _target,
    "features": _features,
    "model": _model,
    "utility": _utility,
    "generation": _generation,
    "export": _export,
    "next": _next,
}


def answer(question: str, context: dict[str, Any] | None = None) -> dict[str, Any]:
    """Reply to `question` using `context` (health, verdict, training, target, task, error)."""
    q = (question or "").strip()
    if not q:
        raise ValueError("Ask a question first.")
    intent = _intent(q)
    return {
        "intent": intent,
        "answer": HANDLERS[intent](context or {}),
        "suggestions": list(SUGGESTIONS),
    }
