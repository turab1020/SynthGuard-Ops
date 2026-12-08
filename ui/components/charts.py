"""Altair charts in the control-room palette: SHAP bars, distributions, DP curve, drift timeline."""

from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd

from components.theme import CREAM, GREEN_ACCENT, LINE, MUTED, RED_ACCENT, STEEL_LIGHT

COLORS = alt.Scale(domain=["towards >50K", "towards <=50K"], range=[CREAM, STEEL_LIGHT])
DIST_COLORS = alt.Scale(domain=["Real", "Synthetic"], range=[STEEL_LIGHT, CREAM])


def shap_chart(rows: pd.DataFrame) -> alt.LayerChart:
    """Horizontal SHAP bars: cream pushes towards >50K, blue towards <=50K."""
    lo, hi = min(rows["contribution"].min(), 0.0), max(rows["contribution"].max(), 0.0)
    pad = 0.3 * (hi - lo or 1.0)
    domain = [lo - (0.04 * (hi - lo or 1.0) if lo < 0 else 0), hi + pad]
    base_chart = alt.Chart(rows).encode(
        y=alt.Y(
            "feature:N",
            sort=None,
            title=None,
            axis=alt.Axis(
                labelExpr="datum.label == 'all other features' ? ['all other', 'features'] "
                ": split(datum.label, ' = ')",
                labelLimit=220,
                labelColor=CREAM,
                labelFontSize=12,
                labelPadding=10,
                labelLineHeight=15,
            ),
        )
    )
    bars = base_chart.mark_bar(height=18).encode(
        x=alt.X(
            "contribution:Q",
            title="contribution to log-odds of >50K",
            scale=alt.Scale(domain=domain, nice=False),
            axis=alt.Axis(gridColor=LINE, labelColor=MUTED, titleColor=MUTED, tickColor=LINE),
        ),
        color=alt.Color("direction:N", scale=COLORS, legend=None),
        tooltip=["feature", alt.Tooltip("contribution:Q", format="+.3f")],
    )
    text = {"x": "contribution:Q", "text": alt.Text("contribution:Q", format="+.3f")}
    pos = base_chart.mark_text(dx=6, align="left", color=CREAM, fontSize=11).encode(**text)
    neg = base_chart.mark_text(dx=6, align="left", color=CREAM, fontSize=11).encode(
        x=alt.datum(0), text=text["text"]
    )
    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=MUTED).encode(x="x:Q")
    return (
        alt.layer(
            bars,
            zero,
            pos.transform_filter("datum.contribution >= 0"),
            neg.transform_filter("datum.contribution < 0"),
        )
        .properties(height=max(160, 44 * len(rows)))
        .configure(background="transparent", font="JetBrains Mono")
        .configure_view(stroke=None)
        .configure_axis(domainColor=LINE, titleFontWeight="normal", titleFontSize=11)
    )


def _as_dates(series: pd.Series) -> pd.Series | None:
    """Parsed dates when >= 90 % of a text column are dates (else None)."""
    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        return None
    values = series.dropna().astype(str)
    if values.empty or not values.str.contains(r"\d[-/.]\d", regex=True).mean() >= 0.9:
        return None
    parsed = pd.to_datetime(values, errors="coerce", format="mixed")
    return parsed.dropna() if parsed.notna().mean() >= 0.9 else None


def distribution_chart(real_df: pd.DataFrame, synth_df: pd.DataFrame, col: str) -> alt.Chart:
    """Compare real vs synthetic marginal distributions for any numeric or categorical column."""
    is_num = pd.api.types.is_numeric_dtype(real_df[col]) and not pd.api.types.is_bool_dtype(
        real_df[col]
    )
    r_dates, s_dates = _as_dates(real_df[col]), _as_dates(synth_df[col])
    if not is_num and r_dates is not None and s_dates is not None:
        combined = pd.concat([r_dates, s_dates], ignore_index=True)
        days = combined.astype("int64") // 86_400_000_000_000
        edges = np.linspace(float(days.min()), float(days.max()) + 1, 13)
        r_hist, _ = np.histogram(r_dates.astype("int64") // 86_400_000_000_000, bins=edges)
        s_hist, _ = np.histogram(s_dates.astype("int64") // 86_400_000_000_000, bins=edges)
        starts = pd.to_datetime(edges[:-1], unit="D")
        labels = [f"{d:%Y-%m-%d}" for d in starts]
        plot_df = pd.DataFrame(
            {
                "bucket": labels * 2,
                "order": list(range(len(labels))) * 2,
                "source": ["Real"] * len(labels) + ["Synthetic"] * len(labels),
                "share": np.concatenate(
                    [r_hist / max(len(r_dates), 1), s_hist / max(len(s_dates), 1)]
                ),
            }
        )
    elif is_num:
        r_vals = pd.to_numeric(real_df[col], errors="coerce").dropna()
        s_vals = pd.to_numeric(synth_df[col], errors="coerce").dropna()
        combined = pd.concat([r_vals, s_vals], ignore_index=True)
        bins = min(20, max(6, int(combined.nunique())))
        edges = np.linspace(float(combined.min()), float(combined.max()) + 1e-9, bins + 1)
        r_hist, _ = np.histogram(r_vals, bins=edges)
        s_hist, _ = np.histogram(s_vals, bins=edges)
        labels = [f"{edges[i]:.1f}–{edges[i + 1]:.1f}" for i in range(len(edges) - 1)]
        plot_df = pd.DataFrame(
            {
                "bucket": labels * 2,
                "order": list(range(len(labels))) * 2,
                "source": ["Real"] * len(labels) + ["Synthetic"] * len(labels),
                "share": np.concatenate(
                    [r_hist / max(len(r_vals), 1), s_hist / max(len(s_vals), 1)]
                ),
            }
        )
    else:
        r_freq = real_df[col].astype(str).value_counts(normalize=True)
        s_freq = synth_df[col].astype(str).value_counts(normalize=True)
        cats = list(r_freq.index.union(s_freq.index))[:20]
        plot_df = pd.DataFrame(
            {
                "bucket": cats * 2,
                "order": list(range(len(cats))) * 2,
                "source": ["Real"] * len(cats) + ["Synthetic"] * len(cats),
                "share": [float(r_freq.get(c, 0.0)) for c in cats]
                + [float(s_freq.get(c, 0.0)) for c in cats],
            }
        )

    return _paired_bars(plot_df, col)


def _paired_bars(plot_df: pd.DataFrame, title: str, height: int = 270) -> alt.Chart:
    """Real vs synthetic bars per bucket (columns bucket, order, source, share)."""
    return (
        alt.Chart(plot_df)
        .mark_bar()
        .encode(
            x=alt.X(
                "bucket:N",
                sort=alt.EncodingSortField(field="order", order="ascending"),
                title=title,
                axis=alt.Axis(labelColor=CREAM, titleColor=MUTED, labelAngle=-25, gridColor=LINE),
            ),
            xOffset="source:N",
            y=alt.Y(
                "share:Q",
                title="share of rows",
                axis=alt.Axis(format=".0%", gridColor=LINE, labelColor=MUTED, titleColor=MUTED),
            ),
            color=alt.Color(
                "source:N",
                scale=DIST_COLORS,
                legend=alt.Legend(
                    orient="top-right", labelColor=CREAM, title=None, symbolType="square"
                ),
            ),
            tooltip=["source:N", "bucket:N", alt.Tooltip("share:Q", format=".1%")],
        )
        .properties(height=height)
        .configure(background="transparent", font="JetBrains Mono")
        .configure_view(stroke=None)
        .configure_axis(domainColor=LINE, titleFontWeight="normal", titleFontSize=11)
    )


def histogram_chart(hist: dict, title: str, height: int = 270) -> alt.Chart:
    """Side-by-side real vs synthetic bars from a /lab fidelity histogram
    ({labels, real, synthetic} shares), so the UI never needs the rows."""
    labels = list(hist["labels"])
    n = len(labels)
    plot_df = pd.DataFrame(
        {
            "bucket": labels * 2,
            "order": list(range(n)) * 2,
            "source": ["Real"] * n + ["Synthetic"] * n,
            "share": list(hist["real"]) + list(hist["synthetic"]),
        }
    )
    return _paired_bars(plot_df, title, height)


def correlation_heatmap(corr: dict) -> alt.Chart:
    """Synthetic minus real correlation per column pair; red = too strong, blue = too weak."""
    cols = list(corr["columns"])
    rows = [
        {
            "a": a,
            "b": b,
            "difference": float(corr["difference"][i][j]),
            "real": float(corr["real"][i][j]),
            "synthetic": float(corr["synthetic"][i][j]),
        }
        for i, a in enumerate(cols)
        for j, b in enumerate(cols)
    ]
    size = max(240, min(480, 44 * len(cols)))
    axis = {
        "labelColor": CREAM,
        "labelLimit": 140,
        "title": None,
        "domain": False,
        "ticks": False,
        "labelOverlap": False,
        "labelFontSize": 10,
    }
    base = alt.Chart(pd.DataFrame(rows)).encode(
        x=alt.X("a:N", sort=cols, axis=alt.Axis(labelAngle=-40, **axis)),
        y=alt.Y("b:N", sort=cols, axis=alt.Axis(**axis)),
    )
    cells = base.mark_rect(stroke=LINE, strokeWidth=1).encode(
        color=alt.Color(
            "difference:Q",
            scale=alt.Scale(
                domain=[-0.5, 0, 0.5], range=[STEEL_LIGHT, "#1B1B1E", RED_ACCENT], clamp=True
            ),
            legend=alt.Legend(
                title="synthetic − real",
                titleColor=MUTED,
                labelColor=MUTED,
                orient="right",
                format="+.1f",
            ),
        ),
        tooltip=[
            alt.Tooltip("a:N", title="column"),
            alt.Tooltip("b:N", title="with"),
            alt.Tooltip("real:Q", format="+.2f"),
            alt.Tooltip("synthetic:Q", format="+.2f"),
            alt.Tooltip("difference:Q", format="+.2f"),
        ],
    )
    text = (
        base.mark_text(fontSize=9, color=CREAM)
        .encode(text=alt.Text("difference:Q", format="+.2f"))
        .transform_filter("abs(datum.difference) >= 0.1")
    )
    return (
        alt.layer(cells, text)
        .properties(height=size)
        .configure(background="transparent", font="JetBrains Mono")
        .configure_view(stroke=None)
    )


def dp_tradeoff_chart(dp_curve: list[dict]) -> alt.Chart:
    """Interactive Altair Privacy-Utility Tradeoff Curve across epsilon budgets."""
    records: list[dict] = []
    for pt in dp_curve:
        eps = f"ε = {pt['epsilon']:.1f}"
        order = float(pt["epsilon"])
        records.append(
            {
                "budget": eps,
                "order": order,
                "metric": "Overall Fidelity",
                "score": float(pt["overall_fidelity_score"]),
            }
        )
        if pt.get("tstr_utility") is not None:
            records.append(
                {
                    "budget": eps,
                    "order": order,
                    "metric": "TSTR ML Utility",
                    "score": float(pt["tstr_utility"]),
                }
            )
        privacy_resistance = max(0.0, 1.0 - 2.0 * abs(float(pt["mia_auc"]) - 0.5))
        records.append(
            {
                "budget": eps,
                "order": order,
                "metric": "MIA Privacy Protection",
                "score": privacy_resistance,
            }
        )
    df = pd.DataFrame(records)
    scale = alt.Scale(
        domain=["Overall Fidelity", "TSTR ML Utility", "MIA Privacy Protection"],
        range=[CREAM, STEEL_LIGHT, GREEN_ACCENT],
    )
    base_c = alt.Chart(df).encode(
        x=alt.X(
            "budget:N",
            sort=alt.EncodingSortField(field="order", order="ascending"),
            title="Differential Privacy Budget (lower ε = stronger privacy)",
            axis=alt.Axis(labelColor=CREAM, titleColor=MUTED, labelAngle=0, gridColor=LINE),
        ),
        y=alt.Y(
            "score:Q",
            title="score (0–100%)",
            scale=alt.Scale(domain=[0, 1]),
            axis=alt.Axis(format=".0%", gridColor=LINE, labelColor=MUTED, titleColor=MUTED),
        ),
        color=alt.Color(
            "metric:N",
            scale=scale,
            legend=alt.Legend(orient="top-right", labelColor=CREAM, title=None),
        ),
        tooltip=["budget:N", "metric:N", alt.Tooltip("score:Q", format=".1%")],
    )
    return (
        alt.layer(base_c.mark_line(strokeWidth=2.5), base_c.mark_circle(size=85))
        .properties(height=250)
        .configure(background="transparent", font="JetBrains Mono")
        .configure_view(stroke=None)
        .configure_axis(domainColor=LINE, titleFontWeight="normal", titleFontSize=11)
    )


def drift_timeline_chart(timeline: list[dict], threshold: float = 0.25) -> alt.LayerChart:
    """Altair chart of scheduled & live Evidently drift share vs the 25% alert threshold."""
    rows = []
    for idx, ev in enumerate(timeline, start=1):
        ts_short = str(ev.get("ts", ""))[:16].replace("T", " ")
        rows.append(
            {
                "run": f"#{idx} ({ts_short})",
                "order": idx,
                "drift_share": float(ev.get("drift_share", 0.0)),
                "status": "ALERT" if ev.get("alert_triggered") else "NORMAL",
                "drifted_cols": f"{ev.get('drifted_columns', 0)}/{ev.get('total_columns', 14)}",
                "source": str(ev.get("source", "telemetry")),
            }
        )
    df = pd.DataFrame(rows)
    y_max = max(0.4, float(df["drift_share"].max()) * 1.2 if not df.empty else 0.4)
    bars = (
        alt.Chart(df)
        .mark_bar(size=28)
        .encode(
            x=alt.X(
                "run:N",
                sort=alt.EncodingSortField(field="order", order="ascending"),
                title="drift check execution",
                axis=alt.Axis(labelColor=CREAM, titleColor=MUTED, labelAngle=-18, gridColor=LINE),
            ),
            y=alt.Y(
                "drift_share:Q",
                title="drifted input feature share",
                scale=alt.Scale(domain=[0, y_max]),
                axis=alt.Axis(format=".0%", gridColor=LINE, labelColor=MUTED, titleColor=MUTED),
            ),
            color=alt.Color(
                "status:N",
                scale=alt.Scale(domain=["NORMAL", "ALERT"], range=[STEEL_LIGHT, RED_ACCENT]),
                legend=alt.Legend(orient="top-right", labelColor=CREAM, title=None),
            ),
            tooltip=[
                "run:N",
                "status:N",
                "drifted_cols:N",
                alt.Tooltip("drift_share:Q", format=".1%"),
                "source:N",
            ],
        )
    )
    rule = (
        alt.Chart(pd.DataFrame({"threshold": [threshold]}))
        .mark_rule(color=CREAM, strokeDash=[6, 4], strokeWidth=1.8)
        .encode(y="threshold:Q")
    )
    return (
        alt.layer(bars, rule)
        .properties(height=250)
        .configure(background="transparent", font="JetBrains Mono")
        .configure_view(stroke=None)
        .configure_axis(domainColor=LINE, titleFontWeight="normal", titleFontSize=11)
    )
