"""Small HTML builders for st.html: card labels, inline SVG images and the confidence ring."""

from __future__ import annotations

import base64
import math
import os

from components.theme import LINE, STEEL_LIGHT


def label(text: str, right: str = "") -> str:
    """Card heading: small caps text on the left, optional note on the right."""
    side = f'<span class="sg-label-right">{right}</span>' if right else ""
    return f'<p class="sg-label"><span>{text}</span>{side}</p>'


def svg_img(svg: str, size: int, alt_text: str = "") -> str:
    """Inline SVG as an <img> data URI (st.html drops raw <svg> elements)."""
    data = base64.b64encode(svg.encode()).decode()
    src = f"data:image/svg+xml;base64,{data}"
    return f'<img src="{src}" width="{size}" height="{size}" alt="{alt_text}">'


def commit_sync_status(api_commit: str | None) -> str:
    """Compare the API's deployed commit with the UI's (Render sets RENDER_GIT_COMMIT)."""
    ui_commit = (os.environ.get("RENDER_GIT_COMMIT") or os.environ.get("GIT_COMMIT") or "").strip()
    api_short = (api_commit or "").strip()[:7]
    ui_short = ui_commit[:7]
    if api_short and ui_short:
        return (
            f"SYNCED ({api_short})" if api_short == ui_short else f"API {api_short} / UI {ui_short}"
        )
    if api_short:
        return api_short
    return "LOCAL DEV"


def ring(fraction: float, size: int = 146, caption: str = "% confident", color: str = "") -> str:
    """Circular gauge (confidence, health score): SVG arcs, number overlaid in HTML."""
    r = size / 2 - 10
    c = 2 * math.pi * r
    stroke = color or STEEL_LIGHT
    alt_label = "confidence" if caption == "% confident" else caption
    arcs = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {size} {size}">'
        f'<circle cx="{size / 2}" cy="{size / 2}" r="{r}" fill="none" stroke="{LINE}" '
        f'stroke-width="8"/>'
        f'<circle cx="{size / 2}" cy="{size / 2}" r="{r}" fill="none" stroke="{stroke}" '
        f'stroke-width="8" stroke-dasharray="{c * fraction:.1f} {c:.1f}" '
        f'transform="rotate(-90 {size / 2} {size / 2})"/></svg>'
    )
    return (
        f'<div class="sg-ring-box" style="width:{size}px;height:{size}px">'
        f"{svg_img(arcs, size, f'{alt_label} {fraction:.1%}')}"
        f'<div class="sg-ring-text"><b>{fraction * 100:.1f}</b><small>{caption}</small></div>'
        "</div>"
    )
