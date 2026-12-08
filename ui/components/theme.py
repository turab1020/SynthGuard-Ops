"""Palette, labels, inline SVG icons and fallback limits shared by every view (no Streamlit)."""

from __future__ import annotations

CREAM, STEEL_LIGHT, LINE, MUTED = "#F1F0E1", "#7E93B9", "#2A2A2E", "#A3A296"
GREEN_ACCENT, RED_ACCENT = "#7CE0A8", "#F29B91"

ENGINE_LABELS = {
    "copula": "Gaussian Copula (Fast · <50 MB RAM · Cloud & Local)",
    "dp_copula": "DP-Gaussian Copula (Formal ε-Differential Privacy · <50 MB RAM)",
    "tvae": "TVAE Deep Generative (SDV / PyTorch · Localhost)",
    "dp_ctgan": "DP-CTGAN (SmartNoise Differential Privacy · Localhost)",
}
STORAGE_LABELS = {
    "postgresql": "POSTGRESQL",
    "sqlite": "SQLITE",
    "memory": "IN-MEMORY",
}

# Used only when the API's /capabilities cannot be read (an older API or a timeout).
# The real limits live in synthguard.serving.custom_synth and come back from /capabilities.
DEFAULT_ENGINES = ["copula", "dp_copula"]
FALLBACK_CAPS = {
    "engines": DEFAULT_ENGINES,
    "min_rows": 20,
    "max_rows": 5000,
    "max_columns": 100,
}
FALLBACK_PRIVACY_GATE = {"max_mia_auc": 0.65, "max_exact_match_rate": 0.01}

LOGO = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">'
    '<path d="M32 3 L56 11 V30 C56 45.5 46 55.5 32 61 C18 55.5 8 45.5 8 30 V11 Z" fill="#506385"/>'
    '<path d="M20.5 32.5 L28.5 40.5 L44 24.5" fill="none" stroke="#F1F0E1" stroke-width="6" '
    'stroke-linecap="round" stroke-linejoin="round"/></svg>'
)
ARROW = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10"><path d="M2 8 L8 2 M3 2 H8 V7" '
    'fill="none" stroke="#F1F0E1" stroke-width="1.4"/></svg>'
)


def privacy_gate_limits(caps: dict) -> dict:
    """The quick-audit privacy gate thresholds reported by the API, or the documented defaults."""
    gate = caps.get("privacy_gate") or {}
    return {key: float(gate.get(key, value)) for key, value in FALLBACK_PRIVACY_GATE.items()}
