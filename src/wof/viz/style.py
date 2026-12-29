"""Shared visual identity for static figures and the Streamlit app.

Categorical colours follow a fixed, validated order (CVD-checked with the
dataviz validator on a white surface) and are bound to *methods*, never to
rank, so a method keeps its colour in every figure.  Four slots sit below 3:1
contrast on white, so every line is direct-labelled and every figure has a
table counterpart in the docs or app.
"""

from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression

INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
SURFACE = "#ffffff"
PAGE = "#f7f6f3"
ACCENT = "#1b64be"
WARN = "#c98a0b"
CRIT = "#c93c3d"
NEUTRAL_REF = "#5f5f5f"

METHOD_COLORS = {
    "NN residual on B*": "#257de0",
    "A (ideal)": "#f47230",
    "B* (quasi-static, frictionless)": "#00b894",
    "B (corrected)": "#f2a600",
    "NN (raw)": "#ee7fac",
    "Calibrated B* (3 coefficients)": "#008a17",
    "NN (physics features)": "#6a4ce2",
    "GBDT (physics)": "#ec4647",
    "GBDT (raw)": "#9c9c9c",
    "NN residual on B": "#7a9cc6",
    "best in pool (reference)": NEUTRAL_REF,
    "random pick": "#b8b8b8",
}

SHORT = {
    "A (ideal)": "A ideal",
    "B (corrected)": "B corrected",
    "B* (quasi-static, frictionless)": "B* frictionless",
    "Calibrated B* (3 coefficients)": "B* calibrated",
    "GBDT (raw)": "GBDT raw",
    "GBDT (physics)": "GBDT physics",
    "NN (raw)": "NN raw",
    "NN (physics features)": "NN physics",
    "NN residual on B*": "NN residual (B*)",
    "NN residual on B": "NN residual (B)",
}

# Mechanism drawing palette
MECH = {
    "frame": "#3a3a3a",
    "crank": "#1b64be",
    "rod": "#5d7ea8",
    "carriage": "#2f2f2f",
    "pad": "#c98a0b",
    "object": "#d9d4c7",
    "object_edge": "#8a8270",
    "joint": "#ffffff",
    "force": "#c93c3d",
    "dim": "#7a7a7a",
}

STATUS_COLORS = {
    "torque-limited": "#257de0",
    "travel-limited": "#c93c3d",
    "force-cap-limited": "#008a17",
    "unreachable object": "#9c9c9c",
    "insufficient opening": "#9c9c9c",
}


def spread(y, gap: float) -> np.ndarray:
    """Positions for labels that belong at y: smallest least-squares shifts that keep them at least `gap` apart."""
    y = np.asarray(y, dtype=float)
    order = np.argsort(y, kind="stable")
    offset = gap * np.arange(len(y))
    out = np.empty(len(y))
    out[order] = IsotonicRegression().fit_transform(offset, y[order] - offset) + offset
    return out


def mpl_style() -> dict:
    """rcParams for static figures (README)."""
    return {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "axes.edgecolor": "#bdbdbd",
        "axes.labelcolor": INK_2,
        "axes.titlecolor": INK,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.7,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "legend.frameon": False,
        "legend.fontsize": 9,
        "lines.linewidth": 2.0,
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
    }


def plotly_layout(**kw) -> dict:
    base = dict(
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font=dict(family="Inter, -apple-system, Helvetica Neue, Arial, sans-serif", size=12.5, color=INK),
        margin=dict(l=56, r=20, t=36, b=48),
        xaxis=dict(gridcolor=GRID, zeroline=False, linecolor="#bdbdbd", ticks="outside", tickcolor="#bdbdbd"),
        yaxis=dict(gridcolor=GRID, zeroline=False, linecolor="#bdbdbd", ticks="outside", tickcolor="#bdbdbd"),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=11.5, color=INK_2)),
        hoverlabel=dict(bgcolor=SURFACE, bordercolor="#bdbdbd", font=dict(color=INK, size=12)),
    )
    base.update(kw)
    return base
