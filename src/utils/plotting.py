"""Shared matplotlib style for all research figures (light theme, print-friendly).

Palette: the validated reference categorical palette (fixed slot order, never
cycled), a single-hue blue sequential ramp and a blue<->red diverging map with
a neutral grey midpoint. Churn status is always encoded with the same two
slots: retained = slot 1 (blue), churned = slot 2 (orange), and every figure
carries a legend or direct labels so identity is never colour-only.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"

CATEGORICAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
RETAINED, CHURNED = CATEGORICAL[0], CATEGORICAL[1]
STATUS_COLORS = {0: RETAINED, 1: CHURNED}
STATUS_LABELS = {0: "Retained", 1: "Churned"}

SEQ_BLUE = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5",
            "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]
SEQUENTIAL = LinearSegmentedColormap.from_list("seq_blue", SEQ_BLUE)
DIVERGING = LinearSegmentedColormap.from_list("div_blue_red", ["#184f95", "#6da7ec", "#f0efec", "#ec835a", "#d03b3b"])
MISSING = "#d03b3b"   # status 'critical' - used only with an explicit label


def apply_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
        "font.size": 9.5, "axes.titlesize": 11, "axes.titleweight": "semibold", "axes.titlelocation": "left",
        "axes.labelsize": 9.5, "axes.labelcolor": INK_2, "axes.edgecolor": BASELINE, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-", "axes.axisbelow": True,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK_2, "ytick.labelcolor": INK_2,
        "text.color": INK, "legend.frameon": False, "legend.fontsize": 9,
        "lines.linewidth": 2, "lines.solid_capstyle": "round", "lines.markersize": 6,
        "axes.prop_cycle": matplotlib.cycler(color=CATEGORICAL),
    })


def titled(ax, title: str, sub: str | None = None) -> None:
    """Left-aligned title with an optional secondary line placed between title and plot."""
    ax.set_title(title, pad=17 if sub else 6)
    if sub:
        ax.text(0, 1.012, sub, transform=ax.transAxes, fontsize=8.5, color=INK_2, va="bottom", ha="left")


def save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path
