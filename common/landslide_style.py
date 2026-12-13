"""Landslide isolation concentrates on single-access mountain roads

Author: Rakibul Ahasan
"""
from __future__ import annotations

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb

INK, MUTED, FAINT, HAIR = "#1A1A1A", "#5A5A5A", "#C9C9C9", "#E6E6E6"
SURFACE = "#FFFFFF"
LAND, LAND_EDGE, SEA = "#F2F1EE", "#D6D4D0", "#FFFFFF"

CAT = ["#0072B2", "#E69F00", "#009E73", "#CC79A7"]
CAT_MARKERS = ["o", "s", "^", "D"]
BLUE, ORANGE, TEAL, PINK = CAT
VERMILION = "#D55E00"
SKY = "#56B4E9"
CRIMSON = "#B0184E"
SLATE = "#6E7781"
OKABE_ITO = ["#E69F00", "#009E73", "#CC79A7", "#0072B2", "#D55E00", "#56B4E9"]

REGIME_COLOR = {
    "Rainfall-dominated": "#0072B2",
    "Earthquake-dominated": "#E69F00",
    "Dual-trigger": "#B0184E",
    "Minimal": "#E3E1DE",
}

INCOME_COLOR = {
    "Low income": "#B0184E",
    "Lower middle income": "#D55E00",
    "Upper middle income": "#0072B2",
    "High income": "#009E73",
}

CLASS_COLOR = {
    "motorway": "#173F86",
    "trunk": "#0072B2",
    "primary": "#009E73",
    "secondary": "#E69F00",
    "tertiary": "#CC79A7",
}

SEQ_BLUE = LinearSegmentedColormap.from_list(
    "seq_blue", ["#EDF2FC", "#C3D3F0", "#8FAEE4", "#5585D2", "#2B62C4", "#173F86"]
)
SEQ_ORANGE = LinearSegmentedColormap.from_list(
    "seq_orange", ["#FCF0E6", "#F6D6B8", "#EDB07C", "#DC8640", "#C05A0F", "#7E3B08"]
)
SEQ_CRIMSON = LinearSegmentedColormap.from_list(
    "seq_crimson", ["#FCEEF2", "#F4C6D5", "#E48AA7", "#CC4A74", "#B0184E", "#6E0B2E"]
)
SEQ_PURPLE = LinearSegmentedColormap.from_list(
    "seq_purple", ["#F2EEF6", "#DCD0E8", "#BFA9D6", "#9C7DC0", "#7651A5", "#4E2A84"]
)
SEQ_TEAL = LinearSegmentedColormap.from_list(
    "seq_teal", ["#EAF6F2", "#BEE4D8", "#7FC9B2", "#3CA889", "#008261", "#004D39"]
)
DIV = LinearSegmentedColormap.from_list(
    "div", ["#173F86", "#5585D2", "#C3D3F0", "#EEEDEA", "#F6D6B8", "#DC8640", "#7E3B08"]
)

FONT_STACK = ["Arial", "Helvetica"]
MIN_PT = 6.8


def darker(color, f=0.28):
    r, g, b = to_rgb(color)
    return (r * (1 - f), g * (1 - f), b * (1 - f))


def text_on(color):
    def lin(c):
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = (lin(c) for c in to_rgb(color))
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return "white" if (1.05 / (lum + 0.05)) > ((lum + 0.05) / 0.05) else INK


def enforce_min_pt(min_pt=MIN_PT):
    from matplotlib.font_manager import FontProperties

    if getattr(FontProperties, "_min_pt_patched", False):
        FontProperties._min_pt = min_pt
        return
    original = FontProperties.set_size

    def clamped(self, size):
        try:
            if size is not None and not isinstance(size, str):
                size = max(float(size), FontProperties._min_pt)
        except (TypeError, ValueError):
            pass
        return original(self, size)

    FontProperties.set_size = clamped
    FontProperties.set_fontsize = clamped
    FontProperties._min_pt = min_pt
    FontProperties._min_pt_patched = True


HELD = None


def hold():
    global HELD
    HELD = []
    return HELD


def held(fig):
    if HELD is None:
        return False
    HELD.append(fig)
    return True


def require_font():
    from matplotlib import font_manager as fm

    for name in FONT_STACK:
        try:
            fm.findfont(fm.FontProperties(family=name), fallback_to_default=False)
            return name
        except ValueError:
            continue
    raise RuntimeError(
        "Figures require Arial or Helvetica. Install Arial and clear the "
        "Matplotlib font cache (" + mpl.get_cachedir() + ")."
    )


def apply_rc(min_pt=MIN_PT):
    enforce_min_pt(min_pt)
    require_font()
    mpl.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 400,
        "font.family": "sans-serif",
        "font.sans-serif": FONT_STACK,
        "font.size": 7.4,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.edgecolor": MUTED,
        "axes.linewidth": 0.65,
        "axes.labelcolor": INK,
        "axes.labelsize": 7.6,
        "axes.titlesize": 7.8,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 4,
        "axes.grid": False,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0,
        "text.color": INK,
        "legend.frameon": False,
        "legend.fontsize": 7.2,
        "savefig.facecolor": SURFACE,
        "figure.facecolor": SURFACE,
        "mathtext.fontset": "custom",
        "mathtext.rm": "sans",
        "mathtext.it": "sans:italic",
        "mathtext.bf": "sans:bold",
        "mathtext.sf": "sans",
        "mathtext.default": "it",
    })


def despine(ax, keep=("left", "bottom")):
    for s in ("top", "right", "left", "bottom"):
        ax.spines[s].set_visible(s in keep)


def panel_letter(ax, letter, dx=-0.10, dy=1.05, fontsize=9.5):
    ax.text(
        dx, dy, letter,
        transform=ax.transAxes,
        fontsize=fontsize,
        fontweight="bold",
        color=INK,
        va="bottom",
        ha="left",
        clip_on=False,
    )


def fig_letter(fig, x_fig, y_fig, letter, fontsize=9.5):
    fig.text(
        x_fig, y_fig, letter,
        fontsize=fontsize,
        fontweight="bold",
        color=INK,
        va="bottom",
        ha="left",
    )


def bivariate_colors(n=3, c_x=BLUE, c_y=ORANGE, base="#EDEBE7"):
    bx, by, b0 = np.array(to_rgb(c_x)), np.array(to_rgb(c_y)), np.array(to_rgb(base))
    corner = np.array(to_rgb(CRIMSON))
    grid = np.zeros((n, n, 3))
    for i in range(n):
        for j in range(n):
            fx, fy = j / (n - 1), i / (n - 1)
            col = (
                b0 * (1 - fx) * (1 - fy)
                + bx * fx * (1 - fy)
                + by * fy * (1 - fx)
                + corner * fx * fy
            )
            grid[i, j] = np.clip(col, 0, 1)
    return grid


def add_bivariate_key(fig, rect, grid, xlabel, ylabel):
    ax = fig.add_axes(rect)
    ax.imshow(grid, origin="lower", interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel(xlabel, fontsize=6.5, labelpad=2, color=INK)
    ax.set_ylabel(ylabel, fontsize=6.5, labelpad=2, color=INK)
    for s in ax.spines.values():
        s.set_color(FAINT)
        s.set_linewidth(0.5)
    return ax
