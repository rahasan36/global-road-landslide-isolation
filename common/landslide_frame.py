"""Landslide isolation concentrates on single-access mountain roads

Author: Rakibul Ahasan
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon as MplPolygon
from matplotlib.colors import to_rgb
import matplotlib.patheffects as pe

import landslide_style as st

HALO = [pe.withStroke(linewidth=1.8, foreground="white")]
HALO_T = [pe.withStroke(linewidth=1.5, foreground="white")]

NATURE_FULL_W = 7.205
NATURE_HALF_W = 3.504
DPI = 400


def out_name(folder: Path | str, base_name: str) -> str:
    folder = Path(folder)
    name, k = base_name, 1
    while (folder / f"{name}.png").exists() or (folder / f"{name}.pdf").exists():
        name = f"{base_name}_r{k}"
        k += 1
    return name


def save_figure(fig, folder: Path | str, base_name: str, dpi: int = DPI,
                overwrite: bool = False) -> tuple[Path, Path]:
    if st.held(fig):
        return Path(folder) / f"{base_name}.png", Path(folder) / f"{base_name}.pdf"
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    stem = base_name if overwrite else out_name(folder, base_name)
    png_path = folder / f"{stem}.png"
    pdf_path = folder / f"{stem}.pdf"
    fig.savefig(png_path, dpi=dpi, facecolor=st.SURFACE)
    fig.savefig(pdf_path, facecolor=st.SURFACE)
    plt.close(fig)
    return png_path, pdf_path


def classed(values, breaks, colors, nodata="#DCDAD6"):
    v = np.asarray(values, float)
    idx = np.digitize(v, breaks, right=True)
    out = np.array([to_rgb(c) for c in colors])[np.clip(idx, 0, len(colors) - 1)]
    bad = ~np.isfinite(v)
    if bad.any():
        out[bad] = to_rgb(nodata)
    return out


def discrete_colorbar(ax, breaks, colors, labels=None, title="",
                      loc=(0.02, 0.08), sw=0.044, sh=0.042, fs=7.0,
                      arrow_end=True, title_align="center", bg_box=False):
    x0, y0 = loc
    n_sq = len(colors) - 1 if arrow_end else len(colors)
    tot_w = n_sq * sw + (sw * 0.72 if arrow_end else 0.0)
    if bg_box:
        ax.add_patch(Rectangle(
            (x0 - 0.015, y0 - sh * 1.15), tot_w + 0.030, sh * 3.25,
            transform=ax.transAxes, facecolor="white", edgecolor="none",
            alpha=0.86, zorder=9.5, clip_on=False,
        ))
    if title:
        tx = x0 + tot_w / 2.0 if title_align == "center" else x0
        ha = "center" if title_align == "center" else "left"
        ax.text(tx, y0 + sh * 1.32, title, transform=ax.transAxes,
                fontsize=fs + 0.1, fontweight="bold", ha=ha, va="bottom",
                color=st.INK, zorder=10, clip_on=False)
    for i, c in enumerate(colors[:n_sq]):
        ax.add_patch(Rectangle(
            (x0 + i * sw, y0), sw, sh,
            transform=ax.transAxes, facecolor=c,
            edgecolor="white", lw=0.4, zorder=10, clip_on=False,
        ))
    if arrow_end:
        xa = x0 + n_sq * sw
        ax.add_patch(MplPolygon(
            [[xa, y0], [xa, y0 + sh], [xa + sw * 0.72, y0 + sh / 2]],
            closed=True, transform=ax.transAxes,
            facecolor=colors[-1], edgecolor="white", lw=0.4,
            zorder=10, clip_on=False,
        ))
    if labels is None:
        labels = ["0"] + [f"{b:g}" for b in breaks]
    for i, lab in enumerate(labels):
        ax.text(x0 + i * sw, y0 - sh * 0.32, str(lab),
                transform=ax.transAxes, fontsize=fs, ha="center", va="top",
                color=st.INK, zorder=10, clip_on=False)


def parallel_line_label(ax, x1, y1, x2, y2, text, x_text, y_text,
                        offset_pt=3.5, side=1, fontsize=6.8, color="#7A7770"):
    p1 = ax.transData.transform((x1, y1))
    p2 = ax.transData.transform((x2, y2))
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    angle = float(np.degrees(np.arctan2(dy, dx)))
    if angle > 90:
        angle -= 180
    elif angle < -90:
        angle += 180
    norm = max(float(np.hypot(dx, dy)), 1e-9)
    nx, ny = -dy / norm * side, dx / norm * side
    ax.annotate(
        text,
        xy=(x_text, y_text),
        xytext=(nx * offset_pt, ny * offset_pt),
        textcoords="offset points",
        rotation=angle,
        rotation_mode="anchor",
        ha="center",
        va="bottom" if side > 0 else "top",
        fontsize=fontsize,
        color=color,
        zorder=4,
    )


def format_lon(x, _pos=None):
    return "0°" if abs(x) < 1e-6 else (f"{abs(x):g}°W" if x < 0 else f"{x:g}°E")


def format_lat(y, _pos=None):
    return "0°" if abs(y) < 1e-6 else (f"{abs(y):g}°S" if y < 0 else f"{y:g}°N")
