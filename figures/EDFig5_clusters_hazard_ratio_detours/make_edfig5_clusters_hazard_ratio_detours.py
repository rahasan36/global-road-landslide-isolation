"""Landslide isolation concentrates on single-access mountain roads

Author: Rakibul Ahasan
"""
import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
NAME = "EDFig5_clusters_hazard_ratio_detours"
INCOME = {"Low income": "#5B2A86", "Lower middle income": "#E69F00", "Upper middle income": "#0072B2", "High income": "#009E73"}


def build(data_dir: Path):
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.ticker import NullLocator

    import landslide_style as st
    import landslide_frame as fr

    st.apply_rc(min_pt=6.8)
    clus = pd.read_csv(data_dir / "cluster_isolation_by_income.csv").set_index("income_group")
    cty = pd.read_csv(data_dir / "strategic_hazard_ratio_and_detours.csv")
    fig = plt.figure(figsize=(fr.NATURE_FULL_W, 2.95))
    y0, h = 0.185, 0.700

    ax_a = fig.add_axes([0.075, y0, 0.205, h])
    cols = ["annual", "cluster_10yr", "cluster_50yr"]
    x = np.arange(len(cols))
    bottom = np.zeros(len(cols))
    for g, c in INCOME.items():
        v = clus.loc[g, cols].to_numpy(float) / 1e6
        ax_a.bar(x, v, width=0.62, bottom=bottom, color=c, zorder=2)
        bottom += v
    for xi, t in zip(x, bottom):
        ax_a.text(xi, t + 0.04, f"{t:.2f}", ha="center", va="bottom", fontsize=6.8, color=st.INK)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(["Annual", "10-year\ncluster", "50-year\ncluster"])
    ax_a.set_ylim(0, 3.6)
    ax_a.set_ylabel("Isolated residents (million)")
    ax_a.legend(handles=[Patch(facecolor=c, label=g) for g, c in INCOME.items()], loc="upper left", fontsize=6.8, handlelength=1.0,
                handleheight=0.8, borderpad=0.1, labelspacing=0.25)
    st.despine(ax_a)
    st.fig_letter(fig, 0.010, y0 + h + 0.045, "a")

    ax_b = fig.add_axes([0.385, y0, 0.205, h])
    hr = cty["single_access_hazard_ratio"].replace([np.inf, -np.inf], np.nan).dropna().clip(lower=0.1, upper=30.0)
    bins = np.logspace(-1, np.log10(30.0), 21)
    ax_b.hist(hr, bins=bins, color="#0072B2", edgecolor="#FFFFFF", lw=0.4, zorder=2)
    ax_b.axvline(1.0, color=st.INK, lw=0.9, ls=(0, (3, 2)), zorder=3)
    ax_b.axvline(float(np.median(cty["single_access_hazard_ratio"].replace([np.inf, -np.inf], np.nan).dropna())), color="#E69F00", lw=1.4, zorder=3)
    ax_b.set_xscale("log")
    ax_b.set_xlim(0.1, 30)
    ax_b.set_xticks([0.1, 0.3, 1, 3, 10, 30])
    ax_b.set_xticklabels(["≤0.1", "0.3", "1", "3", "10", "30"])
    ax_b.xaxis.set_minor_locator(NullLocator())
    ax_b.set_xlabel("Landslide frequency on single-access\nlinks relative to other links")
    ax_b.set_ylabel("Countries")
    st.despine(ax_b)
    st.fig_letter(fig, 0.322, y0 + h + 0.045, "b")

    ax_c = fig.add_axes([0.800, y0, 0.180, h])
    top = cty[cty["mean_landslide_rate"] >= cty["mean_landslide_rate"].quantile(0.75)]
    groups = [
        ("River flood,\nall countries", cty["flood_median_detour"], "#0072B2"),
        ("Landslide,\nall countries", cty["landslide_median_detour"], "#009E73"),
        ("Landslide,\ntop hazard quartile", top["landslide_median_detour"], "#E69F00"),
        ("Top hazard quartile,\n90th percentile", top["landslide_p90_detour"], "#5B2A86"),
    ]
    rng = np.random.default_rng(2028)
    for i, (lab, vals, col) in enumerate(groups):
        yc = len(groups) - 1 - i
        v = vals.replace([np.inf, -np.inf], np.nan).dropna().clip(upper=3.0).to_numpy()
        ax_c.scatter(v, yc + rng.uniform(-0.20, 0.20, len(v)), s=7, color=col, alpha=0.55, lw=0, zorder=2)
        q1, q2, q3 = np.percentile(v, [25, 50, 75])
        ax_c.plot([q1, q3], [yc + 0.34, yc + 0.34], color=st.INK, lw=1.6, solid_capstyle="butt", zorder=3)
        ax_c.scatter([q2], [yc + 0.34], s=20, facecolor="#FFFFFF", edgecolor=st.INK, lw=1.0, zorder=4)
    ax_c.set_yticks(np.arange(len(groups)))
    ax_c.set_yticklabels([g[0] for g in groups][::-1])
    ax_c.tick_params(axis="y", length=0)
    ax_c.set_ylim(-0.5, len(groups) - 0.35)
    ax_c.set_xlim(0.95, 3.05)
    ax_c.set_xticks([1.0, 1.5, 2.0, 2.5, 3.0])
    ax_c.set_xticklabels(["1.0", "1.5", "2.0", "2.5", "≥3.0"])
    ax_c.set_xlabel("Detour ratio")
    st.despine(ax_c)
    st.fig_letter(fig, 0.632, y0 + h + 0.045, "c")
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(HERE))
    ap.add_argument("--data", default=str(REPO / "data" / "figures" / "tables" / "_topology_all_centers"))
    a = ap.parse_args()
    os.environ.setdefault("MPLBACKEND", "Agg")
    sys.path[:0] = [str(REPO / "common")]
    import landslide_frame as fr

    fig = build(Path(a.data))
    png, pdf = fr.save_figure(fig, a.out, NAME)
    print(png)


if __name__ == "__main__":
    main()
