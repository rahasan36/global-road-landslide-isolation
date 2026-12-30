"""Global landslide hazard on roads and the isolation of settled population

Figure 2. Isolation estimated on four road maps: person-days a year by the
size of the destination settlement, and each map against all mapped roads by
income group.

Author: Rakibul Ahasan
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAME = "Fig2_isolation_by_road_map"
MAP_LABEL = {"major": "Major roads", "five": "Five road classes", "all": "All mapped roads", "paved": "Roads not tagged unpaved"}
MAP_COLOR = {"major": "#9AA1A9", "five": "#E69F00", "all": "#0072B2", "paved": "#009E73"}
INCOME_COLOR = {"Low income": "#5B2A86", "Lower middle income": "#E69F00", "Upper middle income": "#0072B2", "High income": "#009E73", "Unclassified": "#9AA1A9"}
INCOME = ["High income", "Upper middle income", "Lower middle income", "Low income"]
GRID, DENSITY, LEVEL = "landscan_2026", "density_1500", 50000

def build(data: Path):
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    import landslide_frame as fr
    import landslide_style as st

    st.apply_rc(min_pt=6.8)
    world = pd.read_csv(data / "isolation_all_population_world.csv")
    world = world[(world["grid"] == GRID) & (world["density"] == DENSITY)]
    split = pd.read_csv(data / "disconnection_and_secondary_access.csv")
    split = split[(split["grid"] == GRID) & (split["density"] == DENSITY) & (split["level"] == LEVEL)].set_index("scope")
    maps = ["major", "five", "paved", "all"]
    levels = [5000, 25000, 50000, 500000]

    fig = plt.figure(figsize=(fr.NATURE_FULL_W, 3.05))
    ax_a = fig.add_axes([0.075, 0.165, 0.50, 0.745])
    ax_b = fig.add_axes([0.765, 0.165, 0.215, 0.745])
    width = 0.2
    for i, m in enumerate(maps):
        v = [float(world[(world["map"] == m) & (world["level"] == k)]["person_days"].iloc[0]) / 1e6 for k in levels]
        x = np.arange(len(levels)) + (i - 1.5) * width
        ax_a.bar(x, v, width * 0.92, color=MAP_COLOR[m], label=MAP_LABEL[m])
        for xi, vi in zip(x, v):
            ax_a.text(xi, vi + 0.6, f"{vi:.1f}", ha="center", va="bottom", fontsize=6.8, color=st.INK)
    ax_a.set_xticks(np.arange(len(levels)))
    ax_a.set_xticklabels(["5,000", "25,000", "50,000", "500,000"])
    ax_a.set_xlabel("Smallest settlement counted as a destination (inhabitants)")
    ax_a.set_ylabel("Isolation (million person-days a year)")
    ax_a.set_ylim(0, 67)
    ax_a.legend(loc="upper left", title="Road map", alignment="left", handlelength=0.9, handletextpad=0.5)
    st.despine(ax_a)
    st.panel_letter(ax_a, "a", dx=-0.125, dy=1.02)

    scopes = ["World"] + INCOME
    y = np.arange(len(scopes))[::-1]
    ax_b.axvline(1.0, color=st.INK, lw=0.7, zorder=1)
    for m, marker in zip(["major", "five", "paved"], ["o", "s", "^"]):
        ax_b.plot([split.at[s, f"{m}_over_all"] for s in scopes], y, marker, ms=5.0, mfc=MAP_COLOR[m], mec="white", mew=0.5, label=MAP_LABEL[m], zorder=3)
    ax_b.set_xscale("log")
    ax_b.set_xlim(0.5, 5)
    ax_b.set_xticks([0.5, 1, 2, 4])
    ax_b.set_xticklabels(["0.5", "1", "2", "4"])
    ax_b.minorticks_off()
    ax_b.set_yticks(y)
    ax_b.set_yticklabels(scopes)
    ax_b.set_ylim(-0.6, len(scopes) + 1.1)
    ax_b.set_xlabel("Isolation relative to all mapped roads")
    ax_b.legend(loc="upper right", handletextpad=0.2, labelspacing=0.22, borderaxespad=0.0)
    ax_b.tick_params(axis="y", length=0)
    st.despine(ax_b)
    st.panel_letter(ax_b, "b", dx=-0.80, dy=1.02)
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repo", default=str(HERE.parents[1]))
    ap.add_argument("--data", default=str(HERE.parents[1] / "data" / "figures" / "tables" / "_all_population"))
    ap.add_argument("--out", default=str(HERE))
    args = ap.parse_args()
    sys.path[:0] = [str(Path(args.repo) / "common")]
    import landslide_frame as fr
    fig = build(Path(args.data))
    print(*fr.save_figure(fig, args.out, NAME, overwrite=True))


if __name__ == "__main__":
    main()
