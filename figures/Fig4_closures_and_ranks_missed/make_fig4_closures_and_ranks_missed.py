"""Global landslide hazard on roads and the isolation of settled population

Figure 4. Countries on the major-road map against all mapped roads, and the
class of the closed road behind isolation on all mapped roads.

Author: Rakibul Ahasan
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAME = "Fig4_closures_and_ranks_missed"
MAP_LABEL = {"major": "Major roads", "five": "Five road classes", "all": "All mapped roads", "paved": "Roads not tagged unpaved"}
MAP_COLOR = {"major": "#9AA1A9", "five": "#E69F00", "all": "#0072B2", "paved": "#009E73"}
INCOME_COLOR = {"Low income": "#5B2A86", "Lower middle income": "#E69F00", "Upper middle income": "#0072B2", "High income": "#009E73", "Unclassified": "#9AA1A9"}
INCOME = ["High income", "Upper middle income", "Lower middle income", "Low income"]
GRID, DENSITY, LEVEL = "landscan_2026", "density_1500", 50000

def build(data: Path):
    import geopandas as gpd
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from matplotlib.lines import Line2D

    import landslide_frame as fr
    import landslide_style as st
    from landslide_config import NE_COUNTRIES

    st.apply_rc(min_pt=6.8)
    country = pd.read_csv(data / "isolation_by_country.csv")
    country = country[country["level"] == LEVEL]
    by_class = pd.read_csv(data / "all_roads_isolation_by_class_of_closed_road.csv")
    world = gpd.read_file(NE_COUNTRIES, ignore_geometry=True)
    names = dict(zip(world["ADM0_A3"], world["NAME"]))
    names.update({"COD": "DR Congo", "LAO": "Laos", "PNG": "Papua New Guinea"})
    floor = 30.0

    fig = plt.figure(figsize=(fr.NATURE_FULL_W, 3.45))
    ax_a = fig.add_axes([0.105, 0.14, 0.41, 0.80])
    ax_b = fig.add_axes([0.715, 0.14, 0.265, 0.80])

    x = np.maximum(country["person_days_all"].fillna(0).to_numpy(), floor)
    y = np.maximum(country["person_days_major"].fillna(0).to_numpy(), floor)
    seen = (x > floor) | (y > floor)
    line = np.array([floor, 1e7])
    ax_a.plot(line, line, color=st.INK, lw=0.8, zorder=1)
    ax_a.plot(line, 2 * line, color=st.MUTED, lw=0.6, ls=(0, (3, 2)), zorder=1)
    ax_a.plot(line, 0.5 * line, color=st.MUTED, lw=0.6, ls=(0, (3, 2)), zorder=1)
    ax_a.scatter(x[seen], y[seen], s=15, c=[INCOME_COLOR[g] for g in country["income_group"][seen]], edgecolors="white", linewidths=0.35, zorder=3, clip_on=False)
    for code, (dx, dy, ha) in {"IND": (-5, 4, "right"), "NPL": (-5, 4, "right"), "MDG": (0, 7, "center"), "BGD": (5, -3, "left"), "TJK": (-5, 4, "right"), "YEM": (5, -3, "left"), "PHL": (6, -7, "left"),
                               "KGZ": (-5, 3, "right"), "COL": (5, -3, "left"), "PNG": (6, 5, "left")}.items():
        r = country[country["iso3"] == code]
        if len(r):
            ax_a.annotate(names.get(code, code), (max(r["person_days_all"].iloc[0], floor), max(r["person_days_major"].fillna(0).iloc[0], floor)), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center", fontsize=6.8)
    ax_a.set_xscale("log")
    ax_a.set_yscale("log")
    ax_a.set_xlim(floor * 0.8, 1e7)
    ax_a.set_ylim(floor * 0.8, 1e7)
    ticks = [floor, 1e3, 1e4, 1e5, 1e6, 1e7]
    labels = ["0", "1,000", "10,000", "100,000", "1 million", "10 million"]
    ax_a.set_xticks(ticks), ax_a.set_xticklabels(labels)
    ax_a.set_yticks(ticks), ax_a.set_yticklabels(labels)
    ax_a.minorticks_off()
    ax_a.set_xlabel("Isolation on all mapped roads (person-days a year)")
    ax_a.set_ylabel("Isolation on the major-road map\n(person-days a year)")
    handles = [Line2D([], [], marker="o", ls="", ms=4.5, mfc=INCOME_COLOR[g], mec="white", mew=0.4, label=g) for g in INCOME]
    handles += [Line2D([], [], color=st.INK, lw=0.8, label="Equal"), Line2D([], [], color=st.MUTED, lw=0.6, ls=(0, (3, 2)), label="Twice and half")]
    ax_a.legend(handles=handles, loc="upper left", handlelength=1.4, handletextpad=0.5, labelspacing=0.25, borderaxespad=0.2)
    st.despine(ax_a)
    st.panel_letter(ax_a, "a", dx=-0.23, dy=1.01)

    scopes = ["World"] + INCOME
    yy = np.arange(len(scopes))[::-1]
    tiers = [(0, "Major roads", "#12284C"), (1, "Secondary and tertiary", "#3B7CB6"), (2, "Local roads", "#A9CCE3")]
    table = by_class.pivot_table(index="income_group", columns="tier", values="person_days_all", aggfunc="sum").fillna(0.0)
    table.loc["World"] = table.sum()
    left = np.zeros(len(scopes))
    for k, label, color in tiers:
        share = np.array([100 * table.at[s, k] / table.loc[s].sum() for s in scopes])
        ax_b.barh(yy, share, left=left, color=color, height=0.66, label=label)
        for yi, l, v in zip(yy, left, share):
            if v >= 9:
                ax_b.text(l + v / 2, yi, f"{v:.0f}", va="center", ha="center", fontsize=6.8, color="white" if k < 2 else st.INK)
        left += share
    ax_b.set_yticks(yy)
    ax_b.set_yticklabels(scopes)
    ax_b.set_xlim(0, 100)
    ax_b.set_ylim(-0.6, len(scopes) + 1.05)
    ax_b.set_xlabel("Isolation on all mapped roads by\nclass of the closed road (%)")
    ax_b.tick_params(axis="y", length=0)
    ax_b.legend(loc="upper left", handlelength=0.9, handletextpad=0.5, borderaxespad=0.0, labelspacing=0.22)
    st.despine(ax_b)
    st.panel_letter(ax_b, "b", dx=-0.62, dy=1.01)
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
