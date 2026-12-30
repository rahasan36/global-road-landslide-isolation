"""Global landslide hazard on roads and the isolation of settled population

Figure 3. Isolation reported on the major-road map split into total
disconnection and secondary access, the detour times on other mapped roads and
the unpaved share of those detours.

Author: Rakibul Ahasan
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAME = "Fig3_secondary_access_and_detours"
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
    split = pd.read_csv(data / "disconnection_and_secondary_access.csv")
    split = split[(split["grid"] == GRID) & (split["density"] == DENSITY) & (split["level"] == LEVEL)].set_index("scope")
    times = pd.read_csv(data / "detour_time_distribution.csv")
    detours = pd.read_csv(data / "detour_summary.csv").set_index("scope")
    scopes = ["World"] + INCOME
    dark, light = "#12284C", "#A9CCE3"

    fig = plt.figure(figsize=(fr.NATURE_FULL_W, 2.75))
    ax_a = fig.add_axes([0.155, 0.185, 0.225, 0.715])
    ax_b = fig.add_axes([0.47, 0.185, 0.205, 0.715])
    ax_c = fig.add_axes([0.835, 0.185, 0.145, 0.715])

    y = np.arange(len(scopes))[::-1]
    total = np.array([split.at[s, "major_road_map_person_days"] for s in scopes])
    cut = np.array([split.at[s, "totally_disconnected_person_days"] for s in scopes])
    ax_a.barh(y, 100 * cut / total, color=dark, height=0.66, label="Total disconnection")
    ax_a.barh(y, 100 * (total - cut) / total, left=100 * cut / total, color=light, height=0.66, label="Secondary access")
    for yi, c, t in zip(y, cut, total):
        ax_a.text(100 * c / t + 2.5, yi, f"{100 * (t - c) / t:.0f}%", va="center", ha="left", fontsize=6.8, color=st.INK)
    ax_a.set_yticks(y)
    ax_a.set_yticklabels(scopes)
    ax_a.set_xlim(0, 100)
    ax_a.set_ylim(-0.6, len(scopes) + 0.75)
    ax_a.set_xlabel("Share of isolation on the\nmajor-road map (%)")
    ax_a.tick_params(axis="y", length=0)
    ax_a.legend(loc="upper left", ncol=1, handlelength=0.9, handletextpad=0.5, borderaxespad=0.0, labelspacing=0.25)
    st.despine(ax_a)
    st.panel_letter(ax_a, "a", dx=-0.62, dy=1.02)

    finite = times[np.isfinite(times["detour_minutes"])]
    for s in INCOME:
        d = finite[finite["scope"] == s]
        ax_b.plot(d["detour_minutes"], d["stretches_pct"], color=INCOME_COLOR[s], lw=1.1, label=s)
    d = finite[finite["scope"] == "World"]
    ax_b.plot(d["detour_minutes"], d["stretches_pct"], color=st.INK, lw=1.4, label="World")
    ax_b.plot(d["detour_minutes"], d["person_days_pct"], color=st.INK, lw=1.1, ls=(0, (3, 2)), label="World, by person-days")
    ax_b.set_yticks([0, 20, 40, 60, 80, 100])
    ax_b.set_xscale("log")
    ax_b.set_xlim(0.3, 720)
    ax_b.set_xticks([1, 10, 60, 720])
    ax_b.set_xticklabels(["1", "10", "60", "720"])
    ax_b.minorticks_off()
    ax_b.set_ylim(0, 138)
    ax_b.set_xlabel("Detour on other mapped roads\n(minutes)")
    ax_b.set_ylabel("Stretches with a detour\nno longer (%)")
    ax_b.legend(loc="upper left", handlelength=1.5, handletextpad=0.5, borderaxespad=0.0, labelspacing=0.2, fontsize=6.8)
    ax_b.spines["left"].set_bounds(0, 100)
    st.despine(ax_b)
    st.panel_letter(ax_b, "b", dx=-0.34, dy=1.02)

    v = [detours.at[s, "detour_km_unpaved_pct"] for s in scopes]
    ax_c.barh(y, v, color=[st.INK] + [INCOME_COLOR[s] for s in INCOME], height=0.66)
    for yi, vi in zip(y, v):
        ax_c.text(vi + 1.0, yi, f"{vi:.0f}", va="center", ha="left", fontsize=6.8, color=st.INK)
    ax_c.set_yticks(y)
    ax_c.set_yticklabels(scopes)
    ax_c.set_xlim(0, 48)
    ax_c.set_ylim(-0.6, len(scopes) + 0.75)
    ax_c.set_xlabel("Detour length tagged\nunpaved (%)")
    ax_c.tick_params(axis="y", length=0)
    st.despine(ax_c)
    st.panel_letter(ax_c, "c", dx=-0.95, dy=1.02)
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
