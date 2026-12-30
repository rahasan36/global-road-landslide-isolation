"""Global landslide hazard on roads and the isolation of settled population

Figure 5. Isolation removed by a budget when stretches are ranked on each road
map and counted on all mapped roads, with a further ranking on all mapped roads
that funds major roads alone, and the spending that goes to stretches with less
than 0.1 person-days a year on all mapped roads.

Author: Rakibul Ahasan
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAME = "Fig5_cost_of_isolation"
MAP_LABEL = {"major": "Major roads", "five": "Five road classes", "all": "All mapped roads", "paved": "Roads not tagged unpaved"}
MAP_COLOR = {"major": "#9AA1A9", "five": "#E69F00", "all": "#0072B2", "paved": "#009E73"}
INCOME_COLOR = {"Low income": "#5B2A86", "Lower middle income": "#E69F00", "Upper middle income": "#0072B2", "High income": "#009E73", "Unclassified": "#9AA1A9"}
INCOME = ["High income", "Upper middle income", "Lower middle income", "Low income"]
GRID, DENSITY, LEVEL = "landscan_2026", "density_1500", 50000
ELIGIBLE = "major_roads_ranked_on_all_roads"

def build(data: Path):
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    import landslide_frame as fr
    import landslide_style as st

    st.apply_rc(min_pt=6.8)
    budget = pd.read_csv(data / "cost_of_isolation.csv")
    budget = budget[budget["level"] == LEVEL]
    maps = ["all", "five", "paved", "major"]
    markers = {"all": "o", "five": "s", "paved": "^", "major": "D"}

    fig = plt.figure(figsize=(fr.NATURE_FULL_W, 2.85))
    ax_a = fig.add_axes([0.075, 0.175, 0.395, 0.735])
    ax_b = fig.add_axes([0.585, 0.175, 0.395, 0.735])
    for m in maps:
        b = budget[budget["map"] == m].sort_values("budget_usd_bn")
        ax_a.plot(b["budget_usd_bn"], b["person_days_removed_on_all_roads"] / 1e6, marker=markers[m], ms=4.2, lw=1.2, color=MAP_COLOR[m], mec="white", mew=0.4, label=MAP_LABEL[m])
        if m != "all":
            ax_b.plot(b["budget_usd_bn"], 100 * b["spending_on_stretches_with_no_isolation_on_all_roads_usd"] / b["spent_usd"], marker=markers[m], ms=4.2, lw=1.2, color=MAP_COLOR[m], mec="white", mew=0.4, label=MAP_LABEL[m])
    b = budget[budget["map"] == ELIGIBLE].sort_values("budget_usd_bn")
    ax_a.plot(b["budget_usd_bn"], b["person_days_removed_on_all_roads"] / 1e6, marker=markers["major"], ms=4.2, lw=1.2, ls=(0, (4, 2)), color=MAP_COLOR["all"], mfc="white", mec=MAP_COLOR["all"], mew=0.8,
              label="All mapped roads, with\nmajor roads alone funded")
    for ax in (ax_a, ax_b):
        ax.set_xscale("log")
        ax.set_xticks([0.1, 0.25, 0.5, 1, 2, 5, 10])
        ax.set_xticklabels(["0.1", "0.25", "0.5", "1", "2", "5", "10"])
        ax.minorticks_off()
        ax.set_xlabel("Budget (USD billion)")
        st.despine(ax)
    ax_a.set_ylabel("Isolation removed on all mapped roads\n(million person-days a year)")
    ax_a.set_ylim(0, None)
    ax_a.legend(loc="upper left", title="Stretches ranked on", alignment="left", handlelength=1.6, handletextpad=0.5, labelspacing=0.25)
    ax_b.set_ylabel("Spending on stretches under 0.1 person-days\na year on all mapped roads (%)")
    ax_b.set_ylim(0, 100)
    ax_b.legend(loc="lower left", title="Stretches ranked on", alignment="left", handlelength=1.6, handletextpad=0.5, labelspacing=0.25)
    st.panel_letter(ax_a, "a", dx=-0.17, dy=1.02)
    st.panel_letter(ax_b, "b", dx=-0.17, dy=1.02)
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
