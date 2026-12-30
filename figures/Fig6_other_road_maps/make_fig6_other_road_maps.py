"""Global landslide hazard on roads and the isolation of settled population

Figure 6. Isolation on two less complete road maps against the main road map
by country, GRIP4 and the main map as it stood in January 2018, the isolation
that a budget fails to remove when stretches are ranked on them, and isolation
after a random share of the minor-road edges is removed from the main map.

Author: Rakibul Ahasan
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAME = "Fig6_other_road_maps"
INCOME_COLOR = {"Low income": "#5B2A86", "Lower middle income": "#E69F00", "Upper middle income": "#0072B2", "High income": "#009E73", "Unclassified": "#9AA1A9"}
INCOME = ["High income", "Upper middle income", "Lower middle income", "Low income"]
RANKED = {"major": ("Major roads", "#9AA1A9"), "grip4": ("GRIP4", "#CC79A7"), "earlier_2018": ("Map of January 2018", "#D55E00")}
LABELS = {"KGZ": ("Kyrgyzstan", -3, 7), "CHN": ("China", 6, 0), "MEX": ("Mexico", 6, 0), "IND": ("India", -6, 0),
          "MDG": ("Madagascar", -6, 0), "PNG": ("Papua New Guinea", 6, 0)}
LEVEL = 50000


def build(data: Path):
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from matplotlib.lines import Line2D

    import landslide_frame as fr
    import landslide_style as st

    st.apply_rc(min_pt=6.8)
    grip = pd.read_csv(data / "grip4_against_main_by_country.csv")
    grip = grip[(grip["level"] == LEVEL) & (grip["person_days_main"] >= 100) & (grip["person_days_grip4"] > 0)]
    early = pd.read_csv(data / "earlier_2018_against_main_by_country.csv")
    early = early[(early["level"] == LEVEL) & (early["person_days_main"] >= 100) & (early["person_days_earlier_2018"] > 0)]
    budget = {"major": pd.read_csv(data / "cost_of_isolation.csv").query("level == @LEVEL and map == 'major'"),
              "grip4": pd.read_csv(data / "cost_of_isolation_ranked_on_grip4.csv").query("level == @LEVEL"),
              "earlier_2018": pd.read_csv(data / "cost_of_isolation_ranked_on_earlier_2018.csv").query("level == @LEVEL")}

    thin = pd.read_csv(data / "thinning_summary.csv")
    thin = thin[thin["level"] == LEVEL]

    fig = plt.figure(figsize=(fr.NATURE_FULL_W, 5.5))
    ax_a = fig.add_axes([0.09, 0.585, 0.37, 0.375])
    ax_b = fig.add_axes([0.61, 0.585, 0.37, 0.375])
    ax_c = fig.add_axes([0.09, 0.085, 0.37, 0.375])
    ax_d = fig.add_axes([0.61, 0.085, 0.37, 0.375])

    for ax, table, key in ((ax_a, grip, "grip4"), (ax_b, early, "earlier_2018")):
        ax.axhline(1.0, color=st.INK, lw=0.7, zorder=1)
        ax.axvline(1.0, color=st.MUTED, lw=0.6, ls=(0, (3, 2)), zorder=1)
        ax.scatter(table[f"km_{key}"] / table["km_main"], table[f"person_days_{key}"] / table["person_days_main"], s=15,
                   c=[INCOME_COLOR[g] for g in table["income_group"]], edgecolors="white", linewidths=0.35, zorder=3)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.minorticks_off()
        st.despine(ax)
    ax_a.set_xlim(0.05, 4)
    ax_a.set_ylim(0.004, 150)
    ax_a.set_xticks([0.1, 0.25, 0.5, 1, 2])
    ax_a.set_xticklabels(["0.1", "0.25", "0.5", "1", "2"])
    ax_a.set_yticks([0.01, 0.1, 1, 10, 100])
    ax_a.set_yticklabels(["0.01", "0.1", "1", "10", "100"])
    ax_a.set_xlabel("Road length on GRIP4 relative\nto the main road map")
    ax_a.set_ylabel("Isolation on GRIP4 relative\nto the main road map")
    ax_a.legend(handles=[Line2D([], [], marker="o", ls="", ms=4.5, mfc=INCOME_COLOR[g], mec="white", mew=0.4, label=g) for g in INCOME], loc="lower left", handletextpad=0.3, labelspacing=0.22, borderaxespad=0.2)
    st.panel_letter(ax_a, "a", dx=-0.21, dy=1.02)

    ax_b.set_xlim(0.22, 1.15)
    ax_b.set_ylim(0.3, 20)
    ax_b.set_xticks([0.3, 0.5, 0.75, 1])
    ax_b.set_xticklabels(["0.3", "0.5", "0.75", "1"])
    ax_b.set_yticks([0.5, 1, 2, 5, 10])
    ax_b.set_yticklabels(["0.5", "1", "2", "5", "10"])
    ax_b.set_xlabel("Road length on the map of January 2018\nrelative to the main road map")
    ax_b.set_ylabel("Isolation on the map of January 2018\nrelative to the main road map")
    for _, r in early[early["iso3"].isin(LABELS)].iterrows():
        text, dx, dy = LABELS[r["iso3"]]
        ax_b.annotate(text, (r["km_earlier_2018"] / r["km_main"], r["person_days_earlier_2018"] / r["person_days_main"]), xytext=(dx, dy), textcoords="offset points",
                      ha="left" if dx > 0 else "right", va="center", fontsize=6, color=st.INK)
    st.panel_letter(ax_b, "b", dx=-0.21, dy=1.02)

    for key, (label, color) in RANKED.items():
        t = budget[key].sort_values("budget_usd_bn")
        ax_c.plot(t["budget_usd_bn"], t["cost_of_isolation_pct_of_removable"], marker="o", ms=3.8, lw=1.2, color=color, mec="white", mew=0.4, label=label)
    ax_c.set_xscale("log")
    ax_c.set_xticks([0.1, 0.25, 0.5, 1, 2, 5, 10])
    ax_c.set_xticklabels(["0.1", "0.25", "0.5", "1", "2", "5", "10"])
    ax_c.minorticks_off()
    ax_c.set_ylim(0, 105)
    ax_c.set_xlabel("Budget (USD billion)")
    ax_c.set_ylabel("Cost of isolation (% of the isolation\nremoved when ranked on the main map)")
    ax_c.legend(title="Stretches ranked on", loc="lower left", handlelength=1.5, handletextpad=0.5, labelspacing=0.22, borderaxespad=0.2, alignment="left")
    st.despine(ax_c)
    st.panel_letter(ax_c, "c", dx=-0.21, dy=1.02)

    removed = "share_of_lower_class_edges_removed_pct"
    for s, color in [(g, INCOME_COLOR[g]) for g in INCOME] + [("World", st.INK)]:
        t = thin[thin["scope"] == s].sort_values(removed)
        ax_d.plot(np.r_[0.0, t[removed]], np.r_[1.0, t["thinned_over_full"]], marker="o", ms=4.2 if s == "World" else 3.8, lw=1.6 if s == "World" else 1.1,
                  color=color, mec="white", mew=0.4, label=s, zorder=4 if s == "World" else 3)
    world = thin[thin["scope"] == "World"].sort_values(removed)
    kept, = ax_d.plot(np.r_[0.0, world[removed]], np.r_[1.0, world["residents_with_a_route_thinned_mean"] / world["residents_with_a_route_full_map"]], marker="s", ms=3.6, lw=1.1,
                      ls=(0, (4, 2)), color=st.INK, mfc="white", mec=st.INK, mew=0.8, zorder=2)
    ax_d.axhline(1.0, color=st.MUTED, lw=0.6, ls=(0, (3, 2)), zorder=1)
    ax_d.set_xticks([0, 10, 25, 50])
    ax_d.set_xlim(-2, 53)
    ax_d.set_ylim(0, 2.05)
    ax_d.set_xlabel("Secondary, tertiary and local edges removed at random (%)")
    ax_d.set_ylabel("Relative to the full main road map")
    handles, labels = ax_d.get_legend_handles_labels()
    first = ax_d.legend(handles[-1:] + handles[:-1], labels[-1:] + labels[:-1], title="Isolation", loc="upper right", handlelength=1.5, handletextpad=0.5, labelspacing=0.22, borderaxespad=0.2, alignment="left")
    ax_d.add_artist(first)
    ax_d.legend([kept], ["Residents with a route, world"], loc="lower left", handlelength=2.2, handletextpad=0.5, borderaxespad=0.2)
    st.despine(ax_d)
    st.panel_letter(ax_d, "d", dx=-0.21, dy=1.02)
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
