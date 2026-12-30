"""Global landslide hazard on roads and the isolation of settled population

Figure 7. What isolation follows across one-degree cells: the loss of
explained variance when each predictor is shuffled, and isolation by hazard on
the roads and the share of road length with no other mapped route.

Author: Rakibul Ahasan
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAME = "Fig7_hazard_and_network_form"
MAP_LABEL = {"major": "Major roads", "five": "Five road classes", "all": "All mapped roads", "paved": "Roads not tagged unpaved"}
MAP_COLOR = {"major": "#9AA1A9", "five": "#E69F00", "all": "#0072B2", "paved": "#009E73"}
INCOME_COLOR = {"Low income": "#5B2A86", "Lower middle income": "#E69F00", "Upper middle income": "#0072B2", "High income": "#009E73", "Unclassified": "#9AA1A9"}
INCOME = ["High income", "Upper middle income", "Lower middle income", "Low income"]
GRID, DENSITY, LEVEL = "landscan_2026", "density_1500", 50000

def build(data: Path):
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from matplotlib.colors import LogNorm

    import landslide_frame as fr
    import landslide_style as st

    st.apply_rc(min_pt=6.8)
    drivers = pd.read_csv(data / "isolation_drivers.csv")
    drivers = drivers[(drivers["level"] == LEVEL) & drivers["reading"].str.startswith("random forest") & drivers["term"].str.startswith("loss")]
    grid = pd.read_csv(data / "isolation_by_hazard_and_network_form.csv")
    label = {"log_closures_per_100_km": "Expected closures per 100 km", "no_alternative_share": "Road length with no other route", "log_km_per_1000_residents": "Road length per resident",
             "major_road_share": "Share of major roads", "unpaved_share": "Share tagged unpaved", "log_residents": "Residents of the cell", "log_gdp_per_person": "Income per person",
             "government_effectiveness": "Government effectiveness"}
    group = {"log_closures_per_100_km": "#12284C", "no_alternative_share": "#3B7CB6", "log_km_per_1000_residents": "#3B7CB6", "major_road_share": "#3B7CB6", "unpaved_share": "#3B7CB6",
             "log_residents": "#9AA1A9", "log_gdp_per_person": "#E69F00", "government_effectiveness": "#E69F00"}
    drivers = drivers.assign(name=drivers["term"].str.replace("loss of R squared when ", "").str.replace(" is shuffled", "")).sort_values("estimate")

    fig = plt.figure(figsize=(fr.NATURE_FULL_W, 2.95))
    ax_a = fig.add_axes([0.255, 0.17, 0.225, 0.745])
    ax_b = fig.add_axes([0.60, 0.17, 0.30, 0.745])
    cax = fig.add_axes([0.915, 0.17, 0.014, 0.745])

    y = np.arange(len(drivers))
    ax_a.barh(y, np.maximum(drivers["estimate"], 0), color=[group[n] for n in drivers["name"]], height=0.68)
    for yi, v in zip(y, drivers["estimate"]):
        ax_a.text(max(v, 0) + 0.025, yi, f"{max(v, 0):.2f}", va="center", ha="left", fontsize=6.8, color=st.INK)
    ax_a.set_yticks(y)
    ax_a.set_yticklabels([label[n] for n in drivers["name"]])
    ax_a.set_xlim(0, 1.5)
    ax_a.set_xlabel("Loss of explained variance\nwhen shuffled")
    ax_a.tick_params(axis="y", length=0)
    st.despine(ax_a)
    st.panel_letter(ax_a, "a", dx=-1.08, dy=1.02)

    hazard_edges = ["0", "0.001", "0.01", "0.03", "0.1", "0.3", "1", "3", ""]
    form_edges = ["0", "10", "20", "30", "40", "50", "60", "100"]
    image = np.full((7, 8), np.nan)
    ok = grid[grid["cells"] >= 10]
    image[ok["form_bin"].astype(int), ok["hazard_bin"].astype(int)] = np.maximum(ok["person_days_per_1000_residents"], 1e-3)
    mesh = ax_b.pcolormesh(np.arange(9), np.arange(8), image, cmap=st.SEQ_BLUE, norm=LogNorm(1e-3, 1e2), edgecolors="white", linewidth=0.5)
    last = int(ok["hazard_bin"].max()) + 1
    ax_b.set_xlim(0, last)
    ax_b.set_xticks(np.arange(last + 1))
    ax_b.set_xticklabels(hazard_edges[:last + 1])
    ax_b.set_yticks(np.arange(8))
    ax_b.set_yticklabels(form_edges)
    ax_b.set_xlabel("Expected closures a year per 100 km of road")
    ax_b.set_ylabel("Road length with no other\nmapped route (%)")
    ax_b.tick_params(length=2)
    for s in ax_b.spines.values():
        s.set_visible(False)
    bar = fig.colorbar(mesh, cax=cax)
    bar.set_label("Person-days a year per 1,000 residents")
    bar.set_ticks([1e-3, 1e-2, 1e-1, 1, 10, 100])
    bar.set_ticklabels(["0.001", "0.01", "0.1", "1", "10", "100"])
    bar.outline.set_visible(False)
    st.panel_letter(ax_b, "b", dx=-0.22, dy=1.02)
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
