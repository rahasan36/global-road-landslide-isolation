"""Landslide isolation concentrates on single-access mountain roads

Author: Rakibul Ahasan
"""
import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
NAME = "EDFig8_isolating_links"
INCOME = {"Low income": "#5B2A86", "Lower middle income": "#E69F00", "Upper middle income": "#0072B2", "High income": "#009E73"}


def build(data_dir: Path):
    import numpy as np
    import pandas as pd
    import geopandas as gpd
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import NullLocator

    import landslide_style as st
    import landslide_frame as fr
    from landslide_config import NE_COUNTRIES

    st.apply_rc(min_pt=6.8)
    links = pd.read_csv(data_dir / "isolation_links.csv")
    links = links[links["scenario"] == "five_classes"].sort_values("person_days", ascending=False).reset_index(drop=True)
    ne = gpd.read_file(NE_COUNTRIES)
    name_of = dict(zip(ne["ADM0_A3"], ne["NAME"]))
    name_of.update({"COD": "DR Congo", "LAO": "Laos", "PNG": "Papua New Guinea"})
    fig = plt.figure(figsize=(fr.NATURE_FULL_W, 4.55))
    y0, h = 0.115, 0.820

    top = links.head(25).iloc[::-1].reset_index(drop=True)
    ax_a = fig.add_axes([0.235, y0, 0.260, h])
    yy = np.arange(len(top))
    ax_a.barh(yy, top["person_days"] / 1e3, height=0.66, color=[INCOME[g] for g in top["income_group"]], zorder=2)
    ax_a.set_yticks(yy)
    ax_a.set_yticklabels([f"{name_of.get(i, i)}, {c.capitalize()}, {l:,.0f} km" for i, c, l in zip(top["iso3"], top["cls"], top["length_km"])])
    ax_a.set_ylim(-0.7, len(top) - 0.3)
    ax_a.tick_params(axis="y", length=0)
    ax_a.set_xlabel("Isolated person-days per year (thousand)")
    ax_a.legend(handles=[Patch(facecolor=c, label=g) for g, c in INCOME.items()], loc="lower right", fontsize=6.9, handlelength=1.0,
                handleheight=0.8, borderpad=0.1, labelspacing=0.3)
    st.despine(ax_a)
    st.fig_letter(fig, 0.010, y0 + h + 0.025, "a")

    ax_b = fig.add_axes([0.640, y0, 0.335, h])
    ax_b.scatter((100 * links["p_closure"]).clip(lower=0.001), links["isolated_residents_if_closed"] / 1e3,
                 s=6 + 70 * np.sqrt(links["person_days"] / links["person_days"].max()),
                 c=[INCOME[g] for g in links["income_group"]], edgecolor=st.INK, lw=0.3, alpha=0.85, zorder=3, clip_on=False)
    ax_b.set_xscale("log")
    ax_b.set_yscale("log")
    ax_b.set_xlim(0.0007, 60)
    ax_b.set_ylim(40, 4000)
    ax_b.set_xticks([0.001, 0.01, 0.1, 1, 10])
    ax_b.set_xticklabels(["≤0.001", "0.01", "0.1", "1", "10"])
    ax_b.set_yticks([50, 100, 500, 1000, 3000])
    ax_b.set_yticklabels(["50", "100", "500", "1,000", "3,000"])
    ax_b.xaxis.set_minor_locator(NullLocator())
    ax_b.yaxis.set_minor_locator(NullLocator())
    ax_b.set_xlabel("Annual closure probability (%)")
    ax_b.set_ylabel("Residents isolated if the link closes (thousand)")
    st.despine(ax_b)
    st.fig_letter(fig, 0.560, y0 + h + 0.025, "b")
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
