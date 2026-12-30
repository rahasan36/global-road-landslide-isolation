"""Global landslide hazard on roads and the isolation of settled population

Figure 1. Landslide isolation of all settled population on all mapped roads:
person-days a year by one-degree cell, the leading countries and the share of
isolation on the leading stretches.

Author: Rakibul Ahasan
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAME = "Fig1_isolation_on_all_roads"


def build(data: Path):
    import geopandas as gpd
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from matplotlib.collections import PolyCollection
    from matplotlib.patches import Patch

    import landslide_frame as fr
    import landslide_robinson as rb
    import landslide_style as st
    from landslide_config import NE_COUNTRIES

    st.apply_rc(min_pt=6.8)
    income_color = {"Low income": "#5B2A86", "Lower middle income": "#E69F00", "Upper middle income": "#0072B2", "High income": "#009E73", "Unclassified": "#9AA1A9"}
    cells = pd.read_csv(data / "isolation_by_cell.csv")
    cells = cells[(cells["map"] == "all") & (cells["person_days"] >= 1.0)]
    country = pd.read_csv(data / "isolation_by_country.csv")
    country = country[country["level"] == 50000].sort_values("person_days_all", ascending=False)
    curve = pd.read_csv(data / "stretch_concentration.csv")
    curve = curve[curve["map"] == "all"]
    world = gpd.read_file(NE_COUNTRIES, ignore_geometry=True)
    names = dict(zip(world["ADM0_A3"], world["NAME"]))
    names.update({"COD": "DR Congo", "LAO": "Laos", "PNG": "Papua New Guinea"})

    fig = plt.figure(figsize=(fr.NATURE_FULL_W, 6.15))
    ax_a = fig.add_axes([0.035, 0.435, 0.93, 0.545])
    ax_b = fig.add_axes([0.20, 0.065, 0.30, 0.325])
    ax_c = fig.add_axes([0.63, 0.065, 0.335, 0.325])

    rb.draw_globe(ax_a)
    rb.draw_graticule(ax_a)
    breaks = [10, 100, 1000, 10000, 100000]
    colors = ["#DCE9F2", "#A9CCE3", "#6FA8D0", "#3B7CB6", "#1F4E8C", "#12284C"]
    lon, lat = cells["lon"].to_numpy(float), cells["lat"].to_numpy(float)
    corners = [rb.project(lon + dx, np.clip(lat + dy, rb.LAT_LIM[0], rb.LAT_LIM[1])) for dx, dy in ((0, 0), (1, 0), (1, 1), (0, 1))]
    polygons = np.stack([np.column_stack(c) for c in corners], axis=1)
    whole = np.ptp(polygons[:, :, 0], axis=1) < 0.05 * 2 * rb.X_MAX
    ax_a.add_collection(PolyCollection(polygons[whole], facecolors=fr.classed(cells["person_days"].to_numpy()[whole], breaks, colors), edgecolors="none", zorder=3))
    rb.frame(ax_a)
    fr.discrete_colorbar(ax_a, breaks, colors, labels=["1", "10", "100", "1,000", "10,000", "100,000"], title="Person-days of isolation a year", loc=(0.455, 0.125), sw=0.056, sh=0.032,
                         arrow_end=False, title_align="left")
    st.panel_letter(ax_a, "a", dx=0.0, dy=0.955)

    top = country.head(15).iloc[::-1]
    y = np.arange(len(top))
    ax_b.barh(y, top["person_days_all"] / 1e6, color=[income_color[g] for g in top["income_group"]], height=0.72)
    for yi, v in zip(y, top["person_days_all"] / 1e6):
        ax_b.text(v + 0.02, yi, f"{v:.2f}", va="center", ha="left", fontsize=6.8, color=st.INK)
    ax_b.set_yticks(y)
    ax_b.set_yticklabels([names.get(c, c) for c in top["iso3"]])
    ax_b.set_ylim(-0.6, len(top) - 0.4)
    ax_b.set_xlim(0, 1.12 * top["person_days_all"].max() / 1e6)
    ax_b.set_xlabel("Person-days of isolation a year (million)")
    ax_b.tick_params(axis="y", length=0)
    st.despine(ax_b)
    used = [g for g in income_color if g in set(top["income_group"])]
    ax_b.legend(handles=[Patch(color=income_color[g], label=g) for g in used], loc="lower right", handlelength=0.9, handletextpad=0.5, borderaxespad=0.2)
    st.panel_letter(ax_b, "b", dx=-0.62, dy=1.01)

    ax_c.plot(curve["leading_stretches"], curve["share_of_isolation_pct"], color=st.INK, lw=1.4)
    for k in (100, 1000, 10000):
        v = float(np.interp(k, curve["leading_stretches"], curve["share_of_isolation_pct"]))
        ax_c.plot([k], [v], "o", ms=4.2, mfc="white", mec=st.INK, mew=0.9, zorder=4)
        ax_c.annotate(f"{v:.0f}%", (k, v), xytext=(-5, 5), textcoords="offset points", ha="right", va="bottom", fontsize=7.0)
    ax_c.set_xscale("log")
    ax_c.set_xlim(1, 1.2e6)
    ax_c.set_ylim(0, 102)
    ax_c.set_xticks([1, 10, 100, 1000, 10000, 100000, 1000000])
    ax_c.set_xticklabels(["1", "10", "100", "1,000", "10,000", "100,000", "1 million"])
    ax_c.set_xlabel("Leading stretches of road")
    ax_c.set_ylabel("Share of isolation (%)")
    st.despine(ax_c)
    st.panel_letter(ax_c, "c", dx=-0.17, dy=1.01)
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
