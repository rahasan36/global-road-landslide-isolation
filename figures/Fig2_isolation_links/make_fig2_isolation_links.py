"""Landslide isolation concentrates on single-access mountain roads

Author: Rakibul Ahasan
"""
import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
NAME = "Fig2_isolation_links"

SCENARIOS = ["strategic", "five_classes", "plus_local", "plus_tracks"]
SCENARIO_LABEL = {
    "strategic": "Strategic roads",
    "five_classes": "Five road classes",
    "plus_local": "Plus local roads",
    "plus_tracks": "Plus tracks",
}
INSETS = [
    {"id": "TJK_anzob", "iso3": "TJK", "bbox": [67.8, 70.1, 38.3, 40.4], "label": "Tajikistan", "scale_km": 50},
    {"id": "NPL_west", "iso3": "NPL", "bbox": [80.6, 83.4, 27.4, 29.3], "label": "Nepal", "scale_km": 50},
]


def build(data_dir: Path, inset_dir: Path):
    import numpy as np
    import pandas as pd
    import geopandas as gpd
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter, NullLocator
    from shapely import wkt as shapely_wkt

    import landslide_style as st
    import landslide_robinson as rb
    import landslide_frame as fr
    from landslide_config import NE_COUNTRIES

    st.apply_rc(min_pt=6.8)
    links = pd.read_csv(data_dir / "isolation_links.csv")
    cty = pd.read_csv(data_dir / "isolation_by_country.csv")
    ne = gpd.read_file(NE_COUNTRIES)
    name_of = dict(zip(ne["ADM0_A3"], ne["NAME"]))
    name_of.update({"COD": "DR Congo", "LAO": "Laos", "PNG": "Papua New Guinea"})

    C_NONE, C_LOWER, C_MESH, C_MINOR, C_CITY = "#5B2A86", "#009E73", "#6E7781", "#C5CAD1", "#E69F00"
    INCOME = {
        "Low income": "#5B2A86",
        "Lower middle income": "#E69F00",
        "Upper middle income": "#0072B2",
        "High income": "#009E73",
    }
    SCEN_COLOR = {"strategic": "#9AA1A9", "five_classes": "#1A1A1A", "plus_local": "#0072B2", "plus_tracks": "#E69F00"}

    central = links[links["scenario"] == "five_classes"].sort_values("person_days", ascending=False).reset_index(drop=True)

    fig = plt.figure(figsize=(fr.NATURE_FULL_W, 8.95))

    ax_a = fig.add_axes([0.025, 0.612, 0.950, 0.368])
    rb.draw_globe(ax_a, borders=False, graticule=True, zorder=0)
    breaks = [1e3, 1e4, 1e5, 5e5]
    colors = ["#DCE7F6", "#B5CCEC", "#7FA6DC", "#3F78C4", "#173F86"]
    vals = dict(zip(cty["iso3"], cty["person_days_five_classes"]))
    iso_col = {
        iso: ("#EAE8E4" if (pd.isna(v) or v < 1.0) else colors[min(int(np.digitize(v, breaks, right=True)), len(colors) - 1)])
        for iso, v in vals.items()
    }
    rb.draw_choropleth(ax_a, iso_col, default_color="#EAE8E4", border_color="#FFFFFF", border_lw=0.22, zorder=1.0)
    lx, ly = rb.project(central["lon"].to_numpy(), central["lat"].to_numpy())
    size_of = lambda v: 3.0 + 135.0 * np.sqrt(np.asarray(v, float) / 3.0e5)
    order = np.argsort(central["person_days"].to_numpy())[::-1]
    ax_a.scatter(lx[order], ly[order], s=size_of(central["person_days"].to_numpy()[order]), facecolor=C_CITY,
                 edgecolor=st.INK, lw=0.35, alpha=0.88, zorder=4)
    for meta, letter, off in zip(INSETS, ["b", "c"], [(-13, 9), (-17, -3)]):
        x0, x1, y0, y1 = meta["bbox"]
        pad = 1.4
        px, py = rb.project([x0 - pad, x1 + pad, x1 + pad, x0 - pad, x0 - pad], [y0 - pad, y0 - pad, y1 + pad, y1 + pad, y0 - pad])
        ax_a.plot(px, py, color=st.INK, lw=0.9, zorder=6)
        mx, my = rb.project(0.5 * (x0 + x1), 0.5 * (y0 + y1))
        ax_a.annotate(letter, xy=(mx, my), xytext=off, textcoords="offset points", fontsize=7.6, fontweight="bold",
                      color=st.INK, zorder=7, path_effects=fr.HALO_T)
    rb.frame(ax_a)
    fr.discrete_colorbar(
        ax_a, breaks, colors, labels=["0", "1k", "10k", "100k", "500k"],
        title="Isolated person-days per year", loc=(0.385, 0.150), sw=0.046, sh=0.036, fs=6.9,
        arrow_end=False, title_align="left", bg_box=False,
    )
    for t in ax_a.texts:
        if t.get_text() == "Isolated person-days per year":
            t.set_fontweight("normal")
    handles = [
        Line2D([], [], marker="o", color="none", markerfacecolor=C_CITY, markeredgecolor=st.INK, markeredgewidth=0.4,
               markersize=float(np.sqrt(size_of(v))), label=lab)
        for v, lab in [(1e4, "10k"), (1e5, "100k"), (3e5, "300k")]
    ]
    leg = ax_a.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.075, 0.150), fontsize=6.9, frameon=False,
                      title="Link without alternative\n(person-days per year)", title_fontsize=6.9, ncol=3,
                      columnspacing=0.9, handletextpad=0.2, labelspacing=0.9, borderpad=0.2)
    leg._legend_box.align = "left"
    st.fig_letter(fig, 0.012, 0.966, "a")

    def draw_inset(ax, meta):
        x0, x1, y0, y1 = meta["bbox"]
        cos_lat = np.cos(np.deg2rad(0.5 * (y0 + y1)))
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_aspect(1.0 / cos_lat, adjustable="datalim")
        ax.set_facecolor("#F5F4F0")
        sub = ne.cx[x0 - 1.5:x1 + 1.5, y0 - 1.5:y1 + 1.5]
        sub.plot(ax=ax, facecolor="#F5F4F0", edgecolor="#C8C5BE", linewidth=0.45, zorder=1)
        sub[sub["ADM0_A3"] == meta["iso3"]].plot(ax=ax, facecolor="#FFFFFF", edgecolor="#A8A59E", linewidth=0.55, zorder=1.5)
        edges = pd.read_parquet(inset_dir / f"{meta['id']}_edges.parquet")
        style = {"lower": (C_MINOR, 0.32, 2.0), "strategic": (C_MESH, 0.70, 2.5), "lower_class": (C_LOWER, 1.15, 3.0), "none": (C_NONE, 1.55, 3.5)}
        for status, (col, lw, z) in style.items():
            segs = []
            for w in edges.loc[edges["status"] == status, "wkt"]:
                g = shapely_wkt.loads(w)
                for part in (g.geoms if hasattr(g, "geoms") else [g]):
                    segs.append(np.asarray(part.coords)[:, :2])
            if segs:
                ax.add_collection(LineCollection(segs, colors=col, linewidths=lw, zorder=z, capstyle="round"))
        cities = pd.read_csv(inset_dir / f"{meta['id']}_cities.csv")
        dom = cities[cities["iso3"] == meta["iso3"]]
        ax.scatter(dom["x"], dom["y"], s=10 + 46 * np.sqrt(dom["p15"] / 1.1e6), facecolor=C_CITY, edgecolor=st.INK, lw=0.45, zorder=5)
        for r in dom.head(2).itertuples(index=False):
            if isinstance(r.name, str):
                ax.annotate(r.name.split(" [")[0], xy=(r.x, r.y), xytext=(5, 4), textcoords="offset points", fontsize=6.9,
                            color=st.INK, zorder=6, path_effects=fr.HALO_T)
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.apply_aspect()
        ax0, ax1 = ax.get_xlim()
        ay0, ay1 = ax.get_ylim()
        deg = meta["scale_km"] / (111.32 * cos_lat)
        sx, sy = ax0 + 0.05 * (ax1 - ax0), ay0 + 0.07 * (ay1 - ay0)
        ax.plot([sx, sx + deg], [sy, sy], color=st.INK, lw=1.4, solid_capstyle="butt", zorder=7)
        ax.text(sx + deg / 2, sy + 0.025 * (ay1 - ay0), f"{meta['scale_km']} km", ha="center", va="bottom", fontsize=6.9,
                color=st.INK, zorder=7, path_effects=fr.HALO_T)
        ax.text(0.04, 0.955, meta["label"], transform=ax.transAxes, ha="left", va="top", fontsize=7.2, color=st.INK,
                zorder=8, path_effects=fr.HALO_T)
        ax.set_xticks(np.arange(np.ceil(ax0), np.floor(ax1) + 0.01, 1.0))
        ax.set_yticks(np.arange(np.ceil(ay0), np.floor(ay1) + 0.01, 1.0))
        ax.xaxis.set_major_formatter(FuncFormatter(fr.format_lon))
        ax.yaxis.set_major_formatter(FuncFormatter(fr.format_lat))
        ax.tick_params(axis="both", labelsize=6.8, length=2.2, pad=1.5)
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor(st.INK)
            sp.set_linewidth(0.8)

    row2_y, row2_h = 0.338, 0.205
    for meta, letter, x in zip(INSETS, ["b", "c"], [0.070, 0.385]):
        axi = fig.add_axes([x, row2_y, 0.250, row2_h])
        draw_inset(axi, meta)
        st.fig_letter(fig, x - 0.058, row2_y + row2_h + 0.004, letter)
    fig.legend(
        handles=[
            Line2D([], [], color=C_NONE, lw=1.9, label="Strategic road with no alternative"),
            Line2D([], [], color=C_LOWER, lw=1.5, label="Alternative on secondary or tertiary road"),
            Line2D([], [], color=C_MESH, lw=1.0, label="Alternative on strategic road"),
            Line2D([], [], color=C_MINOR, lw=0.8, label="Secondary or tertiary road"),
            Line2D([], [], marker="o", color="none", markerfacecolor=C_CITY, markeredgecolor=st.INK, markersize=4.8,
                   markeredgewidth=0.45, label="Urban center"),
        ],
        loc="lower center", bbox_to_anchor=(0.352, row2_y + row2_h + 0.022), ncol=3, frameon=False, fontsize=6.9,
        columnspacing=1.2, handlelength=1.6, handletextpad=0.5, labelspacing=0.35,
    )

    ax_d = fig.add_axes([0.745, row2_y, 0.230, row2_h])
    for s in SCENARIOS:
        v = np.sort(links.loc[links["scenario"] == s, "person_days"].to_numpy())[::-1]
        cum = 100.0 * np.cumsum(v) / v.sum()
        ax_d.plot(np.arange(1, len(v) + 1), cum, color=SCEN_COLOR[s], lw=1.7 if s == "five_classes" else 1.1,
                  zorder=4 if s == "five_classes" else 3, label=SCENARIO_LABEL[s])
        ax_d.scatter([len(v)], [100.0], s=11, color=SCEN_COLOR[s], zorder=5, clip_on=False)
    ax_d.set_xscale("log")
    ax_d.set_xlim(1, 3000)
    ax_d.set_ylim(0, 100)
    ax_d.set_yticks([0, 25, 50, 75, 100])
    ax_d.set_xticks([1, 10, 100, 1000])
    ax_d.set_xticklabels(["1", "10", "100", "1,000"])
    ax_d.xaxis.set_minor_locator(NullLocator())
    ax_d.set_xlabel("Links ranked by isolation")
    ax_d.set_ylabel("Cumulative share of\nperson-days (%)")
    ax_d.legend(loc="lower right", bbox_to_anchor=(1.06, 0.0), fontsize=6.8, handlelength=1.2, handletextpad=0.4,
                labelspacing=0.3, borderpad=0.1)
    st.despine(ax_d)
    st.fig_letter(fig, 0.668, row2_y + row2_h + 0.004, "d")

    row3_y, row3_h = 0.052, 0.215
    top = central.head(15).iloc[::-1].reset_index(drop=True)
    ax_e = fig.add_axes([0.205, row3_y, 0.270, row3_h])
    y = np.arange(len(top))
    xv = top["person_days"].to_numpy() / 1e3
    ax_e.hlines(y, 1.0, xv, color="#D9D7D3", lw=0.8, zorder=1)
    p = top["p_closure"].to_numpy()
    psize = lambda q: 9.0 + 62.0 * np.sqrt(np.asarray(q, float) / 0.3)
    ax_e.scatter(xv, y, s=psize(p), color=[INCOME[g] for g in top["income_group"]], edgecolor=st.INK,
                 lw=0.4, zorder=3, clip_on=False)
    ax_e.set_xscale("log")
    ax_e.set_xlim(10, 600)
    ax_e.set_xticks([10, 30, 100, 300])
    ax_e.set_xticklabels(["10", "30", "100", "300"])
    ax_e.xaxis.set_minor_locator(NullLocator())
    ax_e.set_yticks(y)
    ax_e.set_yticklabels([f"{name_of.get(i, i)}, {c.capitalize()}, {l:,.0f} km" for i, c, l in zip(top["iso3"], top["cls"], top["length_km"])])
    ax_e.set_ylim(-0.7, len(top) - 0.3)
    ax_e.tick_params(axis="y", length=0)
    ax_e.set_xlabel("Isolated person-days per year (thousand)")
    st.despine(ax_e, keep=("bottom",))
    ph = [Line2D([], [], marker="o", color="none", markerfacecolor="#FFFFFF", markeredgecolor=st.INK, markeredgewidth=0.5,
                 markersize=float(np.sqrt(psize(q))), label=f"{q:g}") for q in (0.01, 0.1, 0.3)]
    ax_e.legend(handles=ph, loc="lower right", bbox_to_anchor=(1.03, 0.0), fontsize=6.8, title="Closure probability\nper year",
                title_fontsize=6.8, ncol=3, columnspacing=0.8, handletextpad=0.2, borderpad=0.1)
    st.fig_letter(fig, 0.012, row3_y + row3_h + 0.004, "e")

    sel = cty.sort_values("person_days_strategic", ascending=False).head(15)
    sel = sel.sort_values("person_days_five_classes", ascending=True).reset_index(drop=True)
    ax_f = fig.add_axes([0.640, row3_y, 0.335, row3_h])
    floor = 1.0
    yy = np.arange(len(sel))
    a = np.maximum(sel["person_days_strategic"].to_numpy() / 1e3, floor)
    b = np.maximum(sel["person_days_five_classes"].to_numpy() / 1e3, floor)
    c = np.maximum(sel["person_days_plus_tracks"].to_numpy() / 1e3, floor)
    cols = [INCOME[g] for g in sel["income_group"]]
    ax_f.hlines(yy, np.minimum(a, c), np.maximum(a, c), color="#CFCBC6", lw=1.0, zorder=1)
    ax_f.scatter(a, yy, s=26, facecolor="#FFFFFF", edgecolor=cols, lw=1.0, zorder=3, clip_on=False)
    ax_f.scatter(c, yy, s=20, marker="|", color=cols, lw=1.2, zorder=3, clip_on=False)
    ax_f.scatter(b, yy, s=30, facecolor=cols, edgecolor=st.INK, lw=0.4, zorder=4, clip_on=False)
    ax_f.set_xscale("log")
    ax_f.set_xlim(0.6, 5000)
    ax_f.set_xticks([1, 10, 100, 1000])
    ax_f.set_xticklabels(["≤1", "10", "100", "1,000"])
    ax_f.xaxis.set_minor_locator(NullLocator())
    ax_f.set_yticks(yy)
    ax_f.set_yticklabels([name_of.get(i, i) for i in sel["iso3"]])
    ax_f.set_ylim(-0.7, len(sel) - 0.3)
    ax_f.tick_params(axis="y", length=0)
    ax_f.set_xlabel("Isolated person-days per year (thousand)")
    st.despine(ax_f, keep=("bottom",))
    mh = [
        Line2D([], [], marker="o", color="none", markerfacecolor="#FFFFFF", markeredgecolor=st.INK, markeredgewidth=1.0, markersize=5.0, label="Strategic roads"),
        Line2D([], [], marker="o", color="none", markerfacecolor=st.INK, markeredgecolor=st.INK, markersize=5.2, label="Five road classes"),
        Line2D([], [], marker="|", color="none", markeredgecolor=st.INK, markeredgewidth=1.2, markersize=5.5, label="All road classes"),
    ]
    ax_f.legend(handles=mh, loc="upper left", bbox_to_anchor=(0.03, 1.02), fontsize=6.8, handletextpad=0.2, labelspacing=0.3, borderpad=0.1)
    st.fig_letter(fig, 0.512, row3_y + row3_h + 0.004, "f")

    fig.legend(
        handles=[Line2D([], [], marker="o", color="none", markerfacecolor=col, markeredgecolor=st.INK, markeredgewidth=0.4,
                        markersize=5.2, label=lab) for lab, col in INCOME.items()],
        loc="lower center", bbox_to_anchor=(0.5, row3_y + row3_h + 0.012), ncol=4, frameon=False, fontsize=6.9,
        columnspacing=1.6, handletextpad=0.3,
    )
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(HERE))
    ap.add_argument("--data", default=str(REPO / "data" / "figures" / "tables" / "_topology_all_centers"))
    ap.add_argument("--insets", default=str(REPO / "data" / "interim" / "corridor_insets_five_class"))
    a = ap.parse_args()
    os.environ.setdefault("MPLBACKEND", "Agg")
    sys.path[:0] = [str(REPO / "common")]
    import landslide_frame as fr

    fig = build(Path(a.data), Path(a.insets))
    png, pdf = fr.save_figure(fig, a.out, NAME)
    print(png)


if __name__ == "__main__":
    main()
