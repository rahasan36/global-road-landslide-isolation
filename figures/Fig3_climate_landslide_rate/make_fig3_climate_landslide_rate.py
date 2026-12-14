"""Landslide isolation concentrates on single-access mountain roads

Author: Rakibul Ahasan
"""
import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
NAME = "Fig3_climate_landslide_rate"
LABELED = ["WAF", "CAF", "SAS", "SEA", "TIB", "EAS", "NWS", "SCA", "MED", "WCA"]


def build(data_dir: Path):
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.ticker import NullLocator

    import landslide_style as st
    import landslide_robinson as rb
    import landslide_frame as fr

    st.apply_rc(min_pt=6.8)
    cty = pd.read_csv(data_dir / "country_rate_change_ssp585_2080.csv")
    scen = pd.read_csv(data_dir / "added_isolation_by_scenario.csv")
    reg = pd.read_csv(data_dir / "region_rate_change_ssp585_2080.csv")
    ovl = pd.read_csv(data_dir / "hazard_overlap_ratio.csv")

    C_SSP = {"SSP2-4.5": "#0072B2", "SSP5-8.5": "#E69F00"}
    fig = plt.figure(figsize=(fr.NATURE_FULL_W, 6.15))

    ax_a = fig.add_axes([0.025, 0.455, 0.950, 0.520])
    rb.draw_globe(ax_a, borders=False, graticule=True, zorder=0)
    breaks = [10, 20, 30, 40, 50]
    colors = ["#FBF0E6", "#F5D4B3", "#ECAC75", "#D97F38", "#BA4E0C", "#752D04"]
    iso_col = {
        r.iso3: ("#EAE8E4" if r.minimal_baseline else colors[min(int(np.digitize(r.rate_change_pct, breaks, right=True)), len(colors) - 1)])
        for r in cty.itertuples(index=False)
    }
    rb.draw_choropleth(ax_a, iso_col, default_color="#EAE8E4", border_color="#FFFFFF", border_lw=0.22, zorder=1.0)
    rb.frame(ax_a)
    fr.discrete_colorbar(
        ax_a, breaks, colors, labels=["0", "10", "20", "30", "40", "50"],
        title="Change in landslide rate by 2080, SSP5-8.5 (%)", loc=(0.385, 0.110), sw=0.044, sh=0.040, fs=6.9,
        arrow_end=False, title_align="left", bg_box=False,
    )
    for t in ax_a.texts:
        if t.get_text().startswith("Change in landslide rate"):
            t.set_fontweight("normal")
    ax_a.legend(handles=[Patch(facecolor="#EAE8E4", edgecolor="#BDBAB4", lw=0.5, label="Minimal baseline hazard")],
                loc="lower left", bbox_to_anchor=(0.072, 0.150), fontsize=6.9, frameon=False, handlelength=1.1, handleheight=0.9)
    st.fig_letter(fig, 0.012, 0.962, "a")

    y0, h = 0.088, 0.285
    ax_b = fig.add_axes([0.085, y0, 0.215, h])
    x = np.arange(len(scen))
    med = scen["added_person_days"].to_numpy() / 1e6
    lo = scen["added_person_days_p10"].to_numpy() / 1e6
    hi = scen["added_person_days_p90"].to_numpy() / 1e6
    ax_b.bar(x, med, width=0.62, color=[C_SSP[s] for s in scen["ssp"]], zorder=2)
    ax_b.errorbar(x, med, yerr=[med - lo, hi - med], fmt="none", ecolor=st.INK, elinewidth=0.9, capsize=2.6, capthick=0.9, zorder=3)
    for xi, m, top in zip(x, med, hi):
        ax_b.text(xi, top + 0.03, f"{m:.2f}", ha="center", va="bottom", fontsize=6.8, color=st.INK)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels([str(y) for y in scen["year"]])
    ax_b.set_ylim(0, 1.25)
    ax_b.set_ylabel("Added isolated person-days\nper year (million)")
    ax_b.legend(handles=[Patch(facecolor=c, label=k) for k, c in C_SSP.items()], loc="upper left", fontsize=6.9, handlelength=1.0,
                handleheight=0.8, borderpad=0.1, labelspacing=0.3)
    st.despine(ax_b)
    st.fig_letter(fig, 0.012, y0 + h + 0.012, "b")

    ax_c = fig.add_axes([0.405, y0, 0.225, h])
    xs, ys = reg["earthquake_share_pct"].to_numpy(), reg["rate_change_pct"].to_numpy()
    slope, intercept = np.polyfit(xs, ys, 1)
    xx = np.array([0.0, xs.max() + 2.0])
    ax_c.plot(xx, intercept + slope * xx, color="#8A9099", lw=0.9, ls=(0, (4, 2)), zorder=1)
    ax_c.scatter(xs, ys, s=10 + 95 * reg["baseline_rate_km"] / reg["baseline_rate_km"].max(), facecolor="#E69F00",
                 edgecolor=st.INK, lw=0.4, alpha=0.9, zorder=3, clip_on=False)
    offsets = {"WAF": (5, 3), "CAF": (5, -8), "SAS": (5, 3), "SEA": (6, -9), "TIB": (5, 4), "EAS": (-7, -10), "NWS": (6, 4),
               "SCA": (-7, 4), "MED": (6, -9), "WCA": (5, 4)}
    for r in reg[reg["ar6"].isin(LABELED)].itertuples(index=False):
        dx, dy = offsets[r.ar6]
        ax_c.annotate(r.ar6, xy=(r.earthquake_share_pct, r.rate_change_pct), xytext=(dx, dy), textcoords="offset points",
                      ha="left" if dx > 0 else "right", fontsize=6.8, color=st.INK, zorder=4, path_effects=fr.HALO_T)
    ax_c.set_xlim(-2, 80)
    ax_c.set_ylim(0, 62)
    ax_c.set_xlabel("Earthquake share of baseline hazard (%)")
    ax_c.set_ylabel("Change in landslide rate\nby 2080, SSP5-8.5 (%)")
    st.despine(ax_c)
    st.fig_letter(fig, 0.335, y0 + h + 0.012, "c")

    ax_d = fig.add_axes([0.810, y0, 0.165, h])
    o = ovl.iloc[::-1].reset_index(drop=True)
    yy = np.arange(len(o))
    ax_d.barh(yy, o["overlap_ratio"], height=0.62, color="#0072B2", zorder=2)
    ax_d.axvline(1.0, color=st.INK, lw=0.9, ls=(0, (3, 2)), zorder=3)
    for yi, v in zip(yy, o["overlap_ratio"]):
        ax_d.text(v + 0.03, yi, f"{v:.2f}", ha="left", va="center", fontsize=6.8, color=st.INK, path_effects=fr.HALO_T, zorder=4)
    ax_d.set_yticks(yy)
    ax_d.set_yticklabels([s.replace(", ", ",\n") for s in o["hazard"]])
    ax_d.tick_params(axis="y", length=0)
    ax_d.set_xlim(0, 1.5)
    ax_d.set_xticks([0, 0.5, 1.0, 1.5])
    ax_d.set_xlabel("Observed to expected overlap")
    st.despine(ax_d)
    st.fig_letter(fig, 0.655, y0 + h + 0.012, "d")
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(HERE))
    ap.add_argument("--data", default=str(REPO / "data" / "figures" / "tables" / "_future_all_centers"))
    a = ap.parse_args()
    os.environ.setdefault("MPLBACKEND", "Agg")
    sys.path[:0] = [str(REPO / "common")]
    import landslide_frame as fr

    fig = build(Path(a.data))
    png, pdf = fr.save_figure(fig, a.out, NAME)
    print(png)


if __name__ == "__main__":
    main()
