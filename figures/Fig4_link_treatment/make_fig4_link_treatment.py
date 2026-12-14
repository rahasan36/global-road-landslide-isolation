"""Landslide isolation concentrates on single-access mountain roads

Author: Rakibul Ahasan
"""
import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
NAME = "Fig4_link_treatment"
REGION_LABEL = {
    "Central Asia & Iran-Zagros": "Central Asia and Zagros",
    "Southeast Asia & Maritime": "Southeast Asia",
    "Himalaya & South Asia": "Himalaya and South Asia",
    "Andes (Northern & Central)": "Northern and central Andes",
    "East African Rift & Highlands": "East African Rift",
    "Mediterranean & Caucasus": "Mediterranean and Caucasus",
    "Himalaya & Tibetan Plateau": "Tibetan Plateau",
    "East Asia & Pacific Rim": "East Asia and Pacific",
    "Central America & Caribbean": "Central America",
}
LABELED = ["IDN", "TJK", "BGD", "MMR", "MDG"]


def build(data_dir: Path):
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import NullLocator

    import landslide_style as st
    import landslide_robinson as rb
    import landslide_frame as fr

    st.apply_rc(min_pt=6.8)
    curve = pd.read_csv(data_dir / "isolation_removed_by_budget.csv")
    cty = pd.read_csv(data_dir / "treatment_by_country.csv")
    cty["per_million"] = cty["person_days_removed"] / (cty["spend_usd"] / 1e6)

    INCOME = {"Low income": "#5B2A86", "Lower middle income": "#E69F00", "Upper middle income": "#0072B2", "High income": "#009E73"}
    C_BYPASS, C_STAB = "#0072B2", "#E69F00"
    fig = plt.figure(figsize=(fr.NATURE_FULL_W, 8.35))

    ax_a = fig.add_axes([0.085, 0.760, 0.385, 0.205])
    lines = [("mixed", "Bypass and stabilization", st.INK, "-", 1.9), ("bypass_only", "Bypass only", C_BYPASS, (0, (4, 2)), 1.2),
             ("stabilization_only", "Stabilization only", C_STAB, (0, (5, 1.5, 1, 1.5)), 1.2),
             ("damage_ranked_strategic_roads", "Ranked by avoided damage", "#8A9099", (0, (1, 1.6)), 1.5)]
    for mode, lab, col, ls, lw in lines:
        s = curve[(curve["mode"] == mode) & (curve["budget_usd_bn"] <= 10)].sort_values("budget_usd_bn")
        ax_a.plot(s["budget_usd_bn"], s["isolation_removed_pct"], color=col, ls=ls, lw=lw, label=lab, zorder=3)
    band = curve[(curve["mode"] == "mixed") & curve["isolation_removed_pct_p05"].notna() & (curve["budget_usd_bn"] <= 10)].sort_values("budget_usd_bn")
    ax_a.fill_between(band["budget_usd_bn"], band["isolation_removed_pct_p05"], band["isolation_removed_pct_p95"], color="#BFC5CC", lw=0, zorder=1)
    ax_a.set_xscale("log")
    ax_a.set_xlim(0.1, 10)
    ax_a.set_xticks([0.1, 0.25, 0.5, 1, 2, 5, 10])
    ax_a.set_xticklabels(["0.1", "0.25", "0.5", "1", "2", "5", "10"])
    ax_a.xaxis.set_minor_locator(NullLocator())
    ax_a.set_ylim(-2, 100)
    ax_a.set_xlabel("Budget (USD billion)")
    ax_a.set_ylabel("Isolation removed (%)")
    ax_a.legend(loc="center right", bbox_to_anchor=(1.0, 0.36), fontsize=6.9, handlelength=2.2, borderpad=0.1, labelspacing=0.3)
    st.despine(ax_a)
    st.fig_letter(fig, 0.012, 0.972, "a")

    ax_b = fig.add_axes([0.615, 0.760, 0.360, 0.205])
    mixed = curve[curve["mode"] == "mixed"].sort_values("budget_usd_bn")
    full = mixed[mixed["links_bypass"] + mixed["links_stabilization"] == (mixed["links_bypass"] + mixed["links_stabilization"]).max()].iloc[0]
    pick = pd.concat([mixed[mixed["budget_usd_bn"].isin([0.1, 0.25, 0.5, 1.0])], full.to_frame().T], ignore_index=True)
    xb = np.arange(len(pick))
    nb, ns = pick["links_bypass"].astype(float).to_numpy(), pick["links_stabilization"].astype(float).to_numpy()
    ax_b.bar(xb, nb, width=0.62, color=C_BYPASS, zorder=2)
    ax_b.bar(xb, ns, width=0.62, bottom=nb, color=C_STAB, zorder=2)
    for xi, t in zip(xb, nb + ns):
        ax_b.text(xi, t + 6, f"{int(t):,}", ha="center", va="bottom", fontsize=6.8, color=st.INK)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(["0.1", "0.25", "0.5", "1", f"{float(full['spent_usd']) / 1e9:.2f}"])
    ax_b.set_ylim(0, 400)
    ax_b.set_xlabel("Budget (USD billion)")
    ax_b.set_ylabel("Treated links")
    ax_b.legend(handles=[Patch(facecolor=C_BYPASS, label="Bypass"), Patch(facecolor=C_STAB, label="Slope stabilization")], loc="upper left",
                fontsize=6.9, handlelength=1.0, handleheight=0.8, borderpad=0.1, labelspacing=0.3)
    st.despine(ax_b)
    st.fig_letter(fig, 0.535, 0.972, "b")

    ax_c = fig.add_axes([0.025, 0.340, 0.950, 0.375])
    rb.draw_globe(ax_c, borders=False, graticule=True, zorder=0)
    breaks = [10, 100, 500, 2000]
    colors = ["#E3F1EC", "#B5DCCD", "#74BCA3", "#2E9273", "#0A5C45"]
    iso_col = {r.iso3: colors[min(int(np.digitize(r.per_million, breaks, right=True)), len(colors) - 1)] for r in cty.itertuples(index=False)}
    rb.draw_choropleth(ax_c, iso_col, default_color="#EAE8E4", border_color="#FFFFFF", border_lw=0.22, zorder=1.0)
    rb.frame(ax_c)
    fr.discrete_colorbar(
        ax_c, breaks, colors, labels=["0", "10", "100", "500", "2k"],
        title="Isolated person-days removed per USD 1 million", loc=(0.385, 0.135), sw=0.046, sh=0.040, fs=6.9,
        arrow_end=False, title_align="left", bg_box=False,
    )
    for t in ax_c.texts:
        if t.get_text().startswith("Isolated person-days removed"):
            t.set_fontweight("normal")
    ax_c.legend(handles=[Patch(facecolor="#EAE8E4", edgecolor="#BDBAB4", lw=0.5, label="No link treated")], loc="lower left",
                bbox_to_anchor=(0.115, 0.215), fontsize=6.9, frameon=False, handlelength=1.1, handleheight=0.9)
    st.fig_letter(fig, 0.012, 0.712, "c")

    y0, h = 0.058, 0.225
    reg = cty[cty["mountain_region"].isin(REGION_LABEL)].groupby("mountain_region")[["person_days_removed", "spend_usd"]].sum()
    reg["per_million"] = reg["person_days_removed"] / (reg["spend_usd"] / 1e6)
    reg = reg.sort_values("per_million")
    ax_d = fig.add_axes([0.245, y0, 0.225, h])
    yy = np.arange(len(reg))
    ax_d.barh(yy, reg["per_million"], height=0.62, color="#2E9273", zorder=2)
    for yi, v in zip(yy, reg["per_million"]):
        ax_d.text(v * 1.18, yi, f"{v:,.0f}", ha="left", va="center", fontsize=6.8, color=st.INK)
    ax_d.set_xscale("log")
    ax_d.set_xlim(1, 30000)
    ax_d.set_xticks([1, 10, 100, 1000, 10000])
    ax_d.set_xticklabels(["1", "10", "100", "1k", "10k"])
    ax_d.xaxis.set_minor_locator(NullLocator())
    ax_d.set_yticks(yy)
    ax_d.set_yticklabels([REGION_LABEL[r] for r in reg.index])
    ax_d.tick_params(axis="y", length=0)
    ax_d.set_xlabel("Person-days removed per USD 1 million")
    st.despine(ax_d)
    st.fig_letter(fig, 0.012, y0 + h + 0.014, "d")

    ax_e = fig.add_axes([0.615, y0, 0.360, h])
    shown = cty[cty["person_days_removed"] >= 1.0]
    sx, sy = shown["spend_usd"] / 1e6, shown["person_days_removed"] / 1e3
    for k in (10, 100, 1000, 10000):
        xx = np.array([0.5, 500.0])
        ax_e.plot(xx, xx * k / 1e3, color="#D9D7D3", lw=0.7, ls=(0, (4, 2)), zorder=1)
    ax_e.scatter(sx, sy, s=24, c=[INCOME[g] for g in shown["income_group"]], edgecolor=st.INK, lw=0.35, zorder=3, clip_on=False)
    offsets = {"IDN": (6, -3), "TJK": (-6, 4), "BGD": (6, -7), "MMR": (6, 4), "MDG": (-6, 4), "PHL": (6, -9)}
    for r in cty[cty["iso3"].isin(LABELED)].itertuples(index=False):
        dx, dy = offsets[r.iso3]
        ax_e.annotate(r.iso3, xy=(r.spend_usd / 1e6, r.person_days_removed / 1e3), xytext=(dx, dy), textcoords="offset points",
                      ha="left" if dx > 0 else "right", fontsize=6.8, color=st.INK, zorder=4, path_effects=fr.HALO_T)
    ax_e.set_xscale("log")
    ax_e.set_yscale("log")
    ax_e.set_xlim(0.5, 500)
    ax_e.set_ylim(6e-4, 3e3)
    ax_e.set_xticks([1, 10, 100])
    ax_e.set_xticklabels(["1", "10", "100"])
    ax_e.set_yticks([1e-3, 1e-2, 1e-1, 1, 10, 100, 1000])
    ax_e.set_yticklabels(["0.001", "0.01", "0.1", "1", "10", "100", "1,000"])
    ax_e.xaxis.set_minor_locator(NullLocator())
    ax_e.yaxis.set_minor_locator(NullLocator())
    ax_e.set_xlabel("Spending when every link is treated (USD million)")
    ax_e.set_ylabel("Person-days removed\nper year (thousand)")
    ax_e.legend(handles=[Line2D([], [], marker="o", color="none", markerfacecolor=c, markeredgecolor=st.INK, markeredgewidth=0.35,
                                markersize=4.8, label=g) for g, c in INCOME.items()],
                loc="lower right", fontsize=6.9, handletextpad=0.2, labelspacing=0.3, borderpad=0.1)
    st.despine(ax_e)
    st.fig_letter(fig, 0.535, y0 + h + 0.014, "e")
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(HERE))
    ap.add_argument("--data", default=str(REPO / "data" / "figures" / "tables" / "_adaptation_all_centers"))
    a = ap.parse_args()
    os.environ.setdefault("MPLBACKEND", "Agg")
    sys.path[:0] = [str(REPO / "common")]
    import landslide_frame as fr

    fig = build(Path(a.data))
    png, pdf = fr.save_figure(fig, a.out, NAME)
    print(png)


if __name__ == "__main__":
    main()
