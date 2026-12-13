"""Landslide isolation concentrates on single-access mountain roads

Author: Rakibul Ahasan
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
from scipy import stats
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Patch, Rectangle
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

import landslide_style as st
import landslide_robinson as rb
import landslide_frame as fr
from landslide_config import INTERIM_DIR, NE_COUNTRIES


BIV_GRID = [
    ["#EAE8E4", "#8DBCE0", "#0072B2"],
    ["#EFC194", "#A481A7", "#4F468A"],
    ["#D95F18", "#A82A55", "#580A36"],
]


def _load_tables(data_root: Path):
    res = json.loads((data_root / "results.json").read_text(encoding="utf-8"))
    return {
        "res": res,
        "ce": pd.read_csv(data_root / "_exposure" / "country_exposure.csv"),
        "cl": pd.read_csv(data_root / "_exposure" / "class_exposure.csv"),
        "cd": pd.read_csv(data_root / "_damage" / "country_damage.csv"),
        "vd": pd.read_csv(data_root / "_damage" / "variance_decomposition.csv"),
        "mc_s": np.load(data_root / "_damage" / "global_mc_shared.npy"),
        "mc_i": np.load(data_root / "_damage" / "global_mc_indep.npy"),
        "ct": pd.read_csv(data_root / "_topology" / "country_topology_isolation.csv"),
        "bot": pd.read_csv(data_root / "_topology" / "global_bottleneck_links_top250.csv"),
        "ad_c": pd.read_csv(data_root / "_topology" / "adaptation_frontier_curve.csv"),
        "ad_cty": pd.read_csv(data_root / "_topology" / "adaptation_by_country.csv"),
        "fut_c": pd.read_csv(data_root / "_future" / "future_country_scenarios.csv"),
        "fut_a": pd.read_csv(data_root / "_future" / "future_ar6_scenarios.csv"),
        "val_x": pd.read_csv(data_root / "_validation" / "model_cross_checks.csv"),
    }


def _draw_bivariate_key(ax, loc=(0.155, 0.245), size=0.082):
    iax = ax.inset_axes([loc[0], loc[1], size, size * 1.90])
    iax.set_xlim(0, 3)
    iax.set_ylim(0, 3)
    iax.set_aspect("equal")
    iax.add_patch(Rectangle((-1.15, -1.05), 4.35, 4.25, facecolor="white", edgecolor="none", alpha=0.88, zorder=0, clip_on=False))
    for r in range(3):
        for c in range(3):
            iax.add_patch(Rectangle((c, r), 1, 1, facecolor=BIV_GRID[r][c], edgecolor="white", lw=0.45, zorder=2))
    iax.set_xticks([])
    iax.set_yticks([])
    for sp in iax.spines.values():
        sp.set_visible(False)
    iax.annotate("", xy=(3.06, -0.18), xytext=(0.0, -0.18),
                 arrowprops=dict(arrowstyle="->", color=st.INK, lw=0.75), annotation_clip=False)
    iax.annotate("", xy=(-0.18, 3.06), xytext=(-0.18, 0.0),
                 arrowprops=dict(arrowstyle="->", color=st.INK, lw=0.75), annotation_clip=False)
    iax.text(1.5, -0.46, "Rainfall rate", ha="center", va="top", fontsize=6.9, color=st.INK)
    iax.text(-0.48, 1.5, "Seismic rate", ha="right", va="center", rotation=90, fontsize=6.9, color=st.INK)
    return iax


def build_fig1(data_root: Path):
    st.apply_rc(min_pt=6.8)
    T = _load_tables(data_root)
    ce, cl, cd = T["ce"], T["cl"], T["cd"]
    mc_s, mc_i = T["mc_s"] / 1e9, T["mc_i"] / 1e9
    res = T["res"]

    fig = plt.figure(figsize=(fr.NATURE_FULL_W, 7.05))

    ax_a = fig.add_axes([0.025, 0.525, 0.950, 0.455])
    rb.draw_globe(ax_a, borders=False, graticule=True, zorder=0)
    rf_breaks = [5e-4, 5e-3]
    eq_breaks = [5e-5, 1e-3]
    iso_col = {
        r.iso3: BIV_GRID[min(int(np.digitize(max(r.mean_eq_freq, 0.0), eq_breaks)), 2)][
            min(int(np.digitize(max(r.mean_rf_freq, 0.0), rf_breaks)), 2)
        ]
        for r in ce.itertuples(index=False)
    }
    rb.draw_choropleth(ax_a, iso_col, default_color="#EAE8E4", border_color="#FFFFFF", border_lw=0.22, zorder=1.0)
    rb.frame(ax_a)
    _draw_bivariate_key(ax_a, loc=(0.155, 0.245), size=0.082)
    ax_a.text(
        0.525, 0.115,
        "17.53M km roads · 214 countries\n79.0% rainfall · 21.0% seismic rate",
        transform=ax_a.transAxes, ha="center", va="bottom", fontsize=7.0, color=st.INK,
        bbox=dict(fc="white", ec="none", alpha=0.86, pad=1.8), zorder=9,
    )
    st.fig_letter(fig, 0.012, 0.965, "a")

    ax_b = fig.add_axes([0.115, 0.302, 0.365, 0.192])
    class_ead = res["damage"]["road_class_ead_flat"]
    order = ["road_motorway", "road_trunk", "road_primary", "road_secondary", "road_tertiary"]
    labels = ["Motorway", "Trunk", "Primary", "Secondary", "Tertiary"]
    net_sh = [float(cl.loc[cl["cls"] == c, "network_share_pct"].iloc[0]) for c in order]
    ead_sh = [float(class_ead[c]["share_of_global_ead_med_pct"]) for c in order]
    y = np.arange(len(order))
    h = 0.36
    ax_b.barh(y - h / 2, net_sh, height=h, color="#CFCBC6", label="Network length (%)")
    ax_b.barh(y + h / 2, ead_sh, height=h, color=st.BLUE, label="Direct EAD (%)")
    for yi, v in zip(y + h / 2, ead_sh):
        ax_b.text(v + 1.1, yi, f"{v:.1f}%", va="center", ha="left", fontsize=7.0, color=st.INK)
    ax_b.set_yticks(y)
    ax_b.set_yticklabels(labels, fontsize=7.0)
    ax_b.invert_yaxis()
    ax_b.set_xlim(0, 56)
    ax_b.set_xlabel("Share of global total (%)")
    ax_b.legend(loc="center right", bbox_to_anchor=(1.02, 0.35), fontsize=7.2, handlelength=1.1, frameon=False)
    st.despine(ax_b)
    st.fig_letter(fig, 0.012, 0.503, "b")

    ax_c = fig.add_axes([0.605, 0.302, 0.370, 0.192])
    bins = np.linspace(0, 9.0, 44)
    ax_c.hist(mc_s, bins=bins, density=True, color=st.BLUE, alpha=0.35, edgecolor="none", label="Shared across countries")
    ax_c.hist(mc_i, bins=bins, density=True, color=st.ORANGE, alpha=0.58, edgecolor="none", label="Drawn independently")
    med_s = float(np.median(mc_s))
    p05_s, p95_s = np.percentile(mc_s, [5, 95])
    ax_c.axvline(med_s, color=st.INK, lw=1.15, ls="-")
    ax_c.axvline(p05_s, color=st.BLUE, lw=0.85, ls="--")
    ax_c.axvline(p95_s, color=st.BLUE, lw=0.85, ls="--")
    ax_c.text(
        med_s + 0.35, ax_c.get_ylim()[1] * 0.66,
        f"Median USD {med_s:.2f}B\n90% CI: {p05_s:.2f}–{p95_s:.2f}B\n(2.90× indep. width)",
        fontsize=7.0, color=st.INK, va="top",
        bbox=dict(fc="white", ec="none", alpha=0.82, pad=1.4),
    )
    ax_c.set_xlim(0, 9.0)
    ax_c.set_xlabel("Direct expected annual damage (USD billion)")
    ax_c.set_ylabel("Probability density")
    ax_c.legend(loc="upper right", fontsize=7.2, handlelength=1.1, frameon=False)
    st.despine(ax_c)
    st.fig_letter(fig, 0.515, 0.503, "c")

    ax_d = fig.add_axes([0.115, 0.056, 0.365, 0.190])
    vals = np.sort(cd["ead_med_flat"].fillna(0).to_numpy())[::-1]
    cum_pct = np.concatenate([[0.0], 100.0 * np.cumsum(vals) / vals.sum()])
    rank_pct = np.linspace(0.0, 100.0, len(cum_pct))
    ax_d.plot([0, 100], [0, 100], color="#C8C5BF", lw=0.85, ls="--")
    ax_d.fill_between(rank_pct, rank_pct, cum_pct, color="#6B1D5C", alpha=0.10)
    ax_d.plot(rank_pct, cum_pct, color="#6B1D5C", lw=1.65)
    x5, y5 = 100.0 * 5 / len(vals), cum_pct[5]
    x20, y20 = 100.0 * 20 / len(vals), cum_pct[20]
    ax_d.scatter([x5], [y5], color=st.CRIMSON, s=30, zorder=5)
    ax_d.scatter([x20], [y20], color=st.ORANGE, s=30, zorder=5)
    ax_d.annotate(f"Top 5: {y5:.1f}%\n(CHN, IND, JPN, USA, TUR)", xy=(x5, y5), xytext=(15, 44),
                  fontsize=7.0, color=st.CRIMSON, fontweight="bold",
                  arrowprops=dict(arrowstyle="-", color=st.CRIMSON, lw=0.6))
    ax_d.annotate(f"Top 20: {y20:.1f}%", xy=(x20, y20), xytext=(24, 74),
                  fontsize=7.0, color="#B86B00", fontweight="bold",
                  arrowprops=dict(arrowstyle="-", color="#B86B00", lw=0.6))
    ax_d.text(0.97, 0.06, f"Gini = {res['damage']['lorenz_gini']['countries_ead_flat']['gini']:.3f}\n(n = {len(vals)} countries)",
              transform=ax_d.transAxes, ha="right", va="bottom", fontsize=7.2, color=st.INK)
    ax_d.set_xlim(0, 100)
    ax_d.set_ylim(0, 104)
    ax_d.set_xlabel("Countries ranked by direct EAD (%)")
    ax_d.set_ylabel("Cumulative direct EAD (%)")
    st.despine(ax_d)
    st.fig_letter(fig, 0.012, 0.256, "d")

    ax_e = fig.add_axes([0.625, 0.056, 0.350, 0.190])
    vd_g = res["damage"]["variance_decomposition_global_pct"]
    v_labels = ["Damage ratio", "Unit cost", "Slide width", "RF model"]
    v_vals = [vd_g["damage_ratio"], vd_g["unit_cost"], vd_g["w_eff"], vd_g["rf_freq_model"]]
    v_cols = [st.CRIMSON, st.ORANGE, st.TEAL, st.BLUE]
    v_leg = ["Vulnerability (34 curves)", "Unit cost (ROCKS)", "Geometry (20–120 m)", "Hazard (RF mean/med.)"]
    ye = np.arange(len(v_labels))
    ax_e.barh(ye, v_vals, height=0.58, color=v_cols)
    for yi, v in zip(ye, v_vals):
        ax_e.text(v + 1.5, yi, f"{v:.1f}%", va="center", ha="left", fontsize=7.1, color=st.INK, fontweight="bold")
    ax_e.set_yticks(ye)
    ax_e.set_yticklabels(v_labels, fontsize=7.0)
    ax_e.invert_yaxis()
    ax_e.set_xlim(0, 88)
    ax_e.set_xlabel("First-order share of Var(log EAD) (%)")
    handles_e = [Patch(facecolor=c, edgecolor="none", label=lb) for c, lb in zip(v_cols, v_leg)]
    ax_e.legend(handles=handles_e, loc="lower right", bbox_to_anchor=(1.01, 0.02),
                fontsize=6.9, handlelength=0.95, labelspacing=0.25, frameon=False)
    st.despine(ax_e)
    st.fig_letter(fig, 0.515, 0.256, "e")

    return fig


def _draw_corridor_inset(ax, inset_dir: Path, meta: dict, ne_gdf, box_color: str, num_tag: str):
    x0, x1, y0, y1 = meta["bbox"]
    lat_mid = 0.5 * (y0 + y1)
    cos_lat = np.cos(np.deg2rad(lat_mid))
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect(1.0 / cos_lat, adjustable="datalim")

    is_maritime = meta["iso3"] == "PHL"
    ax.set_facecolor("#EAF2F7" if is_maritime else "#F5F4F0")

    try:
        sub_ne = ne_gdf.cx[x0 - 1.5:x1 + 1.5, y0 - 1.5:y1 + 1.5]
        sub_ne.plot(ax=ax, facecolor="#F5F4F0" if is_maritime else "#F7F6F2", edgecolor="#C8C5BE", linewidth=0.45, zorder=1)
        code_col = "ADM0_A3" if "ADM0_A3" in sub_ne.columns else "ISO_A3"
        foc = sub_ne[sub_ne[code_col] == meta["iso3"]]
        if len(foc):
            foc.plot(ax=ax, facecolor="#FFFFFF", edgecolor="#A8A59E", linewidth=0.55, zorder=1.5)
    except Exception:
        pass

    edges = pd.read_parquet(inset_dir / f"{meta['id']}_edges.parquet")
    cities = pd.read_csv(inset_dir / f"{meta['id']}_cities.csv")

    m_e = edges[~edges["is_bridge"]]
    if len(m_e):
        segs_m = np.stack([m_e[["ux", "uy"]].to_numpy(), m_e[["vx", "vy"]].to_numpy()], axis=1)
        ax.add_collection(LineCollection(segs_m, colors="#8D96A0", linewidths=0.55, alpha=0.85, zorder=2.5))

    b_e = edges[edges["is_bridge"]]
    if len(b_e):
        segs_b = np.stack([b_e[["ux", "uy"]].to_numpy(), b_e[["vx", "vy"]].to_numpy()], axis=1)
        ax.add_collection(LineCollection(segs_b, colors=st.CRIMSON, linewidths=1.10, alpha=0.96, zorder=3.5))

    dom_c = cities[cities["iso3"] == meta["iso3"]].copy()
    if len(dom_c):
        sz = 12 + 48 * np.sqrt(dom_c["pop"].to_numpy() / max(dom_c["pop"].max(), 1.0))
        ax.scatter(dom_c["lon"], dom_c["lat"], s=sz, facecolor="#E69F00", edgecolor="#1A1A1A", lw=0.45, alpha=0.92, zorder=5)
        for idx, cr in enumerate(dom_c.head(2).itertuples(index=False)):
            cname = str(cr.name).split(" [")[0][:14]
            if cname and cname.lower() != "nan":
                dy = 5 if idx == 0 else -9
                ax.annotate(cname, xy=(cr.lon, cr.lat), xytext=(4, dy), textcoords="offset points",
                            fontsize=6.8, color=st.INK, fontweight="bold", zorder=6, path_effects=fr.HALO_T)

    ax.apply_aspect()
    ax0, ax1 = ax.get_xlim()
    ay0, ay1 = ax.get_ylim()
    deg_50km = meta["scale_km"] / (111.32 * cos_lat)
    sx0 = ax0 + 0.05 * (ax1 - ax0)
    sy0 = ay0 + 0.09 * (ay1 - ay0)
    ax.plot([sx0, sx0 + deg_50km], [sy0, sy0], color=st.INK, lw=1.5, solid_capstyle="butt", zorder=7)
    ax.text(sx0 + deg_50km / 2, sy0 + 0.03 * (ay1 - ay0), f"{meta['scale_km']} km",
            ha="center", va="bottom", fontsize=6.8, color=st.INK, fontweight="bold", zorder=7, path_effects=fr.HALO_T)

    ax.text(
        0.03, 0.96, f"{num_tag}  {meta['title']}",
        transform=ax.transAxes, ha="left", va="top", fontsize=7.0, fontweight="bold", color=st.INK, zorder=8,
        bbox=dict(fc="white", ec="none", alpha=0.86, pad=1.4),
    )
    sub_txt = meta["subtitle"].replace("yr⁻¹", r"yr$^{-1}$")
    ax.text(
        0.97, 0.03, sub_txt,
        transform=ax.transAxes, ha="right", va="bottom", fontsize=6.8, color=st.CRIMSON, fontweight="bold", zorder=8,
        bbox=dict(fc="white", ec="none", alpha=0.86, pad=1.2),
    )

    lon_ticks = np.arange(np.ceil(ax0), np.floor(ax1) + 0.01, 1.0)
    lat_ticks = np.arange(np.ceil(ay0), np.floor(ay1) + 0.01, 1.0)
    if len(lon_ticks) > 3:
        lon_ticks = lon_ticks[::2]
    if len(lat_ticks) > 3:
        lat_ticks = lat_ticks[::2]
    ax.set_xticks(lon_ticks)
    ax.set_yticks(lat_ticks)
    ax.xaxis.set_major_formatter(FuncFormatter(fr.format_lon))
    ax.yaxis.set_major_formatter(FuncFormatter(fr.format_lat))
    ax.tick_params(axis="both", labelsize=6.8, length=2.2, pad=1.5, color="#5A5A5A", labelcolor="#4A4A4A")

    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor(box_color)
        sp.set_linewidth(1.1)


def build_fig2(data_root: Path):
    st.apply_rc(min_pt=6.8)
    T = _load_tables(data_root)
    ct, cd, bot = T["ct"], T["cd"], T["bot"]
    res = T["res"]
    inset_dir = INTERIM_DIR / "corridor_insets"
    insets_meta = json.loads((inset_dir / "insets_meta.json").read_text(encoding="utf-8"))
    ne_gdf = gpd.read_file(NE_COUNTRIES)

    fig = plt.figure(figsize=(fr.NATURE_FULL_W, 8.75))

    ax_a = fig.add_axes([0.025, 0.608, 0.950, 0.372])
    rb.draw_globe(ax_a, borders=False, graticule=True, zorder=0)
    breaks = [1e3, 1e4, 1e5, 5e5, 1.5e6]
    colors = ["#F4ECEF", "#E8C6D2", "#D689A4", "#BE4A75", "#951848", "#580927"]
    iso_vals = dict(zip(ct["iso3"], ct["exp_iso_person_days_500k_dual"]))
    iso_col = {
        iso: ("#EAE8E4" if (pd.isna(v) or v <= 0) else colors[min(int(np.digitize(v, breaks, right=True)), len(colors) - 1)])
        for iso, v in iso_vals.items()
    }
    rb.draw_choropleth(ax_a, iso_col, default_color="#EAE8E4", border_color="#FFFFFF", border_lw=0.22, zorder=1.0)

    BOT_COL = "#00B4D8"
    top25 = bot.head(25)
    bx, by = rb.project(top25["lon"].to_numpy(), top25["lat"].to_numpy())
    sizes = 12 + 40 * (top25["expected_annual_isolated_person_days"].to_numpy() / top25["expected_annual_isolated_person_days"].max())
    ax_a.scatter(bx, by, s=sizes, facecolor=BOT_COL, edgecolor="#1A1A1A", lw=0.45, alpha=0.95, zorder=4)

    box_cols = ["#0072B2", "#009E73", "#D55E00"]
    tag_offsets = [(8, 9), (-16, -12), (10, -10)]
    for idx, (m, bcol, offs) in enumerate(zip(insets_meta, box_cols, tag_offsets), start=1):
        x0, x1, y0, y1 = m["bbox"]
        pad_d = 1.6
        cx = [x0 - pad_d, x1 + pad_d, x1 + pad_d, x0 - pad_d, x0 - pad_d]
        cy = [y0 - pad_d, y0 - pad_d, y1 + pad_d, y1 + pad_d, y0 - pad_d]
        px, py = rb.project(cx, cy)
        ax_a.plot(px, py, color=bcol, lw=1.2, zorder=6)
        mx, my = rb.project(0.5 * (x0 + x1), 0.5 * (y0 + y1))
        ax_a.annotate(f"{idx}", xy=(mx, my), xytext=offs, textcoords="offset points",
                      fontsize=7.2, fontweight="bold", color=bcol, zorder=7, path_effects=fr.HALO_T)

    rb.frame(ax_a)
    fr.discrete_colorbar(
        ax_a, breaks, colors,
        labels=["0", "1k", "10k", "100k", "500k", "1.5M+"],
        title="Annual isolated pd (≥500k hub)",
        loc=(0.405, 0.145), sw=0.040, sh=0.040, fs=6.9, arrow_end=True, title_align="center", bg_box=True,
    )
    ax_a.scatter([], [], s=28, facecolor=BOT_COL, edgecolor="#1A1A1A", lw=0.45, label="Top 25 single-thread\nbottlenecks")
    ax_a.legend(loc="lower left", bbox_to_anchor=(0.085, 0.24), fontsize=6.9, frameon=True,
                facecolor="white", edgecolor="none", framealpha=0.88, handletextpad=0.35)
    st.fig_letter(fig, 0.012, 0.966, "a")

    fig.legend(
        handles=[
            Line2D([], [], color="#8D96A0", lw=1.1, label="Meshed strategic road"),
            Line2D([], [], color=st.CRIMSON, lw=1.9, label="Zero-redundancy articulation bridge"),
            Line2D([], [], marker="o", color="none", markerfacecolor="#E69F00", markeredgecolor="#1A1A1A",
                   markersize=5.2, markeredgewidth=0.5, label="Urban center (scaled by pop.)"),
        ],
        loc="upper center", bbox_to_anchor=(0.51, 0.604), ncol=3, frameon=False, fontsize=7.1, columnspacing=1.4,
    )

    inset_xs = [0.068, 0.398, 0.728]
    inset_w = 0.252
    inset_y = 0.338
    inset_h = 0.212
    for j, (meta, letter, bcol, ix) in enumerate(zip(insets_meta, ["b", "c", "d"], box_cols, inset_xs)):
        axi = fig.add_axes([ix, inset_y, inset_w, inset_h])
        _draw_corridor_inset(axi, inset_dir, meta, ne_gdf, bcol, str(j + 1))
        st.fig_letter(fig, 0.012 if j == 0 else ix - 0.048, inset_y + inset_h + 0.005, letter)

    igs = ["Low income", "Lower middle income", "Upper middle income", "High income"]
    fig.legend(
        handles=[Patch(facecolor=st.INCOME_COLOR[g], edgecolor="none", label=g) for g in igs],
        loc="upper center", bbox_to_anchor=(0.52, 0.312), ncol=4, frameon=False, fontsize=7.1, handlelength=1.1, columnspacing=1.2,
    )

    ax_e = fig.add_axes([0.075, 0.062, 0.220, 0.205])
    ig_short = ["Low", "Lower\nmid", "Upper\nmid", "High"]
    by_ig = res["topology"]["by_income_group"]
    brg_sh = [by_ig[g]["bridge_len_share_pct"] for g in igs]
    x = np.arange(len(igs))
    bars = ax_e.bar(x, brg_sh, width=0.58, color=[st.INCOME_COLOR[g] for g in igs])
    for b, v in zip(bars, brg_sh):
        ax_e.text(b.get_x() + b.get_width() / 2, v + 1.3, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.0, color=st.INK)
    ax_e.set_xticks(x)
    ax_e.set_xticklabels(ig_short, fontsize=7.0)
    ax_e.set_ylim(0, 57)
    ax_e.set_ylabel("Zero-redundancy bridge share (%)")
    ax_e.text(
        0.97, 0.94,
        f"Bridge hazard ratio\n{res['topology']['global_bridge_hazard_ratio']:.2f}× (64.4% > 1)",
        transform=ax_e.transAxes, ha="right", va="top", fontsize=7.0, color=st.INK,
    )
    st.despine(ax_e)
    st.fig_letter(fig, 0.012, 0.275, "e")

    ax_f = fig.add_axes([0.405, 0.062, 0.245, 0.205])
    m = ct.merge(cd[["iso3", "ead_med_flat"]], on="iso3", how="inner")
    m = m[(m["ead_med_flat"] > 0) & (m["exp_iso_person_days_500k_dual"] > 0)].copy()

    xx = np.logspace(-2.4, 3.1, 100)
    for k_pd_per_M in (10.0, 100.0, 1000.0):
        ax_f.plot(xx, xx * k_pd_per_M, color="#E2E0DB", lw=0.7, ls="--", zorder=0)

    for g in igs:
        sub = m[m["income_group"] == g]
        ax_f.scatter(
            sub["ead_med_flat"] / 1e6,
            sub["exp_iso_person_days_500k_dual"] / 1e3,
            s=22, color=st.INCOME_COLOR[g], alpha=0.86, edgecolor="white", lw=0.35, zorder=3,
        )
    ax_f.set_xscale("log")
    ax_f.set_yscale("log")
    ax_f.set_xlim(4e-3, 1.3e3)
    ax_f.set_ylim(3.0, 9.5e3)
    fr.parallel_line_label(ax_f, 0.01, 10.0, 1.0, 1000.0, r"$10^6$ pd / USD 1M", 0.14, 140.0, offset_pt=3.2, side=1, fontsize=6.8)
    fr.parallel_line_label(ax_f, 1.0, 10.0, 100.0, 1000.0, r"$10^4$ pd / USD 1M", 32.0, 320.0, offset_pt=3.2, side=-1, fontsize=6.8)
    ax_f.set_xlabel("Direct EAD (USD million yr$^{-1}$)")
    ax_f.set_ylabel("Isolated pd (10$^{3}$ yr$^{-1}$)")
    for iso, offs in {"PHL": (-28, 7), "MMR": (11, -2), "NPL": (-29, 10), "AFG": (-29, -2), "COD": (-30, 5), "JPN": (-6, -18)}.items():
        row = m[m["iso3"] == iso]
        if len(row):
            r = row.iloc[0]
            ax_f.annotate(
                iso,
                xy=(r["ead_med_flat"] / 1e6, r["exp_iso_person_days_500k_dual"] / 1e3),
                xytext=offs, textcoords="offset points",
                fontsize=6.8, color=st.INK, fontweight="bold", zorder=6,
                path_effects=fr.HALO_T,
                arrowprops=dict(arrowstyle="-", color=st.MUTED, lw=0.60, shrinkA=1, shrinkB=2.8),
            )
    st.despine(ax_f)
    st.fig_letter(fig, 0.335, 0.275, "f")

    ax_g = fig.add_axes([0.750, 0.062, 0.225, 0.205])
    tot_km = sum(by_ig[g]["network_km"] for g in igs)
    tot_pd = sum(by_ig[g]["exp_iso_person_days_500k_dual"] for g in igs)
    ead_ig = cd[cd["income_group"].isin(igs)].groupby("income_group")["ead_med_flat"].sum()
    tot_ead = float(ead_ig.sum())
    cats = ["Strategic\nlength", "Direct\nEAD", "Isolated\npd"]
    shares = {
        g: [
            100.0 * by_ig[g]["network_km"] / tot_km,
            100.0 * float(ead_ig.get(g, 0.0)) / tot_ead,
            100.0 * by_ig[g]["exp_iso_person_days_500k_dual"] / tot_pd,
        ]
        for g in igs
    }
    x = np.arange(len(cats))
    bottom = np.zeros(len(cats))
    for g in igs:
        vals = np.array(shares[g])
        ax_g.bar(x, vals, bottom=bottom, width=0.54, color=st.INCOME_COLOR[g])
        for xi, b0, v in zip(x, bottom, vals):
            if v >= 9.0:
                ax_g.text(xi, b0 + v / 2, f"{v:.0f}%", ha="center", va="center", fontsize=6.9,
                          color=st.text_on(st.INCOME_COLOR[g]), fontweight="bold")
        bottom += vals
    ax_g.set_xticks(x)
    ax_g.set_xticklabels(cats, fontsize=7.0)
    ax_g.set_ylim(0, 108)
    ax_g.set_ylabel("Share of global total (%)")
    ax_g.text(2.0, 102.0, "98.0% LMIC", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=st.CRIMSON)
    st.despine(ax_g)
    st.fig_letter(fig, 0.680, 0.275, "g")

    return fig


def build_fig3(data_root: Path):
    st.apply_rc(min_pt=6.8)
    T = _load_tables(data_root)
    ce, fut_c, fut_a = T["ce"], T["fut_c"], T["fut_a"]
    res = T["res"]

    fig = plt.figure(figsize=(fr.NATURE_FULL_W, 6.10))

    ax_a = fig.add_axes([0.025, 0.455, 0.950, 0.520])
    rb.draw_globe(ax_a, borders=False, graticule=True, zorder=0)
    f80 = fut_c[fut_c["scenario"] == "ssp585_2080"].merge(
        ce[["iso3", "combined_freq", "trigger_regime"]], on="iso3", how="left"
    )
    breaks = [15, 25, 35, 45, 50]
    colors = ["#FBF0E6", "#F5D4B3", "#ECAC75", "#D97F38", "#BA4E0C", "#752D04"]
    iso_col = {}
    for r in f80.itertuples(index=False):
        if pd.isna(r.combined_val_km) or r.combined_val_km < 15.0 or (not pd.isna(r.combined_freq) and r.combined_freq < 7e-4):
            iso_col[r.iso3] = "#EAE8E4"
        else:
            iso_col[r.iso3] = colors[min(int(np.digitize(r.dual_escalation_pct_med, breaks, right=True)), len(colors) - 1)]
    rb.draw_choropleth(ax_a, iso_col, default_color="#EAE8E4", border_color="#FFFFFF", border_lw=0.22, zorder=1.0)
    rb.frame(ax_a)
    fr.discrete_colorbar(
        ax_a, breaks, colors,
        labels=["<15", "15", "25", "35", "45", "50%+"],
        title="Dual escalation, SSP5-8.5 2080 (%)",
        loc=(0.405, 0.145), sw=0.040, sh=0.040, fs=6.9, arrow_end=True, title_align="center", bg_box=True,
    )
    ax_a.legend(
        handles=[Patch(facecolor="#EAE8E4", edgecolor="#BDBAB4", lw=0.5, label="Minimal baseline")],
        loc="lower left", bbox_to_anchor=(0.108, 0.325), fontsize=6.9, frameon=True, facecolor="white", edgecolor="none", framealpha=0.88, handlelength=1.0,
    )
    ax_a.text(
        0.114, 0.195,
        "Global: +37.3% dual\n(+47.2% RF, EQ fixed)\n+8.98M pd yr$^{-1}$",
        transform=ax_a.transAxes, ha="left", va="bottom", fontsize=6.8, color=st.INK,
        bbox=dict(fc="white", ec="none", alpha=0.86, pad=1.6), zorder=9,
    )
    st.fig_letter(fig, 0.012, 0.962, "a")

    ax_b = fig.add_axes([0.075, 0.080, 0.220, 0.335])
    sc_map = res["future"]["scenarios"]
    keys = ["ssp245_2050", "ssp585_2050", "ssp245_2080", "ssp585_2080"]
    x_lab = ["2050\nSSP2", "2050\nSSP5", "2080\nSSP2", "2080\nSSP5"]
    med = [sc_map[k]["add_iso_person_days_500k_med"] / 1e6 for k in keys]
    lo = [sc_map[k]["add_iso_person_days_500k_gcm_iqr"][0] / 1e6 for k in keys]
    hi = [sc_map[k]["add_iso_person_days_500k_gcm_iqr"][1] / 1e6 for k in keys]
    esc = [sc_map[k]["dual_escalation_pct_med"] for k in keys]
    b_cols = [st.BLUE, st.CRIMSON, st.BLUE, st.CRIMSON]
    x = np.arange(len(keys))
    ax_b.bar(x, med, width=0.56, color=b_cols)
    ax_b.errorbar(x, med, yerr=[np.array(med) - np.array(lo), np.array(hi) - np.array(med)],
                  fmt="none", ecolor=st.INK, elinewidth=0.95, capsize=2.5)
    for xi, v, h_v, e_v in zip(x, med, hi, esc):
        ax_b.text(xi, h_v + 0.35, f"+{v:.1f}M\n(+{e_v:.0f}%)", ha="center", va="bottom", fontsize=6.8, color=st.INK, linespacing=1.05)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(x_lab, fontsize=6.9)
    ax_b.set_ylim(0, 17.5)
    ax_b.set_ylabel("Added isolated pd (M yr$^{-1}$)")
    ax_b.legend(
        handles=[Patch(facecolor=st.BLUE, label="SSP2-4.5"), Patch(facecolor=st.CRIMSON, label="SSP5-8.5")],
        loc="upper left", fontsize=7.0, handlelength=1.0, frameon=False,
    )
    st.despine(ax_b)
    st.fig_letter(fig, 0.012, 0.428, "b")

    ax_c = fig.add_axes([0.388, 0.080, 0.235, 0.335])
    a80 = fut_a[(fut_a["scenario"] == "ssp585_2080") & (fut_a["dual_val_km"] > 500)].copy()
    slope, intercept, r_val, p_val, _ = stats.linregress(a80["eq_tectonic_share_base_pct"], a80["dual_escalation_pct_med"])
    xfit = np.linspace(0, 62, 50)
    ax_c.plot(xfit, intercept + slope * xfit, color="#9E9B95", lw=0.95, ls="--", zorder=1)
    ax_c.scatter(
        a80["eq_tectonic_share_base_pct"],
        a80["dual_escalation_pct_med"],
        s=18 + 125 * (a80["dual_val_km"] / a80["dual_val_km"].max()),
        facecolor=st.ORANGE, edgecolor=st.INK, lw=0.45, alpha=0.84, zorder=3,
    )
    offsets_map = {
        "SAS": (11, 2), "SEA": (12, -8), "TIB": (12, 5), "EAS": (11, -11),
        "SAM": (-4, -15), "NWS": (11, -6), "MED": (6, -13), "WCA": (-8, 13),
        "SCA": (-24, 5),
    }
    for r in a80.itertuples(index=False):
        if r.ar6 in offsets_map:
            ax_c.annotate(
                r.ar6,
                xy=(r.eq_tectonic_share_base_pct, r.dual_escalation_pct_med),
                xytext=offsets_map[r.ar6], textcoords="offset points",
                fontsize=6.8, fontweight="bold", color=st.INK, path_effects=fr.HALO_T,
                arrowprops=dict(arrowstyle="-", color=st.MUTED, lw=0.55, shrinkA=1, shrinkB=3.5),
            )
    ax_c.text(0.04, 0.04, f"r = \u2212{abs(r_val):.2f}\nP = {p_val:.1e}", transform=ax_c.transAxes,
              ha="left", va="bottom", fontsize=7.0, color=st.INK)
    ax_c.set_xlabel("Baseline seismic share (%)")
    ax_c.set_ylabel("2080 SSP5-8.5 escalation (%)")
    ax_c.set_xlim(-3, 70)
    ax_c.set_ylim(10, 58)
    st.despine(ax_c)
    st.fig_letter(fig, 0.318, 0.428, "c")

    ax_d = fig.add_axes([0.745, 0.080, 0.235, 0.335])
    pairs_m = res["exposure"]["co_exposure_500m"]["material"]["pairs"]
    pairs_h = res["exposure"]["co_exposure_500m"]["high"]["pairs"]
    haz_list = [
        ("Drought (High)", pairs_h["drought"]["dependence_ratio"], st.CRIMSON),
        ("Drought (Mat.)", pairs_m["drought"]["dependence_ratio"], st.CRIMSON),
        ("Wildfire (Mat.)", pairs_m["wildfire"]["dependence_ratio"], st.CRIMSON),
        ("Heat (Mat.)", pairs_m["extreme_heat"]["dependence_ratio"], st.BLUE),
        ("River flood", pairs_m["fluvial_flood"]["dependence_ratio"], st.BLUE),
        ("Coastal flood", pairs_m["coastal_flood"]["dependence_ratio"], st.BLUE),
    ]
    y = np.arange(len(haz_list))
    vals = [v for _, v, _ in haz_list]
    cols = [c for _, _, c in haz_list]
    ax_d.axvline(1.0, color=st.MUTED, lw=0.85, ls="--")
    ax_d.barh(y, vals, height=0.58, color=cols)
    for yi, v in zip(y, vals):
        ax_d.text(v + 0.03, yi, f"{v:.2f}×", va="center", ha="left", fontsize=7.0, color=st.INK)
    ax_d.set_yticks(y)
    ax_d.set_yticklabels([lab for lab, _, _ in haz_list], fontsize=7.0)
    ax_d.invert_yaxis()
    ax_d.set_xlim(0, 1.62)
    ax_d.set_xlabel("500 m enrichment ratio")
    ax_d.legend(
        handles=[Patch(facecolor=st.CRIMSON, label="Co-exposed (≥1×)"), Patch(facecolor=st.BLUE, label="Segregated (<1×)")],
        loc="lower right", bbox_to_anchor=(1.02, 0.01), fontsize=6.8, handlelength=0.9, frameon=True, facecolor="white", edgecolor="none", framealpha=0.85,
    )
    st.despine(ax_d)
    st.fig_letter(fig, 0.652, 0.428, "d")

    return fig


def build_fig4(data_root: Path):
    st.apply_rc(min_pt=6.8)
    T = _load_tables(data_root)
    ad_c, ad_cty = T["ad_c"], T["ad_cty"]

    fig = plt.figure(figsize=(fr.NATURE_FULL_W, 8.40))

    ax_a = fig.add_axes([0.090, 0.742, 0.385, 0.215])
    style_map = [
        ("mixed_optimal", "Mixed optimal", st.CRIMSON, "-", 1.8),
        ("bypass_only", "Bypass only", st.BLUE, "--", 1.25),
        ("stabilize_only", "Stabilize only", st.ORANGE, "-.", 1.25),
        ("ead_only", "Direct EAD-only", st.MUTED, ":", 1.35),
    ]
    for mode, lab, col, ls, lw in style_map:
        sub = ad_c[ad_c["mode"] == mode].sort_values("budget_usd_bn")
        ax_a.plot(sub["budget_usd_bn"], sub["pct_global_pd_avoided"], color=col, ls=ls, lw=lw, label=lab)
        if mode == "mixed_optimal":
            mc = sub.dropna(subset=["mc_pct_pd_p05", "mc_pct_pd_p95"])
            ax_a.fill_between(mc["budget_usd_bn"], mc["mc_pct_pd_p05"], mc["mc_pct_pd_p95"],
                              color=col, alpha=0.16, linewidth=0)
    ax_a.set_xscale("log")
    ax_a.set_xlim(0.09, 55)
    ax_a.set_ylim(-2, 105)
    ax_a.set_xlabel("Global capital budget (USD billion)")
    ax_a.set_ylabel("Isolated pd avoided (%)")
    ax_a.annotate("USD 1B: 80.3%\n(251 links)", xy=(1.0, 80.3), xytext=(0.11, 80),
                  fontsize=7.0, fontweight="bold", color=st.CRIMSON,
                  arrowprops=dict(arrowstyle="->", color=st.CRIMSON, lw=0.65))
    ax_a.annotate("USD 10B EAD-only:\n0.18% avoided", xy=(10.0, 0.18), xytext=(2.4, 19),
                  fontsize=6.9, color=st.MUTED,
                  arrowprops=dict(arrowstyle="->", color=st.MUTED, lw=0.65))
    ax_a.legend(loc="center right", bbox_to_anchor=(1.01, 0.45), fontsize=7.0, handlelength=1.4, frameon=False)
    st.despine(ax_a)
    st.fig_letter(fig, 0.012, 0.962, "a")

    ax_b = fig.add_axes([0.585, 0.742, 0.390, 0.215])
    sub_m = ad_c[(ad_c["mode"] == "mixed_optimal") & (ad_c["budget_usd_bn"].isin([0.1, 0.5, 1.0, 2.0, 5.0, 10.0]))].sort_values("budget_usd_bn")
    xb = np.arange(len(sub_m))
    byp_sh = sub_m["bypass_share_of_treated_pct"].to_numpy()
    stb_sh = 100.0 - byp_sh
    ax_b.bar(xb, byp_sh, width=0.56, color=st.BLUE, label="Topological bypass")
    ax_b.bar(xb, stb_sh, bottom=byp_sh, width=0.56, color=st.ORANGE, label="Slope stabilization")
    for xi, v, nt in zip(xb, byp_sh, sub_m["n_links_treated"]):
        ax_b.text(xi, v / 2, f"{v:.0f}%", ha="center", va="center", fontsize=6.9, color="white", fontweight="bold")
        ax_b.text(xi, 103, f"n={int(nt):,}", ha="center", va="bottom", fontsize=6.8, color=st.MUTED)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([f"{b:g}B" for b in sub_m["budget_usd_bn"]], fontsize=7.0)
    ax_b.set_ylim(0, 122)
    ax_b.set_ylabel("Share of treated links (%)")
    ax_b.set_xlabel("Global capital budget (USD)")
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.50, 1.15), ncol=2, fontsize=7.1, handlelength=1.0, frameon=False)
    st.despine(ax_b)
    st.fig_letter(fig, 0.505, 0.962, "b")

    ax_c = fig.add_axes([0.025, 0.312, 0.950, 0.355])
    rb.draw_globe(ax_c, borders=False, graticule=True, zorder=0)
    breaks = [200, 1000, 3000, 8000, 15000]
    colors = ["#EAF6F2", "#C4E7DC", "#8ACDB8", "#48AE90", "#128567", "#004D39"]
    iso_col = {}
    for r in ad_cty.itertuples(index=False):
        if r.spend_5b_usd <= 0 or r.pd_avoided_5b <= 0:
            iso_col[r.iso3] = "#EAE8E4"
        else:
            roi = r.pd_avoided_5b / (r.spend_5b_usd / 1e6)
            iso_col[r.iso3] = colors[min(int(np.digitize(roi, breaks, right=True)), len(colors) - 1)]
    rb.draw_choropleth(ax_c, iso_col, default_color="#EAE8E4", border_color="#FFFFFF", border_lw=0.20, zorder=1.0)
    rb.frame(ax_c)
    fr.discrete_colorbar(
        ax_c, breaks, colors,
        labels=["0", "200", "1k", "3k", "8k", "15k+"],
        title="Efficiency (pd avoided / USD 1M)",
        loc=(0.405, 0.145), sw=0.040, sh=0.042, fs=6.9, arrow_end=True, title_align="center", bg_box=True,
    )
    ax_c.text(
        0.095, 0.21,
        "250-fold return gradient\nacross mountain belts\n80.3% at USD 1.0B",
        transform=ax_c.transAxes, ha="left", va="bottom", fontsize=6.8, color=st.INK,
        bbox=dict(fc="white", ec="none", alpha=0.86, pad=1.6), zorder=9,
    )
    st.fig_letter(fig, 0.012, 0.662, "c")

    ax_d = fig.add_axes([0.188, 0.056, 0.325, 0.224])
    reg_g = ad_cty.groupby("mountain_region", as_index=False)[["baseline_pd_primary", "pd_avoided_5b", "spend_5b_usd"]].sum()
    reg_g = reg_g[(reg_g["spend_5b_usd"] > 0) & (reg_g["mountain_region"] != "Other Regions")].copy()
    reg_g["roi_pd_per_M"] = reg_g["pd_avoided_5b"] / (reg_g["spend_5b_usd"] / 1e6)
    reg_g = reg_g.sort_values("roi_pd_per_M", ascending=False).head(10)

    short_reg = {
        "Himalaya & Tibetan Plateau": "Himalaya / Tibet",
        "Central Asia & Iran-Zagros": "C. Asia / Zagros",
        "Southeast Asia & Maritime": "SE Asia / Maritime",
        "Himalaya & South Asia": "Himalaya / S. Asia",
        "East African Rift & Highlands": "E. African Rift",
        "Andes (Northern & Central)": "Andes (N. / Cent.)",
        "Central America & Caribbean": "C. America / Carib.",
        "East Asia & Pacific Rim": "E. Asia / Pacific",
        "Andes (Southern)": "Andes (Southern)",
        "Mediterranean & Caucasus": "Medit. / Caucasus",
    }
    y = np.arange(len(reg_g))
    rois = reg_g["roi_pd_per_M"].to_numpy()
    cols_d = [st.TEAL if v >= 5000 else (st.BLUE if v >= 1000 else "#9EA8B4") for v in rois]
    ax_d.barh(y, rois, height=0.64, color=cols_d)
    for yi, r in enumerate(reg_g.itertuples(index=False)):
        ax_d.text(r.roi_pd_per_M * 1.15, yi, f"{r.roi_pd_per_M:,.0f}", va="center", ha="left", fontsize=6.8, color=st.INK)
    ax_d.set_xscale("log")
    ax_d.set_xlim(60, 1.3e5)
    ax_d.set_yticks(y)
    ax_d.set_yticklabels([short_reg.get(str(r), str(r).replace(" & ", " / ")) for r in reg_g["mountain_region"]], fontsize=6.8)
    ax_d.invert_yaxis()
    ax_d.set_xlabel("Regional ROI (pd avoided / USD 1M)")
    ax_d.legend(
        handles=[
            Patch(facecolor=st.TEAL, label="High (≥5k)"),
            Patch(facecolor=st.BLUE, label="Moderate (1k–5k)"),
            Patch(facecolor="#9EA8B4", label="Lower (<1k)"),
        ],
        loc="lower right", bbox_to_anchor=(1.01, 0.01), fontsize=6.8, handlelength=0.85,
        labelspacing=0.22, frameon=True, facecolor="white", edgecolor="none", framealpha=0.88,
    )
    st.despine(ax_d)
    st.fig_letter(fig, 0.012, 0.290, "d")

    ax_e = fig.add_axes([0.625, 0.056, 0.350, 0.224])
    igs = ["Low income", "Lower middle income", "Upper middle income", "High income"]
    funded = ad_cty[(ad_cty["spend_5b_usd"] > 0) & (ad_cty["pd_avoided_5b"] > 0)].copy()
    funded["sp_m"] = funded["spend_5b_usd"] / 1e6
    funded["pd_k"] = funded["pd_avoided_5b"] / 1e3

    xx = np.logspace(-0.5, 2.9, 80)
    for k_roi in (10.0, 1.0, 0.1):
        ax_e.plot(xx, xx * k_roi, color="#E2E0DB", lw=0.72, ls="--", zorder=0)

    for g in igs:
        sub = funded[funded["income_group"] == g]
        if len(sub):
            ax_e.scatter(
                sub["sp_m"], sub["pd_k"], s=20, color=st.INCOME_COLOR[g],
                alpha=0.86, edgecolor="white", lw=0.32, label=g.replace(" income", ""), zorder=3,
            )

    ax_e.set_xscale("log")
    ax_e.set_yscale("log")
    ax_e.set_xlim(0.35, 650)
    ax_e.set_ylim(0.025, 9500)

    fr.parallel_line_label(ax_e, 0.5, 5.0, 50.0, 500.0, "10k pd / USD 1M", 4.5, 45.0, offset_pt=2.8, side=1, fontsize=6.6)
    fr.parallel_line_label(ax_e, 1.0, 1.0, 100.0, 100.0, "1k", 7.0, 7.0, offset_pt=2.6, side=-1, fontsize=6.6)
    fr.parallel_line_label(ax_e, 1.0, 0.1, 100.0, 10.0, "100", 260.0, 26.0, offset_pt=2.8, side=-1, fontsize=6.6)

    callout_offs = {
        "PHL": (12, -2), "ETH": (-30, 2), "NPL": (-26, 9),
        "AFG": (-14, 15), "COD": (12, -2), "CHL": (-26, -12), "JPN": (12, -10),
    }
    for iso, offs in callout_offs.items():
        r = funded[funded["iso3"] == iso]
        if len(r):
            rr = r.iloc[0]
            ax_e.annotate(
                iso, xy=(rr["sp_m"], rr["pd_k"]), xytext=offs, textcoords="offset points",
                fontsize=6.7, fontweight="bold", color=st.INK, zorder=6, path_effects=fr.HALO_T,
                arrowprops=dict(arrowstyle="-", color=st.MUTED, lw=0.55, shrinkA=1, shrinkB=2.6),
            )

    ax_e.legend(
        loc="upper left", fontsize=6.7, frameon=True, facecolor="white", edgecolor="none",
        framealpha=0.88, handletextpad=0.25, markerscale=0.9, labelspacing=0.22, borderpad=0.3,
    )
    ax_e.text(
        0.97, 0.04, "Low-income ROI: 14.3× High\n98.5% avoided in LMIC",
        transform=ax_e.transAxes, ha="right", va="bottom", fontsize=6.7, color=st.CRIMSON, fontweight="bold",
        bbox=dict(fc="white", ec="none", alpha=0.86, pad=1.2), zorder=7,
    )
    ax_e.set_xlabel("Optimal spend at USD 5B (USD million)")
    ax_e.set_ylabel("Isolated pd avoided (10$^{3}$ yr$^{-1}$)")
    st.despine(ax_e)
    st.fig_letter(fig, 0.542, 0.290, "e")

    return fig
