"""Landslide isolation concentrates on single-access mountain roads

Author: Rakibul Ahasan
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.patches import Patch, Polygon as MplPolygon

import landslide_style as st
import landslide_robinson as rb
import landslide_frame as fr
from landslide_config import SUPP_TABLES_DIR


def _load(data_root: Path):
    res = json.loads((data_root / "results.json").read_text(encoding="utf-8"))
    fdet_p = data_root / "_validation" / "flood_detour_ref.csv"
    return {
        "res": res,
        "tiles": pd.read_csv(data_root / "_exposure" / "tile_landslide.csv"),
        "ce": pd.read_csv(data_root / "_exposure" / "country_exposure.csv"),
        "cd": pd.read_csv(data_root / "_damage" / "country_damage.csv"),
        "curves": pd.read_csv(data_root / "_damage" / "nirandjan_landslide_curves.csv"),
        "cs": pd.read_csv(data_root / "_damage" / "cost_schedules.csv"),
        "it": pd.read_csv(data_root / "_damage" / "income_tests.csv"),
        "reg": pd.read_csv(data_root / "_damage" / "burden_regression.csv"),
        "lisa": pd.read_csv(data_root / "_damage" / "lisa_countries.csv"),
        "ct": pd.read_csv(data_root / "_topology" / "country_topology_isolation.csv"),
        "bot": pd.read_csv(data_root / "_topology" / "global_bottleneck_links_top250.csv"),
        "casc": pd.read_csv(data_root / "_future" / "cascades_pyro_cryo.csv"),
        "fut_c": pd.read_csv(data_root / "_future" / "future_country_scenarios.csv"),
        "val_x": pd.read_csv(data_root / "_validation" / "model_cross_checks.csv"),
        "cv": pd.read_csv(data_root / "_validation" / "spatial_block_cv.csv"),
        "bench": pd.read_csv(data_root / "_validation" / "literature_benchmarks.csv"),
        "fdet": pd.read_csv(fdet_p) if fdet_p.exists() else None,
    }


def _fmt_minus(s: str) -> str:
    return s.replace("-", "\u2212")


def _raincloud(ax, groups: list[np.ndarray], colors: list[str], labels: list[str],
               log_scale: bool = True, seed: int = 2026):
    rng = np.random.default_rng(seed)
    pos = np.arange(len(groups))
    for i, (arr, col) in enumerate(zip(groups, colors)):
        arr = np.asarray(arr, float)
        arr = arr[np.isfinite(arr) & (arr > 0 if log_scale else True)]
        if len(arr) < 3:
            continue
        vals_v = np.log10(arr) if log_scale else arr
        vp = ax.violinplot([vals_v], positions=[i], widths=0.52, showmeans=False, showmedians=False, showextrema=False)
        for body in vp["bodies"]:
            verts = body.get_paths()[0].vertices
            verts[:, 0] = np.clip(verts[:, 0], i, i + 0.34)
            if log_scale:
                verts[:, 1] = 10.0 ** verts[:, 1]
            body.set_facecolor(col)
            body.set_edgecolor("none")
            body.set_alpha(0.32)
            body.set_zorder(1)

        jit = rng.uniform(-0.24, -0.04, size=len(arr))
        ax.scatter(i + jit, arr, s=8.0, facecolor=col, edgecolor="white", lw=0.22, alpha=0.78, zorder=3)

        q25, q50, q75 = np.percentile(arr, [25, 50, 75])
        ax.plot([i + 0.04, i + 0.04], [q25, q75], color=st.INK, lw=1.45, solid_capstyle="round", zorder=4)
        ax.scatter([i + 0.04], [q50], s=20, facecolor="white", edgecolor=st.INK, lw=0.95, zorder=5)

    if log_scale:
        ax.set_yscale("log")
    ax.set_xticks(pos)
    ax.set_xticklabels(labels, fontsize=7.0)
    ax.set_xlim(-0.5, len(groups) - 0.35)


def build_edfig1(data_root: Path):
    st.apply_rc(min_pt=6.8)
    T = _load(data_root)
    tiles = T["tiles"].copy()

    fig = plt.figure(figsize=(fr.NATURE_FULL_W, 6.75))

    ax_a = fig.add_axes([0.025, 0.480, 0.950, 0.495])
    rb.draw_globe(ax_a, borders=True, graticule=True, zorder=0)

    breaks = [10, 100, 500, 1500, 3000]
    colors = ["#FAF3E6", "#F5D2A8", "#EC9C63", "#D65A38", "#A51C42", "#5A0826"]
    polys, fcols, ecols, lws = [], [], [], []
    for r in tiles.itertuples(index=False):
        if r.combined_val_km <= 0:
            continue
        lo0, lo1 = r.lon - 5.0, r.lon + 5.0
        la0, la1 = max(-58.0, r.lat - 5.0), min(72.0, r.lat + 5.0)
        if lo0 < rb.LON_LO < lo1:
            continue
        xs = np.concatenate([np.linspace(lo0, lo1, 9), np.full(9, lo1), np.linspace(lo1, lo0, 9), np.full(9, lo0)])
        ys = np.concatenate([np.full(9, la0), np.linspace(la0, la1, 9), np.full(9, la1), np.linspace(la1, la0, 9)])
        px, py = rb.project(xs, ys)
        polys.append(MplPolygon(np.column_stack([px, py]), closed=True))
        fcols.append(colors[min(int(np.digitize(r.combined_val_km, breaks, right=True)), len(colors) - 1)])
        is_dual = r.dominant_trigger in ("Dual-trigger", "Earthquake-dominated")
        ecols.append("#1A1A1A" if is_dual else "#FFFFFF")
        lws.append(0.55 if is_dual else 0.25)

    pc = PatchCollection(polys, facecolors=fcols, edgecolors=ecols, linewidths=lws, alpha=0.86, zorder=2.5)
    ax_a.add_collection(pc)
    rb.frame(ax_a)
    fr.discrete_colorbar(
        ax_a, breaks, colors,
        labels=["0", "10", "100", "500", "1.5k", "3k+"],
        title="Tile rate (events km$^{-1}$ yr$^{-1}$)",
        loc=(0.405, 0.145), sw=0.040, sh=0.042, fs=6.9, arrow_end=True,
        title_align="center", bg_box=True,
    )
    ax_a.legend(
        handles=[Patch(facecolor="none", edgecolor="#1A1A1A", lw=0.85, label="Dual-trigger /\nseismic tile (n = 46)")],
        loc="lower left", bbox_to_anchor=(0.092, 0.225), fontsize=6.8, frameon=True,
        facecolor="white", edgecolor="none", framealpha=0.88, borderpad=0.35, handlelength=1.0,
    )
    st.fig_letter(fig, 0.012, 0.960, "a")

    ax_b = fig.add_axes([0.095, 0.085, 0.375, 0.315])
    bins = np.arange(-50, 75, 10)
    tiles["lat_bin"] = pd.cut(tiles["lat"], bins=bins, labels=bins[:-1] + 5)
    g = tiles.groupby("lat_bin", observed=False)[["rf_mean_val_km", "eq_val_km"]].sum()
    lats = g.index.astype(float).to_numpy()
    rf_v = g["rf_mean_val_km"].to_numpy() / 1e3
    eq_v = g["eq_val_km"].to_numpy() / 1e3
    ax_b.axvspan(25, 45, color="#FCEEF2", alpha=0.72, zorder=0)
    ax_b.bar(lats, rf_v, width=8.0, color=st.BLUE, label="Rainfall")
    ax_b.bar(lats, eq_v, bottom=rf_v, width=8.0, color=st.ORANGE, label="Earthquake")
    ax_b.text(35, 18.6, "25°–45°N\n51.6% material", ha="center", va="bottom",
              fontsize=6.9, color=st.CRIMSON, fontweight="bold")
    ax_b.set_xlim(-55, 75)
    ax_b.set_ylim(0, 23.5)
    ax_b.set_xlabel("Latitude (°)")
    ax_b.set_ylabel(r"Integrated rate ($10^3$ events km$^{-1}$ yr$^{-1}$)")
    ax_b.legend(loc="upper left", fontsize=7.1, handlelength=1.0, frameon=False)
    st.despine(ax_b)
    st.fig_letter(fig, 0.012, 0.415, "b")

    ax_c = fig.add_axes([0.595, 0.085, 0.375, 0.315])
    sub = tiles[(tiles["rf_mean_val_km"] > 0.1) & (tiles["eq_val_km"] > 0.1)].copy()
    ax_c.plot([0.1, 8e3], [0.1, 8e3], color="#CFCBC6", lw=0.8, ls="--", zorder=0)
    for reg_name in ["Rainfall-dominated", "Dual-trigger", "Earthquake-dominated"]:
        s = sub[sub["dominant_trigger"] == reg_name]
        if len(s):
            ax_c.scatter(s["rf_mean_val_km"], s["eq_val_km"], s=18,
                         facecolor=st.REGIME_COLOR[reg_name], edgecolor="white", lw=0.3, alpha=0.86, label=reg_name, zorder=3)
    ax_c.set_xscale("log")
    ax_c.set_yscale("log")
    ax_c.set_xlim(0.1, 9e3)
    ax_c.set_ylim(0.1, 5e3)
    ax_c.set_xlabel(r"Tile rainfall rate (events km$^{-1}$ yr$^{-1}$)")
    ax_c.set_ylabel(r"Tile seismic rate (events km$^{-1}$ yr$^{-1}$)")
    ax_c.legend(loc="upper left", fontsize=7.0, frameon=False, markerscale=0.95, handletextpad=0.3)
    st.despine(ax_c)
    st.fig_letter(fig, 0.505, 0.415, "c")

    return fig


def build_edfig2(data_root: Path):
    st.apply_rc(min_pt=6.8)
    T = _load(data_root)
    res = T["res"]["damage"]
    curves = T["curves"].copy()

    fig = plt.figure(figsize=(fr.NATURE_FULL_W, 4.05))

    ax_a = fig.add_axes([0.105, 0.165, 0.220, 0.700])
    cls_order = ["road_motorway", "road_trunk", "road_primary", "road_secondary", "road_tertiary"]
    labs = ["Motorway", "Trunk", "Primary", "Secondary", "Tertiary"]
    dr_ens = res["nirandjan_class_damage_factors"]
    rng = np.random.default_rng(2026)
    df_col = next((c for c in curves.columns if "mean" in c.lower() or "damage" in c.lower() or "factor" in c.lower() or "dr" == c.lower()), None)
    cls_col = next((c for c in curves.columns if "class" in c.lower() or "road" in c.lower() or "overture" in c.lower()), None)

    for i, c in enumerate(cls_order):
        d = dr_ens[c]
        ax_a.plot([d["p05"], d["p95"]], [i, i], color="#A8C7DF", lw=2.5, solid_capstyle="round", zorder=1)
        if df_col is not None and cls_col is not None:
            m_c = curves[curves[cls_col].astype(str).str.contains(c.replace("road_", ""), case=False, na=False)]
            vals_i = pd.to_numeric(m_c[df_col], errors="coerce").dropna().to_numpy()
            if len(vals_i):
                jit = rng.uniform(-0.18, 0.18, size=len(vals_i))
                ax_a.scatter(vals_i, i + jit, s=10, facecolor=st.BLUE, edgecolor="white", lw=0.25, alpha=0.75, zorder=2)
        ax_a.scatter([d["mean"]], [i], color=st.CRIMSON, s=28, zorder=4, label="Mean" if i == 0 else None)
        ax_a.scatter([d["median"]], [i], color="white", edgecolor=st.INK, lw=0.95, s=24, zorder=5, label="Median" if i == 0 else None)
        ax_a.text(1.04, i, f"n={d['n_curves']}", va="center", ha="left", fontsize=6.8, color=st.MUTED)

    ax_a.set_yticks(np.arange(len(cls_order)))
    ax_a.set_yticklabels(labs, fontsize=7.0)
    ax_a.invert_yaxis()
    ax_a.set_xlim(-0.04, 1.32)
    ax_a.set_xlabel("Damage factor (0–1)")
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.45, 1.13), ncol=2, fontsize=7.1, frameon=False)
    st.despine(ax_a)
    st.fig_letter(fig, 0.012, 0.905, "a")

    ax_b = fig.add_axes([0.415, 0.165, 0.215, 0.700])
    ds = res["deterministic_w_eff_sensitivity"]
    ws = ["W_25m", "W_50m", "W_100m"]
    rf_m = [ds[w]["ead_rf_mean_mode_uc_usd"] / 1e9 for w in ws]
    eq_m = [ds[w]["ead_eq_mode_uc_usd"] / 1e9 for w in ws]
    x = np.arange(3)
    ax_b.bar(x, rf_m, width=0.54, color=st.BLUE, label="Rainfall (mean)")
    ax_b.bar(x, eq_m, bottom=rf_m, width=0.54, color=st.ORANGE, label="Earthquake")
    for xi, tot in zip(x, np.array(rf_m) + np.array(eq_m)):
        ax_b.text(xi, tot + 0.11, f"{tot:.2f}B", ha="center", va="bottom", fontsize=6.9)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(["25 m", "50 m\n(base)", "100 m"], fontsize=7.0)
    ax_b.set_ylim(0, 5.2)
    ax_b.set_xlabel("Corridor width")
    ax_b.set_ylabel("Deterministic EAD (USD B)")
    ax_b.legend(loc="upper left", fontsize=7.0, frameon=False, handlelength=1.0)
    st.despine(ax_b)
    st.fig_letter(fig, 0.345, 0.905, "b")

    ax_c = fig.add_axes([0.755, 0.165, 0.225, 0.700])
    sched = res["global_ead_by_cost_schedule"]
    mc_f = res["global_ead_flat_mc"]
    items = [
        ("Flat (base)", sched["flat"]["ead_med_usd"]/1e9, sched["flat"]["ead_p05_shared_usd"]/1e9, sched["flat"]["ead_p95_shared_usd"]/1e9, st.BLUE),
        ("ROCKS", sched["rocks_income_graded"]["ead_med_usd"]/1e9, sched["rocks_income_graded"]["ead_p05_shared_usd"]/1e9, sched["rocks_income_graded"]["ead_p95_shared_usd"]/1e9, st.TEAL),
        ("2× spread", sched["spread_2x"]["ead_med_usd"]/1e9, sched["spread_2x"]["ead_p05_shared_usd"]/1e9, sched["spread_2x"]["ead_p95_shared_usd"]/1e9, st.ORANGE),
        ("RF mean", mc_f["rf_mean_only_med_usd"]/1e9, None, None, st.CRIMSON),
        ("RF median", mc_f["rf_med_only_med_usd"]/1e9, None, None, "#7D5BA6"),
    ]
    for i, (lab, md, lo, hi, col) in enumerate(items):
        if lo is not None:
            ax_c.plot([lo, hi], [i, i], color=col, lw=2.3, solid_capstyle="round")
            ax_c.text(hi + 0.22, i, f"{md:.2f}B", va="center", ha="left", fontsize=6.9, color=st.INK)
        else:
            ax_c.text(md + 0.35, i, f"{md:.2f}B (med.)", va="center", ha="left", fontsize=6.9, color=st.INK)
        ax_c.scatter([md], [i], color=col, edgecolor=st.INK, lw=0.75, s=32, zorder=5)
    ax_c.set_yticks(np.arange(len(items)))
    ax_c.set_yticklabels([x[0] for x in items], fontsize=7.0)
    ax_c.invert_yaxis()
    ax_c.set_xlim(0, 10.6)
    ax_c.set_xlabel("MC EAD (USD B, 5–95%)")
    ax_c.legend(
        handles=[Patch(facecolor=st.BLUE, label="Cost schedule (5–95%)"), Patch(facecolor=st.CRIMSON, label="RF model median")],
        loc="upper center", bbox_to_anchor=(0.42, 1.13), ncol=1, fontsize=6.8, frameon=False, handlelength=0.9, labelspacing=0.15,
    )
    st.despine(ax_c)
    st.fig_letter(fig, 0.655, 0.905, "c")

    return fig


def build_edfig3(data_root: Path):
    st.apply_rc(min_pt=6.8)
    T = _load(data_root)
    cd, reg, it = T["cd"], T["reg"], T["it"]
    igs = ["Low income", "Lower middle income", "Upper middle income", "High income"]
    short = ["Low", "Lower\nmid", "Upper\nmid", "High"]
    cols = [st.INCOME_COLOR[g] for g in igs]

    fig = plt.figure(figsize=(fr.NATURE_FULL_W, 3.85))

    ax_a = fig.add_axes([0.090, 0.175, 0.215, 0.700])
    data_a = [cd.loc[(cd["income_group"] == g) & (cd["eael_per_10000km"] > 0), "eael_per_10000km"].to_numpy() for g in igs]
    _raincloud(ax_a, data_a, cols, short, log_scale=True, seed=2026)
    ax_a.set_ylabel(r"EAEL / 10,000 km (km yr$^{-1}$)")
    r_int = it[it["metric"] == "eael_per_10000km"].iloc[0]
    ax_a.text(0.04, 0.04, f"KW H = {r_int['kw_H']:.2f}\nP = {r_int['kw_p']:.3f} (NS)", transform=ax_a.transAxes, va="bottom", fontsize=6.8)
    st.despine(ax_a)
    st.fig_letter(fig, 0.012, 0.905, "a")

    ax_b = fig.add_axes([0.400, 0.175, 0.215, 0.700])
    data_b = [cd.loc[(cd["income_group"] == g) & (cd["ead_pct_gdp_flat"] > 0), "ead_pct_gdp_flat"].to_numpy() for g in igs]
    _raincloud(ax_b, data_b, cols, short, log_scale=True, seed=2027)
    ax_b.set_ylabel("Direct EAD share of GDP (%)")
    r_b = it[it["metric"] == "ead_pct_gdp_flat"].iloc[0]
    ax_b.text(0.04, 0.04, f"KW H = {r_b['kw_H']:.1f}\nP = {r_b['kw_p']:.1e}\nε² = {r_b['epsilon2']:.2f}", transform=ax_b.transAxes, va="bottom", fontsize=6.8)
    st.despine(ax_b)
    st.fig_letter(fig, 0.320, 0.905, "b")

    x_ab_center = 0.5 * (0.090 + 0.400 + 0.215)
    fig.legend(
        handles=[Patch(facecolor=st.INCOME_COLOR[g], label=g.replace(" income", "")) for g in igs],
        loc="lower center", bbox_to_anchor=(x_ab_center, 0.010), ncol=4,
        fontsize=7.1, frameon=False, handlelength=0.95, columnspacing=1.0,
    )

    ax_c = fig.add_axes([0.750, 0.175, 0.230, 0.700])
    terms = ["log_gdp_pc_ppp", "log_ls_intensity", "log_network_km", "gov_effectiveness", "eq_share_of_rate", "log_grip_ratio"]
    t_labs = ["log GDP/cap", "log LS rate", "log Road km", "Gov. effect.", "Seismic share", "log GRIP4"]
    r_flat = reg[(reg["model"] == "burden_flat_full") & (reg["term"].isin(terms))].set_index("term")
    r_rocks = reg[(reg["model"] == "burden_rocks_full") & (reg["term"].isin(terms))].set_index("term")
    y = np.arange(len(terms))
    ax_c.axvline(0.0, color=st.MUTED, lw=0.8, ls="--")
    for i, t in enumerate(terms):
        rf = r_flat.loc[t]
        rr = r_rocks.loc[t]
        ax_c.plot([rf["ci95_low"], rf["ci95_high"]], [i - 0.14, i - 0.14], color=st.BLUE, lw=1.45)
        ax_c.scatter([rf["coef"]], [i - 0.14], color=st.BLUE, s=24, zorder=4, label="Flat cost" if i == 0 else None)
        ax_c.plot([rr["ci95_low"], rr["ci95_high"]], [i + 0.14, i + 0.14], color=st.ORANGE, lw=1.45)
        ax_c.scatter([rr["coef"]], [i + 0.14], color=st.ORANGE, s=24, zorder=4, label="ROCKS" if i == 0 else None)
    ax_c.set_yticks(y)
    ax_c.set_yticklabels(t_labs, fontsize=7.0)
    ax_c.invert_yaxis()
    ax_c.set_xlabel("HC3 OLS coef. on log(EAD % GDP)")
    ax_c.text(0.03, 0.03, f"n = 167\nR² = {r_flat['r2'].iloc[0]:.2f}", transform=ax_c.transAxes, ha="left", va="bottom", fontsize=6.9, color=st.INK)
    ax_c.legend(loc="upper center", bbox_to_anchor=(0.48, 1.13), ncol=2, fontsize=7.0, frameon=False, handletextpad=0.3)
    st.despine(ax_c)
    st.fig_letter(fig, 0.640, 0.905, "c")

    return fig


def build_edfig4(data_root: Path):
    st.apply_rc(min_pt=6.8)
    T = _load(data_root)
    lisa = T["lisa"]
    sp = T["res"]["damage"]["spatial_clustering_k8_999perm"]
    cl_col = {"HH": "#B0184E", "LL": "#0072B2", "HL": "#E69F00", "LH": "#56B4E9", "NS": "#E3E1DE", "NA": "#F2F1EE"}

    fig = plt.figure(figsize=(fr.NATURE_FULL_W, 6.55))
    ic = sp["intensity_lisa_counts"]
    bc = sp["burden_lisa_counts"]
    rects = [[0.025, 0.542, 0.950, 0.433], [0.025, 0.020, 0.950, 0.433]]
    letter_ys = [0.962, 0.440]

    for idx, (col_name, letter, txt, rect, ly) in enumerate([
        ("lisa_cluster_intensity", "a", f"Landslide intensity · Moran's I = {sp['intensity_log1p_moran_I']:.3f}\nz = {sp['intensity_log1p_z_sim']:.1f}, P = 0.001 · {ic['HH']} HH, {ic['LL']} LL", rects[0], letter_ys[0]),
        ("lisa_cluster_burden", "b", f"Economic burden (% GDP) · Moran's I = {sp['burden_log1p_moran_I']:.3f}\nz = {sp['burden_log1p_z_sim']:.1f}, P = 0.001 · {bc['HH']} HH, {bc['LL']} LL", rects[1], letter_ys[1]),
    ]):
        ax = fig.add_axes(rect)
        rb.draw_globe(ax, borders=False, graticule=True, zorder=0)
        iso_c = {r.iso3: cl_col.get(getattr(r, col_name), "#EAE8E4") for r in lisa.itertuples(index=False)}
        rb.draw_choropleth(ax, iso_c, default_color="#F2F1EE", border_color="#FFFFFF", border_lw=0.20, zorder=1.0)
        rb.frame(ax)
        ax.text(0.525, 0.115, txt, transform=ax.transAxes, ha="center", va="bottom", fontsize=6.8, color=st.INK,
                bbox=dict(fc="white", ec="none", alpha=0.86, pad=1.4), zorder=6)
        st.fig_letter(fig, 0.012, ly, letter)

    handles = [Patch(facecolor=cl_col[k], edgecolor="#FFFFFF", lw=0.4, label=lab)
               for k, lab in [("HH", "High–High"), ("LL", "Low–Low"), ("HL", "High–Low"), ("LH", "Low–High"), ("NS", "Not significant")]]
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(0.50, 0.495), ncol=5, fontsize=7.2, frameon=False, columnspacing=1.2)
    return fig


def build_edfig5(data_root: Path):
    st.apply_rc(min_pt=6.8)
    T = _load(data_root)
    ct = T["ct"].copy()
    fdet = T["fdet"]
    top = T["res"]["topology"]
    igs = ["Low income", "Lower middle income", "Upper middle income", "High income"]

    fig = plt.figure(figsize=(fr.NATURE_FULL_W, 4.05))

    ax_a = fig.add_axes([0.075, 0.165, 0.225, 0.700])
    cols_sc = ["exp_iso_pop_500k_dual", "exp_iso_pop_500k_10yr", "exp_iso_pop_500k_50yr"]
    sc_l = ["Annual\n(base)", "10-yr\ncluster", "50-yr\ncluster"]
    x = np.arange(3)
    bot_y = np.zeros(3)
    for g in igs:
        sub = ct[ct["income_group"] == g]
        vals = np.array([sub[c].sum() / 1e6 for c in cols_sc])
        ax_a.bar(x, vals, bottom=bot_y, width=0.54, color=st.INCOME_COLOR[g], label=g.replace(" income", ""))
        bot_y += vals
    for xi, tot in zip(x, bot_y):
        ax_a.text(xi, tot + 1.1, f"{tot:.1f}M", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=st.INK)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(sc_l, fontsize=7.0)
    ax_a.set_ylim(0, 56)
    ax_a.set_ylabel("Isolated population (millions)")
    ax_a.legend(loc="upper left", fontsize=6.9, frameon=False, handlelength=0.95, labelspacing=0.25)
    st.despine(ax_a)
    st.fig_letter(fig, 0.012, 0.905, "a")

    ax_b = fig.add_axes([0.390, 0.165, 0.235, 0.700])
    hr = ct["bridge_hazard_ratio"].replace([np.inf, -np.inf], np.nan).dropna()
    hr_c = hr.clip(0, 4.2)
    counts_b, _, _ = ax_b.hist(hr_c, bins=24, color=st.TEAL, alpha=0.84, edgecolor="white", lw=0.4)
    ymax_b = max(counts_b) * 1.14
    ax_b.set_ylim(0, ymax_b)
    ax_b.axvline(1.0, color=st.MUTED, lw=0.9, ls="--")
    g_hr = top["global_bridge_hazard_ratio"]
    ax_b.axvline(g_hr, color=st.CRIMSON, lw=1.3)
    ax_b.text(g_hr + 0.08, ymax_b * 0.96, f"Global: {g_hr:.2f}×\n{top['pct_countries_bridge_hazard_gt_1']:.1f}% > 1.0",
              ha="left", va="top", fontsize=7.0, color=st.CRIMSON, fontweight="bold")
    ax_b.annotate("TJK 4.00×", xy=(4.0, 1.3), xytext=(2.75, 12), fontsize=6.9, color=st.INK,
                  arrowprops=dict(arrowstyle="->", color=st.INK, lw=0.55))
    ax_b.annotate("AFG 2.62×", xy=(2.62, 2.2), xytext=(2.15, 21), fontsize=6.9, color=st.INK,
                  arrowprops=dict(arrowstyle="->", color=st.INK, lw=0.55))
    ax_b.set_xlabel("Bridge / meshed rate ratio")
    ax_b.set_ylabel("Number of countries")
    st.despine(ax_b)
    st.fig_letter(fig, 0.320, 0.905, "b")

    ax_c = fig.add_axes([0.720, 0.165, 0.260, 0.700])
    q75_cut = ct["mean_dual_rate"].quantile(0.75) if "mean_dual_rate" in ct.columns else ct["exp_iso_person_days_500k_dual"].quantile(0.75)
    ls_all = ct["median_detour_affected_top10pct"].replace([np.inf, -np.inf], np.nan).dropna()
    ls_all = ls_all[(ls_all >= 1.0) & (ls_all <= 1.35)].to_numpy()
    hi_mask = (ct["mean_dual_rate"] >= q75_cut) if "mean_dual_rate" in ct.columns else (ct["exp_iso_person_days_500k_dual"] >= q75_cut)
    ls_hi_med = ct.loc[hi_mask, "median_detour_affected_top10pct"].dropna()
    ls_hi_med = ls_hi_med[(ls_hi_med >= 1.0) & (ls_hi_med <= 1.35)].to_numpy()
    ls_hi_p90 = ct.loc[hi_mask, "p90_detour_affected_top10pct"].dropna()
    ls_hi_p90 = ls_hi_p90[(ls_hi_p90 >= 1.0) & (ls_hi_p90 <= 1.50)].to_numpy()
    if fdet is not None:
        fl_arr = fdet["median_detour_ratio"].dropna()
        fl_arr = fl_arr[(fl_arr >= 1.0) & (fl_arr <= 1.35)].to_numpy()
    else:
        fl_arr = np.array([top["flood_vs_landslide_contrast"]["flood_rp100_median_detour_ratio"]] * 10)

    _raincloud(
        ax_c,
        [fl_arr, ls_all, ls_hi_med, ls_hi_p90],
        [st.BLUE, st.TEAL, st.ORANGE, st.CRIMSON],
        ["Flood\nRP100", "LS all\n(med.)", "Hi-LS\n(med.)", "Hi-LS\n(90th)"],
        log_scale=False, seed=2028,
    )
    ax_c.set_ylim(0.99, 1.38)
    ax_c.set_ylabel("Surviving detour ratio")
    ax_c.legend(
        handles=[Patch(facecolor=st.BLUE, label="River flood"), Patch(facecolor=st.CRIMSON, label="Landslide (Q75 90th)")],
        loc="upper center", bbox_to_anchor=(0.48, 1.13), ncol=2, fontsize=6.8, frameon=False, handlelength=0.9, columnspacing=0.6,
    )
    st.despine(ax_c)
    st.fig_letter(fig, 0.648, 0.905, "c")

    return fig


def build_edfig6(data_root: Path):
    st.apply_rc(min_pt=6.8)
    T = _load(data_root)
    casc, fut_c, ce = T["casc"], T["fut_c"], T["ce"]
    mat = casc[casc["level"] == "material"].copy()

    fig = plt.figure(figsize=(fr.NATURE_FULL_W, 6.15))

    ax_a = fig.add_axes([0.025, 0.460, 0.950, 0.515])
    rb.draw_globe(ax_a, borders=False, graticule=True, zorder=0)
    breaks = [1e3, 1e4, 5e4, 1e5, 2e5]
    colors = ["#FCF0E6", "#F4C6D5", "#E48AA7", "#CC4A74", "#B0184E", "#6E0B2E"]
    iso_c = {
        r.iso3: ("#EAE8E4" if r.km_ls_wf <= 0 else colors[min(int(np.digitize(r.km_ls_wf, breaks, right=True)), len(colors) - 1)])
        for r in mat.itertuples(index=False)
    }
    rb.draw_choropleth(ax_a, iso_c, default_color="#EAE8E4", border_color="#FFFFFF", border_lw=0.20, zorder=1.0)
    rb.frame(ax_a)
    fr.discrete_colorbar(
        ax_a, breaks, colors,
        labels=["0", "1k", "10k", "50k", "100k", "200k+"],
        title="Landslide × Wildfire material overlap (km)",
        loc=(0.405, 0.145), sw=0.042, sh=0.042, fs=6.9, arrow_end=True,
        title_align="center", bg_box=True,
    )
    ax_a.text(0.092, 0.22, "500 m overlap: 2.27M km (90%)\nTriple + drought: 1.86M km",
              transform=ax_a.transAxes, ha="left", va="bottom", fontsize=6.8, color=st.MUTED,
              bbox=dict(fc="white", ec="none", alpha=0.86, pad=1.3), zorder=6)
    st.fig_letter(fig, 0.012, 0.960, "a")

    ax_b = fig.add_axes([0.085, 0.075, 0.385, 0.335])
    top12 = mat.nlargest(12, "km_ls_wf")
    y = np.arange(len(top12))
    ax_b.barh(y, top12["km_ls_wf"] / 1e3, height=0.66, color=st.CRIMSON, label="LS × Wildfire")
    ax_b.barh(y, top12["km_ls_wf_dr"] / 1e3, height=0.34, color=st.TEAL, edgecolor="white", lw=0.35, label="LS × WF × Drought")
    ax_b.set_yticks(y)
    ax_b.set_yticklabels(top12["iso3"].tolist(), fontsize=7.0)
    ax_b.invert_yaxis()
    ax_b.set_xlabel(r"Co-exposed road length ($10^3$ km)")
    ax_b.legend(loc="lower right", fontsize=7.1, frameon=False)
    st.despine(ax_b)
    st.fig_letter(fig, 0.012, 0.422, "b")

    ax_c = fig.add_axes([0.585, 0.075, 0.385, 0.335])
    f80 = fut_c[fut_c["scenario"] == "ssp585_2080"][["iso3", "dual_escalation_pct_med"]]
    m = mat.merge(f80, on="iso3", how="inner")
    if "income_group" not in m.columns:
        m = m.merge(ce[["iso3", "income_group"]], on="iso3", how="left")
    m = m[(m["km_ls_wf"] >= 1000) & (m["dual_escalation_pct_med"] > 0)].copy()
    for g in ["Low income", "Lower middle income", "Upper middle income", "High income"]:
        s = m[m["income_group"] == g]
        if len(s):
            ax_c.scatter(s["km_ls_wf"] / 1e3, s["dual_escalation_pct_med"], s=20,
                         facecolor=st.INCOME_COLOR[g], edgecolor="white", lw=0.3, alpha=0.86, label=g.replace(" income", ""))
    for iso, offs in [("CHN", (-16, -15)), ("IND", (10, 2)), ("TUR", (10, -4)), ("USA", (11, -11)), ("JPN", (11, 5)), ("PER", (11, 5)), ("NPL", (-25, -8))]:
        r = m[m["iso3"] == iso]
        if len(r):
            rr = r.iloc[0]
            ax_c.annotate(
                iso, xy=(rr["km_ls_wf"] / 1e3, rr["dual_escalation_pct_med"]),
                xytext=offs, textcoords="offset points", fontsize=6.9, fontweight="bold", color=st.INK,
                path_effects=fr.HALO_T,
                arrowprops=dict(arrowstyle="-", color=st.MUTED, lw=0.55, shrinkA=1, shrinkB=2.6),
            )
    ax_c.set_xscale("log")
    ax_c.set_xlabel(r"Material LS × Wildfire overlap ($10^3$ km)")
    ax_c.set_ylabel("2080 SSP5-8.5 escalation (%)")
    ax_c.legend(loc="lower left", fontsize=6.9, frameon=True, facecolor="white", edgecolor="none", framealpha=0.85, handletextpad=0.25, markerscale=0.9)
    st.despine(ax_c)
    st.fig_letter(fig, 0.505, 0.422, "c")

    return fig


def build_edfig7(data_root: Path):
    st.apply_rc(min_pt=6.8)
    T = _load(data_root)
    val = T["res"]["validation"]
    cv = T["cv"]

    fig = plt.figure(figsize=(fr.NATURE_FULL_W, 4.10))

    ax_a = fig.add_axes([0.155, 0.165, 0.185, 0.675])
    pairs = [
        ("RF mean vs. med.", "rf_mean_vs_rf_median"),
        ("RF mean vs. TH", "rf_mean_vs_th_material_share"),
        ("Dual vs. TH", "dual_rf_eq_vs_th_material_share"),
        ("RF mean vs. EQ", "rf_mean_vs_eq"),
    ]
    c_v = [val["cross_layer_country_214"][k]["spearman_rho"] for _, k in pairs]
    t_v = [val["cross_layer_tile_246"][k]["spearman_rho"] for _, k in pairs]
    y = np.arange(len(pairs))
    ax_a.barh(y - 0.18, c_v, height=0.32, color=st.BLUE, label="Countries (214)")
    ax_a.barh(y + 0.18, t_v, height=0.32, color=st.TEAL, label="Tiles (246)")
    for yi, cv_i, tv_i in zip(y, c_v, t_v):
        ax_a.text(cv_i + 0.02, yi - 0.18, f"{cv_i:.2f}", va="center", ha="left", fontsize=6.8, color=st.INK)
        ax_a.text(tv_i + 0.02, yi + 0.18, f"{tv_i:.2f}", va="center", ha="left", fontsize=6.8, color=st.INK)
    ax_a.set_yticks(y)
    ax_a.set_yticklabels([p[0] for p in pairs], fontsize=6.9)
    ax_a.invert_yaxis()
    ax_a.set_xlim(0, 1.24)
    ax_a.set_xticks([0.0, 0.5, 1.0])
    ax_a.set_xlabel("Spearman ρ")
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.40, 1.18), ncol=1, fontsize=6.9, frameon=False, handlelength=0.9, labelspacing=0.15)
    st.despine(ax_a)
    st.fig_letter(fig, 0.012, 0.905, "a")

    ax_b = fig.add_axes([0.435, 0.165, 0.195, 0.675])
    comp_ig = val["completeness_audit_188_countries"]["by_income_group"]
    igs = ["Low income", "Lower middle income", "Upper middle income", "High income"]
    meds = [comp_ig[g]["median_overture_to_grip14_ratio"] for g in igs]
    hi_m = [comp_ig[g]["high_landslide_median_ratio"] for g in igs]
    x = np.arange(4)
    ax_b.axhline(1.0, color=st.MUTED, lw=0.8, ls="--")
    ax_b.bar(x - 0.18, meds, width=0.34, color=st.BLUE, label="All countries")
    ax_b.bar(x + 0.18, hi_m, width=0.34, color=st.CRIMSON, label="High-LS Q75")
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(["Low", "LMI", "UMI", "High"], fontsize=7.0)
    ax_b.set_ylim(0, 1.32)
    ax_b.set_ylabel("Overture / GRIP4 ratio")
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.50, 1.18), ncol=1, fontsize=6.9, frameon=False, handlelength=0.9, labelspacing=0.15)
    st.despine(ax_b)
    st.fig_letter(fig, 0.360, 0.905, "b")

    ax_c = fig.add_axes([0.755, 0.165, 0.220, 0.675])
    sub_b = cv[(cv["model"] == "landslide_gdp_burden") & (~cv["spatial_block"].str.startswith("ALL_"))]
    sub_i = cv[(cv["model"] == "topological_isolation_person_days") & (~cv["spatial_block"].str.startswith("ALL_"))]
    blks = sorted(set(sub_b["spatial_block"]).intersection(set(sub_i["spatial_block"])))
    sb = sub_b.set_index("spatial_block").loc[blks, "spearman_rho"].to_numpy()
    si = sub_i.set_index("spatial_block").loc[blks, "spearman_rho"].to_numpy()
    yb = np.arange(len(blks))
    ax_c.barh(yb - 0.18, sb, height=0.32, color=st.BLUE, label="GDP burden")
    ax_c.barh(yb + 0.18, np.nan_to_num(si, nan=0.0), height=0.32, color=st.ORANGE, label="Isolation pd")
    for yi, b_v, i_v in zip(yb, sb, si):
        ax_c.text(b_v + 0.02, yi - 0.18, f"{b_v:.2f}", va="center", ha="left", fontsize=6.8, color=st.INK)
        if np.isfinite(i_v) and i_v > 0:
            ax_c.text(i_v + 0.02, yi + 0.18, f"{i_v:.2f}", va="center", ha="left", fontsize=6.8, color=st.INK)
        else:
            ax_c.text(0.03, yi + 0.18, "n/a", va="center", ha="left", fontsize=6.8, color=st.MUTED, style="italic")
    lbl_map = {
        "AFRICA": "Africa", "ASIA": "Asia", "CENTRAL-AMERICA": "C. America",
        "EUROPE": "Europe", "EUROPE-AFRICA": "Eur./Africa", "OTHER_SMALL": "Other",
        "SOUTH-AMERICA": "S. America", "NORTH-AMERICA": "N. America", "OCEANIA": "Oceania",
    }
    ax_c.set_yticks(yb)
    ax_c.set_yticklabels([lbl_map.get(b, b.title()) for b in blks], fontsize=6.9)
    ax_c.invert_yaxis()
    ax_c.set_xlim(0, 1.24)
    ax_c.set_xticks([0.0, 0.5, 1.0])
    ax_c.set_xlabel("Held-out Spearman ρ")
    ax_c.legend(loc="upper center", bbox_to_anchor=(0.45, 1.18), ncol=1, fontsize=6.9, frameon=False, handlelength=0.9, labelspacing=0.15)
    st.despine(ax_c)
    st.fig_letter(fig, 0.655, 0.905, "c")

    return fig


def build_edfig8(data_root: Path):
    st.apply_rc(min_pt=6.8)
    T = _load(data_root)
    top20 = T["bot"].head(20).copy()
    igs = ["Low income", "Lower middle income", "Upper middle income", "High income"]

    fig = plt.figure(figsize=(fr.NATURE_FULL_W, 4.95))
    handles = [Patch(facecolor=st.INCOME_COLOR[g], edgecolor="none", label=g) for g in igs]

    ax_a = fig.add_axes([0.195, 0.110, 0.375, 0.805])
    y = np.arange(len(top20))
    labels = [f"#{int(r.global_rank)} {r.iso3} ({r.cls})" for r in top20.itertuples(index=False)]
    cols = [st.INCOME_COLOR.get(r.income_group, st.SLATE) for r in top20.itertuples(index=False)]
    ax_a.barh(y, top20["expected_annual_isolated_person_days"] / 1e3, height=0.66, color=cols)
    ax_a.set_yticks(y)
    ax_a.set_yticklabels(labels, fontsize=6.9)
    ax_a.invert_yaxis()
    ax_a.set_xlabel(r"Expected annual isolated pd ($10^3$ yr$^{-1}$)")
    ax_a.legend(
        handles=handles, loc="lower right", ncol=1, fontsize=7.0,
        frameon=True, facecolor="white", edgecolor="none", framealpha=0.90,
        handlelength=1.05, labelspacing=0.35, borderpad=0.4,
    )
    st.despine(ax_a)
    st.fig_letter(fig, 0.068, 0.942, "a")

    ax_b = fig.add_axes([0.680, 0.110, 0.295, 0.805])
    px = np.logspace(-1.9, 1.4, 80)
    for iso_pd in [5e4, 2e5, 5e5]:
        pop_m = iso_pd / ((px / 100.0) * 12.0) / 1e6
        ax_b.plot(px, pop_m, color="#E2E0DB", lw=0.75, ls="--", zorder=0)

    for g in igs:
        sub = T["bot"][T["bot"]["income_group"] == g]
        if len(sub):
            ax_b.scatter(sub["p_cut_dual"] * 100.0, sub["isolated_pop_if_cut"] / 1e6,
                         s=19, color=st.INCOME_COLOR[g], alpha=0.84, edgecolor="white", lw=0.3, zorder=3)
    ax_b.set_xscale("log")
    ax_b.set_yscale("log")
    ax_b.set_xlim(1.2e-2, 2.5e1)
    ax_b.set_ylim(4.5e-2, 7.0)
    ax_b.set_xlabel("Annual landslide cut probability (%)")
    ax_b.set_ylabel("Urban pop isolated if cut (millions)")
    st.despine(ax_b)

    for iso_pd, lab, tx in [(5e4, "50k pd", 0.0992), (2e5, "200k pd", 0.397), (5e5, "500k pd", 0.992)]:
        p1, p2 = tx * 0.5, tx * 2.0
        y1 = iso_pd / ((p1 / 100.0) * 12.0) / 1e6
        y2 = iso_pd / ((p2 / 100.0) * 12.0) / 1e6
        ty = iso_pd / ((tx / 100.0) * 12.0) / 1e6
        fr.parallel_line_label(ax_b, p1, y1, p2, y2, lab, tx, ty, offset_pt=3.2, side=1, fontsize=6.8, color="#7A7770")

    st.fig_letter(fig, 0.605, 0.942, "b")

    return fig


def _render_booktabs_table(
    headers: list[str],
    rows: list[tuple],
    col_x: list[float],
    aligns: list[str],
    fig_w: float = 7.205,
    row_h: float = 0.215,
    fs: float = 6.3,
):
    st.apply_rc(min_pt=6.0)
    n_rows = len(rows)
    top_pad, hdr_h, bot_pad = 0.14, 0.28, 0.14
    fig_h = top_pad + hdr_h + n_rows * row_h + bot_pad
    fig = plt.figure(figsize=(fig_w, fig_h))
    ax = fig.add_axes([0.01, 0.01, 0.98, 0.98])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, fig_h)
    ax.axis("off")

    y_top = fig_h - top_pad
    y_hdr_mid = y_top - hdr_h
    y_bot = bot_pad

    ax.plot([0.0, 1.0], [y_top, y_top], color=st.INK, lw=1.05, solid_capstyle="butt")
    ax.plot([0.0, 1.0], [y_hdr_mid, y_hdr_mid], color=st.INK, lw=0.55, solid_capstyle="butt")

    for h, cx, al in zip(headers, col_x, aligns):
        ax.text(cx, y_top - hdr_h * 0.52, h, fontsize=fs + 0.3, fontweight="bold", ha=al, va="center", color=st.INK)

    y_cur = y_hdr_mid - row_h * 0.55
    for row in rows:
        if len(row) == 1:
            if y_cur < y_hdr_mid - row_h:
                ax.plot([0.0, 1.0], [y_cur + row_h * 0.50, y_cur + row_h * 0.50], color="#DCDAD5", lw=0.45)
            ax.text(col_x[0], y_cur - 0.01, row[0], fontsize=fs + 0.1, fontweight="bold", style="italic", ha="left", va="center", color=st.INK)
        else:
            for val, cx, al in zip(row, col_x, aligns):
                s = str(val)
                s = s.replace("km⁻¹", r"km$^{-1}$").replace("yr⁻¹", r"yr$^{-1}$").replace("10⁻³", r"$10^{-3}$")
                ax.text(cx, y_cur, s, fontsize=fs, ha=al, va="center", color=st.INK)
        y_cur -= row_h

    ax.plot([0.0, 1.0], [y_bot, y_bot], color=st.INK, lw=1.05, solid_capstyle="butt")
    return fig


def build_edtable1(data_root: Path):
    s1 = pd.read_csv(SUPP_TABLES_DIR / "Table_S1_global_summary.csv").copy()
    s1["Quantity"] = s1["Quantity"].str.replace("modelled", "modeled", regex=False)

    rows = [
        ("Exposure and dual-trigger rates",),
        ("Global modeled road network (5 classes, 214 countries)", "17,530,855", "km", "Overture 2026-08-19.0 / mh7"),
        ("Rainfall-triggered exposed road length (RF mean)", "2,576,783", "km", "14.7% of network (Arup mean)"),
        ("Earthquake-triggered material road length (≥ 10⁻³)", "1,195,683", "km", "6.8% global, 21.4% seismic"),
        ("ThinkHazard medium or high landslide road length", "2,523,417", "km", "14.4% material, 7.1% high"),
        ("Combined integrated annual landslide rate (RF + EQ)", "70,747.6", "events km⁻¹ yr⁻¹", "79.0% rainfall, 21.0% seismic"),
        ("Direct physical damage and uncertainty",),
        ("Expected annual disrupted length (EAEL, MC median)", "3,563.6", "km yr⁻¹", "90% CI: 1,832–6,032"),
        ("Expected annual direct damage (EAD, flat, MC median)", "2.165", "USD billion yr⁻¹", "Shared 90% CI: 0.357–7.472"),
        ("Direct EAD 90% interval (independent country draws)", "1.794–4.251", "USD billion yr⁻¹", "Shared / indep. width: 2.90×"),
        ("Topological fragility and urban isolation",),
        ("Routed strategic road network (156 countries)", "5,805,540", "km", "12.71M deduplicated segments"),
        ("Zero-redundancy articulation bridges", "730,200", "km", "12.6% global, 46.3% low income"),
        ("Bridge-to-meshed landslide hazard amplification", "1.325", "ratio", "64.4% of routed countries > 1.0"),
        ("Expected annual isolated urban population (≥ 500k hub)", "2.50", "million people yr⁻¹", "RF 2.05M, EQ 0.37M"),
        ("Expected annual isolated person-days (≥ 500k hub)", "23.60", "million pd yr⁻¹", "98.0% low- and middle-income"),
        ("Expected annual primary-hub isolation (≥ 50k centers)", "5.07", "million people yr⁻¹", "61.08M person-days yr⁻¹"),
        ("50-year regional synoptic/seismic cluster isolation", "44.81", "million people", "490.0M person-days"),
        ("Adaptation frontier, cascades, and climate change",),
        ("Isolation avoided at USD 1.0B (Mixed optimal)", "80.3", "%", "251 links (77.7% bypass) vs 45.9% stab."),
        ("Isolation avoided at USD 10.0B (Direct EAD-only)", "0.18", "%", "400-fold misallocation vs topological"),
        ("Pyro-geomorphic overlap (Landslide × Wildfire, 500 m)", "2,269,896", "km", "90.0% of material landslide roads"),
        ("Terrain segregation (Landslide × Coastal / River)", "0.119 / 0.310", "enrichment ratio", "98.7% / 86.1% of countries < 1.0"),
        ("Future dual escalation (SSP2-4.5 / SSP5-8.5, 2080)", "+17.8 / +37.3", "%", "+4.32M / +8.98M person-days yr⁻¹"),
    ]
    fig = _render_booktabs_table(
        headers=["Quantity", "Value", "Units", "Notes"],
        rows=rows,
        col_x=[0.00, 0.56, 0.59, 0.76],
        aligns=["left", "right", "left", "left"],
        fig_w=fr.NATURE_FULL_W,
        row_h=0.210,
        fs=6.1,
    )
    return fig, s1


def build_edtable2(data_root: Path):
    T = _load(data_root)
    res = T["res"]
    rows = [
        ("Cost schedules and physical parameterization",),
        ("Flat global unit cost (baseline)", f"USD {res['damage']['global_ead_by_cost_schedule']['flat']['ead_med_usd']/1e9:.3f}B", "Shared 90% CI: USD 0.36–7.47B", "Baseline uniform cost"),
        ("ROCKS income-graded unit cost", f"USD {res['damage']['global_ead_by_cost_schedule']['rocks_income_graded']['ead_med_usd']/1e9:.3f}B", "KW burden H = 15.99, P = 0.0011", "Income-varying costs"),
        ("Doubled income cost spread (2×)", f"USD {res['damage']['global_ead_by_cost_schedule']['spread_2x']['ead_med_usd']/1e9:.3f}B", "KW burden H = 12.52, P = 0.0058", "Pro-poor gradient persists"),
        ("Impact width W_eff (25 / 50 / 100 m)", "1,769 / 3,537 / 7,075 km yr⁻¹", "EAD USD 1.05 / 2.10 / 4.19B (det.)", "Linear scaling in W_eff"),
        ("Isolation W_eff (25 / 50 / 100 m)", "0.95 / 2.50 / 5.35M pop yr⁻¹", "Clearance bounds: 11.8–41.3M pd yr⁻¹", "Stochastic MC (156 nations)"),
        ("Frequency model (RF mean vs. med.)", "2.58M vs. 2.14M km exposed", "EAD USD 2.62 vs. 1.76B (1.77× rate)", "1.5% of log-EAD variance"),
        ("Completeness, cross-validation, and cascades",),
        ("GRIP4 completeness audit (n = 184)", "+24.4% exp. / +71.1% isol.", "Burden elasticity −0.689 to −0.791", "Low-income risk is lower bound"),
        ("Spatial block CV (AR6 continents)", "Burden OOF ρ = 0.831 (R² = 0.45)", "Isolation OOF ρ = 0.516 (Asia 0.73)", "Strong cross-continent transfer"),
        ("Terrain segregation vs. floods (500 m)", "Coastal 0.119× / River 0.310×", "98.7% / 86.1% of countries < 1.0×", "Disjoint steep vs. lowland terrain"),
        ("Adaptation MC (200 draws, USD 1B/5B)", "80.3% / 94.9% pd avoided", "90% CI: 74.9–84.2% / 91.7–96.6%", "77.7% bypass share at USD 1B"),
        ("Climate scaling (SSP5-8.5, 2080)", "+37.3% dual (+8.98M pd yr⁻¹)", "GCM IQR +23–55%, β(1.0–2.2) +23–61%", "Stationary seismic trigger"),
        ("Reconciliation with prior global studies",),
        ("Koks et al. (2019, Nat. Commun.)", "USD 3.1–22.0B transport EAD", "Excluded landslides and topology", "Fills unmodeled hazard gap"),
        ("Duan et al. (2025/26, CEE)", "RF-only susceptibility index", "No seismic trigger, bridges, or isolation", "Extends to dual-trigger & topology"),
    ]
    fig = _render_booktabs_table(
        headers=["Dimension / benchmark", "Primary estimate", "Interval or test statistic", "Interpretation"],
        rows=rows,
        col_x=[0.00, 0.29, 0.52, 0.78],
        aligns=["left", "left", "left", "left"],
        fig_w=fr.NATURE_FULL_W,
        row_h=0.210,
        fs=6.0,
    )
    df = pd.DataFrame([r for r in rows if len(r) == 4], columns=["Dimension / benchmark", "Primary estimate", "Interval or test statistic", "Interpretation"])
    return fig, df
