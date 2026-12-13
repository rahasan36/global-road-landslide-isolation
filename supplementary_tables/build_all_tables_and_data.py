"""Landslide isolation concentrates on single-access mountain roads

Author: Rakibul Ahasan
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill
import pandas as pd
import yaml
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
PROC = REPO / "data" / "processed"
ANC = REPO / "data" / "ancillary"
MH7 = REPO / "data" / "interim" / "mh7"
FIG_TABLES = REPO / "data" / "figures" / "tables"
SUPP_T = REPO / "data" / "supplementary_tables"
SUPP_D = REPO / "data" / "supplementary_data"

ROAD_CLASSES = [
    "road_motorway", "road_trunk", "road_primary", "road_secondary", "road_tertiary"
]
COST_SCHEDULES = {
    "flat": {"Low income": 1.00, "Lower middle income": 1.00, "Upper middle income": 1.00, "High income": 1.00, "Unclassified": 1.00},
    "rocks_income_graded": {"Low income": 0.45, "Lower middle income": 0.65, "Upper middle income": 0.90, "High income": 1.40, "Unclassified": 0.65},
    "spread_2x": {"Low income": 0.30, "Lower middle income": 0.55, "Upper middle income": 0.90, "High income": 1.80, "Unclassified": 0.55},
}
N_MC = 3000
SEED = 20261201
W_LOW, W_MODE, W_HIGH = 0.020, 0.050, 0.120

AR6_RX1DAY_SCALING = {
    "GIC": (0.070, 0.095, 0.125), "NWN": (0.060, 0.085, 0.110), "NEN": (0.060, 0.085, 0.110),
    "WNA": (0.045, 0.065, 0.090), "CNA": (0.040, 0.065, 0.090), "ENA": (0.045, 0.070, 0.095),
    "NCA": (0.020, 0.050, 0.080), "SCA": (0.025, 0.055, 0.085), "CAR": (0.025, 0.055, 0.085),
    "NWS": (0.050, 0.075, 0.105), "NSA": (0.045, 0.075, 0.105), "NES": (0.020, 0.050, 0.085),
    "SAM": (0.040, 0.065, 0.095), "SWS": (0.015, 0.040, 0.065), "SES": (0.045, 0.070, 0.095),
    "SSA": (0.025, 0.050, 0.075), "NEU": (0.050, 0.070, 0.095), "WCE": (0.045, 0.065, 0.085),
    "EEU": (0.045, 0.070, 0.095), "MED": (0.020, 0.045, 0.070), "SAH": (0.020, 0.065, 0.110),
    "WAF": (0.040, 0.070, 0.105), "CAF": (0.050, 0.075, 0.105), "NEAF": (0.055, 0.085, 0.120),
    "SEAF": (0.045, 0.070, 0.100), "WSAF": (0.015, 0.040, 0.070), "ESAF": (0.025, 0.055, 0.085),
    "MDG": (0.030, 0.060, 0.090), "RAR": (0.065, 0.090, 0.120), "WSB": (0.055, 0.080, 0.105),
    "ESB": (0.060, 0.085, 0.110), "RFE": (0.060, 0.085, 0.110), "WCA": (0.045, 0.070, 0.095),
    "ECA": (0.050, 0.075, 0.100), "TIB": (0.065, 0.090, 0.120), "EAS": (0.055, 0.080, 0.105),
    "ARP": (0.040, 0.080, 0.120), "SAS": (0.060, 0.085, 0.115), "SEA": (0.050, 0.075, 0.105),
    "NAU": (0.035, 0.065, 0.095), "CAU": (0.025, 0.055, 0.085), "EAU": (0.035, 0.060, 0.090),
    "SAU": (0.015, 0.045, 0.075), "NZ": (0.045, 0.070, 0.095), "EAN": (0.055, 0.080, 0.105),
    "WAN": (0.055, 0.080, 0.105),
}
SCENARIOS = {
    "ssp245_2050": {"ssp": "SSP2-4.5", "year": 2050, "gwl_c": 2.0, "dt_c": 1.2},
    "ssp245_2080": {"ssp": "SSP2-4.5", "year": 2080, "gwl_c": 2.7, "dt_c": 1.9},
    "ssp585_2050": {"ssp": "SSP5-8.5", "year": 2050, "gwl_c": 2.4, "dt_c": 1.6},
    "ssp585_2080": {"ssp": "SSP5-8.5", "year": 2080, "gwl_c": 4.4, "dt_c": 3.6},
}


def rebuild_full_country_damage_and_mc() -> None:
    ce = pd.read_csv(PROC / "_exposure" / "country_exposure.csv")
    cov = pd.read_csv(ANC / "country_covariates.csv")
    comp = pd.read_csv(ANC / "completeness_by_country.csv")
    curves_df = pd.read_csv(PROC / "_damage" / "nirandjan_landslide_curves.csv")
    params = yaml.safe_load((ANC / "params.yaml").read_text(encoding="utf-8"))
    uc_params = {c: (float(params["unit_costs"][c]["low"]), float(params["unit_costs"][c]["mode"]), float(params["unit_costs"][c]["high"])) for c in ROAD_CLASSES}

    tot_parts = [pd.read_parquet(p) for p in sorted(MH7.glob("tot_*.parquet"))]
    tot_df = pd.concat(tot_parts, ignore_index=True)
    tot_df = tot_df[tot_df["cls"].isin(ROAD_CLASSES)]
    cc_net = tot_df.groupby(["iso3", "cls"], as_index=False)["km"].sum().rename(columns={"km": "network_km"})

    b7_parts = []
    for p in sorted(MH7.glob("b7_*.parquet")):
        df = pd.read_parquet(p)
        df = df[(df["hazard"] == "landslide") & (df["cls"].isin(ROAD_CLASSES)) & (df["band"] >= 2)]
        if len(df):
            b7_parts.append(df[["iso3", "cls", "layer", "val_km"]])
    b7_ls = pd.concat(b7_parts, ignore_index=True)
    piv = b7_ls.pivot_table(index=["iso3", "cls"], columns="layer", values="val_km", aggfunc="sum", fill_value=0.0).reset_index()
    cc = cc_net.merge(piv, on=["iso3", "cls"], how="left").fillna(0.0)
    cc = cc.rename(columns={"rf_mean": "rf_mean_val_km", "rf_median": "rf_med_val_km", "eq": "eq_val_km"})
    cc.to_csv(PROC / "_exposure" / "country_class_exposure.csv", index=False)

    class_cdfs = {}
    for cls in ROAD_CLASSES:
        sub = curves_df[curves_df["assigned_classes"].str.contains(cls, na=False)]
        all_v, all_w = [], []
        k_c = len(sub)
        for s_vals in sub["damage_factors"]:
            vals = [float(x.strip()) for x in str(s_vals).split("|")]
            w_each = 1.0 / (k_c * len(vals))
            for v in vals:
                all_v.append(v)
                all_w.append(w_each)
        ord_i = np.argsort(all_v)
        sv = np.array(all_v)[ord_i]
        cdf = np.cumsum(np.array(all_w)[ord_i])
        cdf[-1] = 1.0
        class_cdfs[cls] = (sv, cdf)

    def sample_cdf(u, sv, cdf):
        return sv[np.clip(np.searchsorted(cdf, u, side="left"), 0, len(sv) - 1)]

    def tri_ppf(u, lo, mo, hi):
        return stats.triang.ppf(u, c=(mo - lo) / (hi - lo), loc=lo, scale=hi - lo)

    isos = ce["iso3"].tolist()
    n_c, n_k = len(isos), len(ROAD_CLASSES)
    i_map = {iso: i for i, iso in enumerate(isos)}
    k_map = {c: j for j, c in enumerate(ROAD_CLASSES)}
    rf_mean_mat = np.zeros((n_c, n_k))
    rf_med_mat = np.zeros((n_c, n_k))
    eq_mat = np.zeros((n_c, n_k))
    for r in cc.itertuples(index=False):
        if r.iso3 in i_map:
            i, j = i_map[r.iso3], k_map[r.cls]
            rf_mean_mat[i, j] = float(getattr(r, "rf_mean_val_km", 0.0))
            rf_med_mat[i, j] = float(getattr(r, "rf_med_val_km", 0.0))
            eq_mat[i, j] = float(getattr(r, "eq_val_km", 0.0))

    rng = np.random.default_rng(SEED)
    u_uc_s = rng.uniform(0.0, 1.0, size=N_MC)
    u_dr_s = rng.uniform(0.0, 1.0, size=N_MC)
    u_w_s = rng.uniform(0.0, 1.0, size=N_MC)
    u_rf_s = rng.uniform(0.0, 1.0, size=N_MC)

    w_eff_s = tri_ppf(u_w_s, W_LOW, W_MODE, W_HIGH)
    uc_s = np.column_stack([tri_ppf(u_uc_s, *uc_params[c]) for c in ROAD_CLASSES])
    dr_s = np.column_stack([sample_cdf(u_dr_s, *class_cdfs[c]) for c in ROAD_CLASSES])
    ul_s = uc_s * dr_s * w_eff_s[:, None]

    ead_rf_s = (1.0 - u_rf_s[None, :]) * (rf_med_mat @ ul_s.T) + u_rf_s[None, :] * (rf_mean_mat @ ul_s.T)
    ead_eq_s = eq_mat @ ul_s.T
    ead_tot_s_flat = ead_rf_s + ead_eq_s
    global_mc_shared = ead_tot_s_flat.sum(axis=0)
    np.save(PROC / "_damage" / "global_mc_shared.npy", global_mc_shared)

    u_uc_i = rng.uniform(0.0, 1.0, size=(n_c, N_MC))
    u_dr_i = rng.uniform(0.0, 1.0, size=(n_c, N_MC))
    u_w_i = rng.uniform(0.0, 1.0, size=(n_c, N_MC))
    u_rf_i = rng.uniform(0.0, 1.0, size=(n_c, N_MC))
    w_eff_i = tri_ppf(u_w_i, W_LOW, W_MODE, W_HIGH)
    ead_tot_i_flat = np.zeros((n_c, N_MC))
    for j, c in enumerate(ROAD_CLASSES):
        uc_ij = tri_ppf(u_uc_i, *uc_params[c])
        dr_ij = sample_cdf(u_dr_i, *class_cdfs[c])
        val_ij = (1.0 - u_rf_i) * rf_med_mat[:, j:j+1] + u_rf_i * rf_mean_mat[:, j:j+1] + eq_mat[:, j:j+1]
        ead_tot_i_flat += val_ij * w_eff_i * uc_ij * dr_ij
    global_mc_indep = ead_tot_i_flat.sum(axis=0)
    np.save(PROC / "_damage" / "global_mc_indep.npy", global_mc_indep)

    ref = json.loads((PROC / "_damage" / "damage_mc_summary.json").read_text(encoding="utf-8"))
    med_s = float(np.median(global_mc_shared))
    ref_med = float(ref["global_ead_flat_mc"]["median_usd"])
    pct_err = abs(med_s - ref_med) / ref_med * 100.0
    print(f"Reproduced MC EAD median=${med_s/1e9:.4f}B vs ref=${ref_med/1e9:.4f}B (diff={pct_err:.6f}%)")
    assert pct_err < 0.01, f"MC reproduction mismatch: {pct_err}%"

    val_rf_s = (1.0 - u_rf_s[None, :]) * rf_med_mat.sum(axis=1)[:, None] + u_rf_s[None, :] * rf_mean_mat.sum(axis=1)[:, None]
    eael_rf_s = val_rf_s * w_eff_s[None, :]
    eael_eq_s = eq_mat.sum(axis=1)[:, None] * w_eff_s[None, :]
    eael_tot_s = eael_rf_s + eael_eq_s

    c_df = ce.copy()
    c_df["eael_rf_mean_w50_km"] = c_df["rf_mean_val_km"] * W_MODE
    c_df["eael_rf_med_w50_km"] = c_df["rf_med_val_km"] * W_MODE
    c_df["eael_eq_w50_km"] = c_df["eq_val_km"] * W_MODE
    c_df["eael_comb_w50_km"] = c_df["combined_val_km"] * W_MODE
    c_df["eael_rf_med_km"] = np.median(eael_rf_s, axis=1)
    c_df["eael_eq_med_km"] = np.median(eael_eq_s, axis=1)
    c_df["eael_tot_med_km"] = np.median(eael_tot_s, axis=1)
    c_df["eael_tot_p05_km"] = np.percentile(eael_tot_s, 5, axis=1)
    c_df["eael_tot_p95_km"] = np.percentile(eael_tot_s, 95, axis=1)
    c_df["eael_per_10000km"] = np.where(c_df["network_km"] > 0, c_df["eael_comb_w50_km"] / c_df["network_km"] * 10000.0, 0.0)
    c_df["eael_mc_per_10000km"] = np.where(c_df["network_km"] > 0, c_df["eael_tot_med_km"] / c_df["network_km"] * 10000.0, 0.0)

    income_arr = ce["income_group"].tolist()
    for sname, smap in COST_SCHEDULES.items():
        mult = np.array([smap.get(ig, 1.0) for ig in income_arr])
        s_mat = ead_tot_s_flat * mult[:, None]
        i_mat = ead_tot_i_flat * mult[:, None]
        c_df[f"ead_med_{sname}"] = np.median(s_mat, axis=1)
        c_df[f"ead_mean_{sname}"] = np.mean(s_mat, axis=1)
        c_df[f"ead_p05_shared_{sname}"] = np.percentile(s_mat, 5, axis=1)
        c_df[f"ead_p95_shared_{sname}"] = np.percentile(s_mat, 95, axis=1)
        c_df[f"ead_p05_indep_{sname}"] = np.percentile(i_mat, 5, axis=1)
        c_df[f"ead_p95_indep_{sname}"] = np.percentile(i_mat, 95, axis=1)
        if sname == "flat":
            c_df["ead_rf_med_flat"] = np.median(ead_rf_s, axis=1)
            c_df["ead_eq_med_flat"] = np.median(ead_eq_s, axis=1)
            c_df["ead_rf_share_flat"] = np.where(
                (c_df["ead_rf_med_flat"] + c_df["ead_eq_med_flat"]) > 0,
                c_df["ead_rf_med_flat"] / (c_df["ead_rf_med_flat"] + c_df["ead_eq_med_flat"]),
                np.nan,
            )

    c_df = c_df.merge(cov[["iso3", "gdp_usd", "gdp_pc_ppp", "population", "gov_effectiveness"]], on="iso3", how="left")
    c_df = c_df.merge(comp[["iso3", "grip_km_1_4", "ratio"]].rename(columns={"ratio": "grip_completeness_ratio"}), on="iso3", how="left")
    for sname in COST_SCHEDULES:
        c_df[f"ead_pct_gdp_{sname}"] = np.where(c_df["gdp_usd"] > 0, c_df[f"ead_med_{sname}"] / c_df["gdp_usd"] * 100.0, np.nan)
        c_df[f"ead_per_km_{sname}"] = np.where(c_df["network_km"] > 0, c_df[f"ead_med_{sname}"] / c_df["network_km"], np.nan)
        c_df[f"ead_pc_{sname}"] = np.where(c_df["population"] > 0, c_df[f"ead_med_{sname}"] / c_df["population"], np.nan)
    c_df["eq_share_of_rate"] = np.where(c_df["combined_val_km"] > 0, c_df["eq_val_km"] / c_df["combined_val_km"], np.nan)
    c_df.to_csv(PROC / "_damage" / "country_damage.csv", index=False)
    print(f"Rebuilt full country_damage.csv: {len(c_df)} rows")


def rebuild_full_future_country_and_cascades() -> None:
    ce = pd.read_csv(PROC / "_exposure" / "country_exposure.csv")
    ar6_w = pd.read_csv(ANC / "A0_country_ar6_weights.csv")
    topo = pd.read_csv(PROC / "_topology" / "country_topology_isolation.csv")
    w_sum = ar6_w.groupby("iso3")["weight"].transform("sum")
    ar6_w["w_norm"] = np.where(w_sum > 0, ar6_w["weight"] / w_sum, 0.0)

    mk_parts = [pd.read_parquet(p) for p in sorted(MH7.glob("mk7_*.parquet"))]
    mk = pd.concat(mk_parts, ignore_index=True)
    m = mk["mask"].to_numpy(np.int64)
    has_ls = (m & (1 << 4)) != 0
    has_wf = (m & (1 << 2)) != 0
    has_ht = (m & (1 << 3)) != 0
    has_dr = (m & (1 << 5)) != 0
    mk["km_ls"] = np.where(has_ls, mk["km"], 0.0)
    mk["km_wf"] = np.where(has_wf, mk["km"], 0.0)
    mk["km_ht"] = np.where(has_ht, mk["km"], 0.0)
    mk["km_ls_wf"] = np.where(has_ls & has_wf, mk["km"], 0.0)
    mk["km_ls_ht"] = np.where(has_ls & has_ht, mk["km"], 0.0)
    mk["km_ls_dr"] = np.where(has_ls & has_dr, mk["km"], 0.0)
    mk["km_ls_wf_dr"] = np.where(has_ls & has_wf & has_dr, mk["km"], 0.0)
    mk["km_ls_wf_ht"] = np.where(has_ls & has_wf & has_ht, mk["km"], 0.0)
    casc = mk.groupby(["iso3", "level"], as_index=False)[
        ["km", "km_ls", "km_wf", "km_ht", "km_ls_wf", "km_ls_ht", "km_ls_dr", "km_ls_wf_dr", "km_ls_wf_ht"]
    ].sum()
    casc = casc.merge(ce[["iso3", "income_group", "network_km", "rf_mean_val_km", "eq_val_km"]], on="iso3", how="left")
    casc["ls_wf_expected_indep_km"] = np.where(casc["network_km"] > 0, casc["km_ls"] * casc["km_wf"] / casc["network_km"], 0.0)
    casc["ls_wf_enrichment"] = np.where(casc["ls_wf_expected_indep_km"] > 0, casc["km_ls_wf"] / casc["ls_wf_expected_indep_km"], np.nan)
    casc.to_csv(PROC / "_future" / "cascades_pyro_cryo.csv", index=False)
    print(f"Rebuilt full cascades_pyro_cryo.csv: {len(casc)} rows")

    parts = []
    for sc_key, sc in SCENARIOS.items():
        dt = sc["dt_c"]
        m_rows = []
        for reg, (slo, smd, shi) in AR6_RX1DAY_SCALING.items():
            m_rows.append({
                "ar6": reg,
                "rx1day_mult_med": (1.0 + smd) ** dt,
                "rf_mult_low_b15": ((1.0 + slo) ** dt) ** 1.5,
                "rf_mult_med_b15": ((1.0 + smd) ** dt) ** 1.5,
                "rf_mult_high_b15": ((1.0 + shi) ** dt) ** 1.5,
                "rf_mult_med_b10": ((1.0 + smd) ** dt) ** 1.0,
                "rf_mult_med_b22": ((1.0 + smd) ** dt) ** 2.2,
            })
        am = ar6_w.merge(pd.DataFrame(m_rows), on="ar6", how="left")
        cols = ["rx1day_mult_med", "rf_mult_low_b15", "rf_mult_med_b15", "rf_mult_high_b15", "rf_mult_med_b10", "rf_mult_med_b22"]
        for col in cols:
            am[col] = am[col] * am["w_norm"]
        cm = am.groupby("iso3", as_index=False)[cols].sum()
        df = ce[["iso3", "income_group", "network_km", "rf_mean_val_km", "eq_val_km", "combined_val_km", "rf_share_of_rate"]].merge(cm, on="iso3", how="left")
        fb = (1.0 + 0.07) ** dt
        df["rx1day_mult_med"] = df["rx1day_mult_med"].fillna(fb)
        df["rf_mult_med_b15"] = df["rf_mult_med_b15"].fillna(fb ** 1.5)
        df["rf_mult_low_b15"] = df["rf_mult_low_b15"].fillna(((1.0 + 0.045) ** dt) ** 1.5)
        df["rf_mult_high_b15"] = df["rf_mult_high_b15"].fillna(((1.0 + 0.095) ** dt) ** 1.5)
        df["rf_mult_med_b10"] = df["rf_mult_med_b10"].fillna(fb)
        df["rf_mult_med_b22"] = df["rf_mult_med_b22"].fillna(fb ** 2.2)
        df["scenario"] = sc_key
        df["ssp"] = sc["ssp"]
        df["year"] = sc["year"]
        df["gwl_c"] = sc["gwl_c"]
        df["rf_val_km_fut_med"] = df["rf_mean_val_km"] * df["rf_mult_med_b15"]
        df["dual_val_km_fut_med"] = df["rf_val_km_fut_med"] + df["eq_val_km"]
        df["dual_val_km_fut_low"] = df["rf_mean_val_km"] * df["rf_mult_low_b15"] + df["eq_val_km"]
        df["dual_val_km_fut_high"] = df["rf_mean_val_km"] * df["rf_mult_high_b15"] + df["eq_val_km"]
        df["dual_escalation_pct_med"] = np.where(df["combined_val_km"] > 0, 100.0 * (df["dual_val_km_fut_med"] - df["combined_val_km"]) / df["combined_val_km"], 0.0)
        df = df.merge(topo[["iso3", "exp_iso_pop_500k_dual", "exp_iso_person_days_500k_dual"]], on="iso3", how="left")
        ratio = np.where(df["combined_val_km"] > 0, df["dual_val_km_fut_med"] / df["combined_val_km"], 1.0)
        df["add_iso_pop_500k_med"] = df["exp_iso_pop_500k_dual"].fillna(0.0) * (ratio - 1.0)
        df["add_iso_pd_500k_med"] = df["exp_iso_person_days_500k_dual"].fillna(0.0) * (ratio - 1.0)
        parts.append(df)
    fut_c = pd.concat(parts, ignore_index=True)
    fut_c.to_csv(PROC / "_future" / "future_country_scenarios.csv", index=False)
    print(f"Rebuilt full future_country_scenarios.csv: {len(fut_c)} rows")


def assemble_canonical_results_and_fig_inputs() -> dict:
    res = {
        "exposure": json.loads((PROC / "_exposure" / "exposure_summary.json").read_text(encoding="utf-8")),
        "damage": json.loads((PROC / "_damage" / "damage_mc_summary.json").read_text(encoding="utf-8")),
        "topology": json.loads((PROC / "_topology" / "topology_summary.json").read_text(encoding="utf-8")),
        "adaptation": json.loads((PROC / "_topology" / "adaptation_summary.json").read_text(encoding="utf-8")),
        "future": json.loads((PROC / "_future" / "future_summary.json").read_text(encoding="utf-8")),
        "validation": json.loads((PROC / "_validation" / "validation_summary.json").read_text(encoding="utf-8")),
    }
    (PROC / "results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    FIG_TABLES.mkdir(parents=True, exist_ok=True)
    shutil.copy2(PROC / "results.json", FIG_TABLES / "results.json")
    for f in PROC.rglob("*"):
        if f.is_file() and f.suffix in (".csv", ".json", ".npy") and f.name != "results.json":
            sub = FIG_TABLES / f.parent.name
            sub.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, sub / f.name)
    print("Assembled canonical results.json and populated data/figures/tables/")
    return res


def style_sheet(ws, title: str, subtitle: str) -> None:
    hdr_fill = PatternFill("solid", fgColor="173F86")
    hdr_font = Font(name="Arial", size=9, bold=True, color="FFFFFF")
    title_font = Font(name="Arial", size=11, bold=True, color="1A1A1A")
    sub_font = Font(name="Arial", size=9, italic=True, color="5A5A5A")
    body_font = Font(name="Arial", size=9, color="1A1A1A")
    ws.insert_rows(1, 2)
    ws.cell(1, 1, title).font = title_font
    ws.cell(2, 1, subtitle).font = sub_font
    for c in range(1, ws.max_column + 1):
        cell = ws.cell(3, c)
        cell.fill = hdr_fill
        cell.font = hdr_font
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    for r in range(4, ws.max_row + 1):
        for c in range(1, ws.max_column + 1):
            ws.cell(r, c).font = body_font
    for col in ws.columns:
        max_len = 10
        col_letter = col[0].column_letter
        for cell in col[2:]:
            v = str(cell.value or "")
            max_len = min(38, max(max_len, len(v) + 2))
        ws.column_dimensions[col_letter].width = max_len
    ws.freeze_panes = "A4"


def write_workbook(path: Path, readme_rows: list[tuple[str, str]], sheets: list[tuple[str, str, str, pd.DataFrame]]) -> None:
    wb = openpyxl.Workbook()
    ws0 = wb.active
    ws0.title = "README"
    ws0.append(["Sheet", "Description"])
    for k, v in readme_rows:
        ws0.append([k, v])
    style_sheet(ws0, path.stem.replace("_", " "), "Landslide isolation concentrates on single-access mountain roads")

    for sname, title, subtitle, df in sheets:
        ws = wb.create_sheet(sname[:31])
        ws.append(list(df.columns))
        for row in df.itertuples(index=False, name=None):
            ws.append([None if (isinstance(x, float) and not np.isfinite(x)) else x for x in row])
        style_sheet(ws, title, subtitle)
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
    print(f"Wrote {path.name} ({len(sheets) + 1} sheets)")


def build_supplementary_tables_and_data(res: dict) -> None:
    SUPP_T.mkdir(parents=True, exist_ok=True)
    SUPP_D.mkdir(parents=True, exist_ok=True)

    exp = res["exposure"]
    dmg = res["damage"]
    top = res["topology"]
    adp = res["adaptation"]
    fut = res["future"]
    val = res["validation"]

    s1 = pd.DataFrame([
        ("Total modelled road network (5 classes, 214 countries)", f"{exp['network_km']:,.0f}", "km", "Overture 2026-08-19.0 / mh7"),
        ("Rainfall-triggered exposed road length (RF mean)", f"{exp['global_landslide']['rf_mean_exposed_km']:,.0f}", "km", "Arup LS_RF_Mean"),
        ("Earthquake-triggered material road length (>=1e-3)", f"{exp['global_landslide']['eq_material_km']:,.0f}", "km", "Arup ls_eq_tiled"),
        ("ThinkHazard medium or high landslide road length", f"{exp['global_landslide']['th_material_km']:,.0f}", "km", "Arup LS_TH_COG"),
        ("Combined integrated annual landslide rate (RF+EQ)", f"{exp['global_landslide']['combined_val_km']:,.1f}", "events km^-1 yr^-1", "79.0% RF / 21.0% EQ"),
        ("Expected annual disrupted road length (EAEL, MC median)", f"{dmg['global_eael_mc']['total_med_km_yr']:,.1f}", "km yr^-1", f"5-95%: {dmg['global_eael_mc']['total_p05_km_yr']:,.0f}-{dmg['global_eael_mc']['total_p95_km_yr']:,.0f}"),
        ("Expected annual direct damage (EAD, flat, MC median)", f"{dmg['global_ead_flat_mc']['median_usd']/1e9:.3f}", "USD billion yr^-1", f"Shared 5-95%: {dmg['global_ead_flat_mc']['p05_shared_usd']/1e9:.3f}-{dmg['global_ead_flat_mc']['p95_shared_usd']/1e9:.3f}"),
        ("EAD 5-95% interval (independent country draws)", f"{dmg['global_ead_flat_mc']['p05_indep_usd']/1e9:.3f}-{dmg['global_ead_flat_mc']['p95_indep_usd']/1e9:.3f}", "USD billion yr^-1", f"Shared/Indep ratio: {dmg['global_ead_flat_mc']['shared_to_indep_iq90_ratio']:.2f}x"),
        ("Routed strategic road network (156 countries)", f"{top['total_routed_network_km']:,.0f}", "km", "Motorway, trunk, primary"),
        ("Zero-redundancy articulation bridges", f"{top['total_bridge_km']:,.0f}", "km", f"{top['global_bridge_len_share_pct']:.2f}% of strategic km"),
        ("Bridge-to-meshed landslide hazard amplification", f"{top['global_bridge_hazard_ratio']:.3f}", "ratio", f"{top['pct_countries_bridge_hazard_gt_1']:.1f}% of countries >1.0"),
        ("Expected annual newly isolated urban pop (>=500k hub)", f"{top['global_exp_iso_pop_500k_dual']/1e6:.2f}", "million people yr^-1", f"RF {top['global_exp_iso_pop_500k_rf']/1e6:.2f}M / EQ {top['global_exp_iso_pop_500k_eq']/1e6:.2f}M"),
        ("Expected annual isolated person-days (>=500k hub)", f"{top['global_exp_iso_person_days_500k_dual']/1e6:.2f}", "million person-days yr^-1", "98.0% in low/middle income"),
        ("Expected annual primary-hub isolation (>=50k centers)", f"{top['global_exp_iso_pop_hub_dual']/1e6:.2f}", "million people yr^-1", f"{top['global_exp_iso_person_days_hub_dual']/1e6:.2f}M person-days yr^-1"),
        ("50-year synoptic/seismic cluster isolation", f"{top['global_exp_iso_pop_500k_50yr']/1e6:.2f}", "million people", f"{top['global_exp_iso_person_days_500k_50yr']/1e6:.1f}M person-days"),
        ("Isolation avoided at $1.0B (Mixed Bypass+Stabilize)", f"{adp['checkpoints_mixed_optimal']['$1B']['pct_global_pd_avoided']:.1f}", "%", f"vs {adp['checkpoints_stabilize_only']['$1B']['pct_global_pd_avoided']:.1f}% Stabilize-only"),
        ("Isolation avoided at $10.0B (Direct EAD-only targeting)", f"{adp['checkpoints_ead_only']['$10B']['pct_global_pd_avoided']:.2f}", "%", "Proves 400-fold misallocation"),
        ("Pyro-geomorphic overlap (Landslide x Wildfire, material)", f"{exp['co_exposure_500m']['material']['pairs']['wildfire']['co_exposed_km']:,.0f}", "km", f"{exp['co_exposure_500m']['material']['pairs']['wildfire']['share_of_landslide_pct']:.2f}% of material landslide"),
        ("Terrain segregation (Landslide x Coastal / River)", f"{val['terrain_segregation_material']['coastal_flood']['enrichment_ratio']:.3f} / {val['terrain_segregation_material']['fluvial_flood']['enrichment_ratio']:.3f}", "enrichment ratio", "98.7% / 86.1% countries <1.0"),
        ("Future dual-trigger escalation (SSP2-4.5 / SSP5-8.5, 2080)", f"+{fut['scenarios']['ssp245_2080']['dual_escalation_pct_med']:.1f}% / +{fut['scenarios']['ssp585_2080']['dual_escalation_pct_med']:.1f}%", "%", f"+{fut['scenarios']['ssp245_2080']['add_iso_person_days_500k_med']/1e6:.2f}M / +{fut['scenarios']['ssp585_2080']['add_iso_person_days_500k_med']/1e6:.2f}M pd yr^-1"),
    ], columns=["Quantity", "Value", "Units", "Notes"])
    s1.to_csv(SUPP_T / "Table_S1_global_summary.csv", index=False)

    pd.read_csv(PROC / "_exposure" / "class_exposure.csv").to_csv(SUPP_T / "Table_S2_road_class_exposure.csv", index=False)
    pd.read_csv(PROC / "_damage" / "nirandjan_landslide_curves.csv").to_csv(SUPP_T / "Table_S3_nirandjan_curves.csv", index=False)
    pd.read_csv(PROC / "_damage" / "cost_schedules.csv").to_csv(SUPP_T / "Table_S4_cost_schedules.csv", index=False)
    pd.read_csv(PROC / "_damage" / "income_tests.csv").to_csv(SUPP_T / "Table_S5_income_tests.csv", index=False)
    pd.read_csv(PROC / "_damage" / "burden_regression.csv").to_csv(SUPP_T / "Table_S6_burden_regression.csv", index=False)
    pd.read_csv(PROC / "_damage" / "variance_decomposition.csv").head(30).to_csv(SUPP_T / "Table_S7_variance_decomposition.csv", index=False)
    pd.read_csv(PROC / "_topology" / "adaptation_frontier_curve.csv").to_csv(SUPP_T / "Table_S8_adaptation_frontier.csv", index=False)
    pd.read_csv(PROC / "_validation" / "model_cross_checks.csv").to_csv(SUPP_T / "Table_S9_validation_crosschecks.csv", index=False)
    pd.read_csv(PROC / "_validation" / "spatial_block_cv.csv").to_csv(SUPP_T / "Table_S10_spatial_block_cv.csv", index=False)

    cd = pd.read_csv(PROC / "_damage" / "country_damage.csv")
    ct = pd.read_csv(PROC / "_topology" / "country_topology_isolation.csv")
    ca = pd.read_csv(PROC / "_topology" / "adaptation_by_country.csv")
    lisa = pd.read_csv(PROC / "_damage" / "lisa_countries.csv")
    bot = pd.read_csv(PROC / "_topology" / "global_bottleneck_links_top250.csv")

    write_workbook(
        SUPP_D / "Supplementary_Data_1.xlsx",
        [
            ("Country_Exposure_Damage", "214 countries: dual-trigger exposure, EAEL, Monte Carlo EAD across 3 cost schedules, burden, and covariates"),
            ("Country_Topology_Isolation", "156 routed countries: articulation bridges, bridge hazard amplification, stochastic urban isolation, detours, person-days"),
            ("Top250_Bottleneck_Links", "Top 250 global single-thread landslide articulation bottlenecks (coordinates, rates, isolated pop, person-days; no raw geometry)"),
            ("Country_LISA_Clusters", "214 countries: Global and local Moran's I spatial cluster classifications for intensity and burden"),
        ],
        [
            ("Country_Exposure_Damage", "Country-level landslide exposure and direct damage (n = 214)", "3,000 Monte Carlo draws, seed 20261201; derived sums only", cd),
            ("Country_Topology_Isolation", "Country-level strategic road topology and landslide isolation (n = 156)", "Contracted strategic graphs with GHS-UCDB urban centers", ct),
            ("Top250_Bottleneck_Links", "Top 250 single-thread landslide bottleneck links globally", "Ranked by expected annual isolated person-days", bot),
            ("Country_LISA_Clusters", "Local Moran's I spatial clustering (k = 8, 999 permutations)", "Intensity and economic burden clusters", lisa),
        ],
    )

    write_workbook(
        SUPP_D / "Supplementary_Data_2.xlsx",
        [
            ("Adaptation_Frontier", "Global Stabilize-vs-Bypass MCKP frontier across $0.1B to $50B for 4 allocation modes"),
            ("Adaptation_By_Country", "149 countries: optimal link counts, spending, and isolation avoided at $5B, $10B, and $20B"),
            ("Income_Tests", "Kruskal-Wallis and Holm-adjusted Dunn post-hoc tests across World Bank income groups"),
            ("Burden_Regression", "HC3 heteroskedasticity-consistent OLS regressions (7 specifications, n = 167)"),
            ("Variance_Decomposition", "Normalized first-order Sobol variance shares of log(EAD) globally and by country"),
            ("Validation_CrossChecks", "Cross-layer correlations across Arup layers and 500 m terrain segregation against floods"),
            ("Spatial_Block_CV", "Leave-one-AR6-continent-out spatial cross-validation for burden and isolation models"),
            ("Literature_Benchmarks", "Quantitative comparison with Koks et al. (2019), Duan et al. (2025/2026), and Froude & Petley (2018)"),
        ],
        [
            ("Adaptation_Frontier", "Global Stabilize-vs-Bypass adaptation frontier", "MCKP optimization across $0.1B-$50B with 200 MC draws", pd.read_csv(PROC / "_topology" / "adaptation_frontier_curve.csv")),
            ("Adaptation_By_Country", "Country adaptation allocations (n = 149)", "Optimal mixed Bypass+Stabilize portfolios", ca),
            ("Income_Tests", "Non-parametric income-group tests", "Kruskal-Wallis and Holm-Dunn post-hoc", pd.read_csv(PROC / "_damage" / "income_tests.csv")),
            ("Burden_Regression", "HC3 OLS burden and damage regressions", "7 specifications with VIF and standardized betas", pd.read_csv(PROC / "_damage" / "burden_regression.csv")),
            ("Variance_Decomposition", "Global and country Sobol variance decomposition", "Damage ratio, unit cost, W_eff, RF model", pd.read_csv(PROC / "_damage" / "variance_decomposition.csv")),
            ("Validation_CrossChecks", "Cross-layer validation and terrain segregation", "214 countries, 246 tiles, and 500 m mk7 masks", pd.read_csv(PROC / "_validation" / "model_cross_checks.csv")),
            ("Spatial_Block_CV", "Leave-one-continent-out spatial block CV", "Out-of-fold R^2, RMSE, MAE, and Spearman rho", pd.read_csv(PROC / "_validation" / "spatial_block_cv.csv")),
            ("Literature_Benchmarks", "Comparison with prior global assessments", "Methodological and numerical reconciliation", pd.read_csv(PROC / "_validation" / "literature_benchmarks.csv")),
        ],
    )

    write_workbook(
        SUPP_D / "Supplementary_Data_3.xlsx",
        [
            ("Future_Country_Scenarios", "856 rows (214 countries x 4 IPCC AR6 scenarios): SSP2-4.5 & SSP5-8.5 for 2050 and 2080"),
            ("Future_AR6_Regions", "176 rows (44 AR6 regions x 4 scenarios): climate escalation vs fixed seismic tectonic baseline"),
            ("Pyro_Cryo_Cascades", "642 rows (214 countries x 3 severity levels): 500 m Landslide x Wildfire, Heat, and Drought overlap"),
            ("Tile_Summary_246", "246 10x10-degree tiles: dual-trigger landslide exposure, rates, and non-flood co-exposure"),
            ("Road_Class_Exposure", "5 Overture road classes: motorway, trunk, primary, secondary, tertiary"),
            ("Nirandjan_Curves", "All 34 road landslide vulnerability curves parsed directly from Nirandjan et al. (2024) L_Categorical"),
        ],
        [
            ("Future_Country_Scenarios", "Projected national landslide rates and isolation (2050 & 2080)", "IPCC AR6 WGI regional Rx1day scaling with beta = 1.5", pd.read_csv(PROC / "_future" / "future_country_scenarios.csv")),
            ("Future_AR6_Regions", "Projected IPCC AR6 regional landslide escalation", "Climate-driven rainfall shift vs fixed seismic trigger", pd.read_csv(PROC / "_future" / "future_ar6_scenarios.csv")),
            ("Pyro_Cryo_Cascades", "Exact 500 m sub-segment non-flood co-exposure", "Landslide x Wildfire, Extreme Heat, and Drought", pd.read_csv(PROC / "_future" / "cascades_pyro_cryo.csv")),
            ("Tile_Summary_246", "Tile-level global landslide exposure (n = 246 tiles)", "Paired with tile centroid coordinates", pd.read_csv(PROC / "_exposure" / "tile_landslide.csv")),
            ("Road_Class_Exposure", "Global landslide exposure by road hierarchy", "All 5 modelled Overture road classes", pd.read_csv(PROC / "_exposure" / "class_exposure.csv")),
            ("Nirandjan_Curves", "Parsed Nirandjan et al. (2024) L_Categorical road curves (n = 34)", "Empirical damage factor ensembles by road class", pd.read_csv(PROC / "_damage" / "nirandjan_landslide_curves.csv")),
        ],
    )


def main() -> int:
    rebuild_full_country_damage_and_mc()
    rebuild_full_future_country_and_cascades()
    res = assemble_canonical_results_and_fig_inputs()
    build_supplementary_tables_and_data(res)
    print("ALL SUPPLEMENTARY TABLES AND DATA WORKBOOKS COMPLETE.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
