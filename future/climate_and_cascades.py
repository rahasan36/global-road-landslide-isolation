"""Landslide isolation concentrates on single-access mountain roads

Author: Rakibul Ahasan
"""
from __future__ import annotations

import argparse
import json
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
SEED = 20261204
W_EFF_KM = 0.050
BASE_GWL_C = 0.80

SCENARIOS = {
    "ssp245_2050": {"ssp": "SSP2-4.5", "year": 2050, "gwl_c": 2.0, "dt_c": 2.0 - BASE_GWL_C},
    "ssp245_2080": {"ssp": "SSP2-4.5", "year": 2080, "gwl_c": 2.7, "dt_c": 2.7 - BASE_GWL_C},
    "ssp585_2050": {"ssp": "SSP5-8.5", "year": 2050, "gwl_c": 2.4, "dt_c": 2.4 - BASE_GWL_C},
    "ssp585_2080": {"ssp": "SSP5-8.5", "year": 2080, "gwl_c": 4.4, "dt_c": 4.4 - BASE_GWL_C},
}

BETA_CENTRAL = 1.5
BETA_LOW = 1.0
BETA_HIGH = 2.2

AR6_RX1DAY_SCALING = {
    "GIC": (0.070, 0.095, 0.125),
    "NWN": (0.060, 0.085, 0.110),
    "NEN": (0.060, 0.085, 0.110),
    "WNA": (0.045, 0.065, 0.090),
    "CNA": (0.040, 0.065, 0.090),
    "ENA": (0.045, 0.070, 0.095),
    "NCA": (0.020, 0.050, 0.080),
    "SCA": (0.025, 0.055, 0.085),
    "CAR": (0.025, 0.055, 0.085),
    "NWS": (0.050, 0.075, 0.105),
    "NSA": (0.045, 0.075, 0.105),
    "NES": (0.020, 0.050, 0.085),
    "SAM": (0.040, 0.065, 0.095),
    "SWS": (0.015, 0.040, 0.065),
    "SES": (0.045, 0.070, 0.095),
    "SSA": (0.025, 0.050, 0.075),
    "NEU": (0.050, 0.070, 0.095),
    "WCE": (0.045, 0.065, 0.085),
    "EEU": (0.045, 0.070, 0.095),
    "MED": (0.020, 0.045, 0.070),
    "SAH": (0.020, 0.065, 0.110),
    "WAF": (0.040, 0.070, 0.105),
    "CAF": (0.050, 0.075, 0.105),
    "NEAF": (0.055, 0.085, 0.120),
    "SEAF": (0.045, 0.070, 0.100),
    "WSAF": (0.015, 0.040, 0.070),
    "ESAF": (0.025, 0.055, 0.085),
    "MDG": (0.030, 0.060, 0.090),
    "RAR": (0.065, 0.090, 0.120),
    "WSB": (0.055, 0.080, 0.105),
    "ESB": (0.060, 0.085, 0.110),
    "RFE": (0.060, 0.085, 0.110),
    "WCA": (0.045, 0.070, 0.095),
    "ECA": (0.050, 0.075, 0.100),
    "TIB": (0.065, 0.090, 0.120),
    "EAS": (0.055, 0.080, 0.105),
    "ARP": (0.040, 0.080, 0.120),
    "SAS": (0.060, 0.085, 0.115),
    "SEA": (0.050, 0.075, 0.105),
    "NAU": (0.035, 0.065, 0.095),
    "CAU": (0.025, 0.055, 0.085),
    "EAU": (0.035, 0.060, 0.090),
    "SAU": (0.015, 0.045, 0.075),
    "NZ": (0.045, 0.070, 0.095),
    "EAN": (0.055, 0.080, 0.105),
    "WAN": (0.055, 0.080, 0.105),
}

BIT_FLUVIAL = 1 << 0
BIT_COASTAL = 1 << 1
BIT_WILDFIRE = 1 << 2
BIT_HEAT = 1 << 3
BIT_LANDSLIDE = 1 << 4
BIT_DROUGHT = 1 << 5


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_tile_latitudes(tile_geojson: Path) -> dict[int, tuple[float, float, float]]:
    with open(tile_geojson, "r", encoding="utf-8") as f:
        gj = json.load(f)
    out = {}
    for feat in gj["features"]:
        tid = int(feat["properties"]["id"])
        coords = np.asarray(feat["geometry"]["coordinates"][0], dtype=np.float64)
        ymin, ymax = float(coords[:, 1].min()), float(coords[:, 1].max())
        out[tid] = (ymin, 0.5 * (ymin + ymax), ymax)
    return out


def load_mh7_baseline_and_cascades(mh7_dir: Path, tile_lats: dict[int, tuple[float, float, float]]):
    b7_files = sorted(mh7_dir.glob("b7_*.parquet"))
    mk7_files = sorted(mh7_dir.glob("mk7_*.parquet"))
    tot_files = sorted(mh7_dir.glob("tot_*.parquet"))

    tot_parts = []
    for f in tot_files:
        tid = int(f.stem.split("_")[1])
        df = pd.read_parquet(f)
        if len(df):
            df["tile_id"] = tid
            tot_parts.append(df)
    tot_df = pd.concat(tot_parts, ignore_index=True)
    tot_df["clat"] = tot_df["tile_id"].map(lambda t: tile_lats.get(t, (0.0, 0.0, 0.0))[1])

    cty_tot = tot_df.groupby("iso3", as_index=False)["km"].sum().rename(columns={"km": "total_road_km"})

    b7_parts = []
    for f in b7_files:
        tid = int(f.stem.split("_")[1])
        df = pd.read_parquet(f)
        df = df[(df["hazard"] == "landslide") & (df["layer"].isin(["rf_mean", "rf_median", "eq"]))].copy()
        if len(df):
            df["tile_id"] = tid
            b7_parts.append(df)
    ls_b7 = pd.concat(b7_parts, ignore_index=True)
    ls_b7["clat"] = ls_b7["tile_id"].map(lambda t: tile_lats.get(t, (0.0, 0.0, 0.0))[1])

    pos = ls_b7[ls_b7["band"] > 0]
    val_piv = pos.pivot_table(index="iso3", columns="layer", values="val_km", aggfunc="sum", fill_value=0.0).reset_index()
    for col in ("rf_mean", "rf_median", "eq"):
        if col not in val_piv.columns:
            val_piv[col] = 0.0
    val_piv = val_piv.rename(
        columns={"rf_mean": "rf_val_km", "rf_median": "rf_med_val_km", "eq": "eq_val_km"}
    )

    exp_pos = ls_b7[ls_b7["band"] >= 2]
    exp_piv = exp_pos.pivot_table(index="iso3", columns="layer", values="km", aggfunc="sum", fill_value=0.0).reset_index()
    for col in ("rf_mean", "rf_median", "eq"):
        if col not in exp_piv.columns:
            exp_piv[col] = 0.0
    exp_piv = exp_piv.rename(
        columns={"rf_mean": "rf_exposed_km", "rf_median": "rf_med_exposed_km", "eq": "eq_exposed_km"}
    )

    cty_ls = cty_tot.merge(val_piv, on="iso3", how="left").merge(exp_piv, on="iso3", how="left").fillna(0.0)
    cty_ls["dual_val_km"] = cty_ls["rf_val_km"] + cty_ls["eq_val_km"]
    cty_ls["rf_rate"] = np.where(cty_ls["total_road_km"] > 0, cty_ls["rf_val_km"] / cty_ls["total_road_km"], 0.0)
    cty_ls["eq_rate"] = np.where(cty_ls["total_road_km"] > 0, cty_ls["eq_val_km"] / cty_ls["total_road_km"], 0.0)
    cty_ls["dual_rate"] = cty_ls["rf_rate"] + cty_ls["eq_rate"]
    cty_ls["rf_share_of_dual"] = np.where(cty_ls["dual_val_km"] > 0, cty_ls["rf_val_km"] / cty_ls["dual_val_km"], 0.0)
    cty_ls["eq_share_of_dual"] = np.where(cty_ls["dual_val_km"] > 0, cty_ls["eq_val_km"] / cty_ls["dual_val_km"], 0.0)

    def belt_label(lat_arr):
        return np.where(
            lat_arr >= 55.0,
            "cryosphere_gt55N",
            np.where((lat_arr >= 25.0) & (lat_arr < 45.0), "high_mountain_25N_45N",
                     np.where((lat_arr > -25.0) & (lat_arr < 25.0), "tropics_25S_25N", "other_lat")),
        )

    tot_df["belt"] = belt_label(tot_df["clat"].to_numpy())
    ls_b7["belt"] = belt_label(ls_b7["clat"].to_numpy())

    belt_tot = tot_df.groupby("belt")["km"].sum().to_dict()
    belt_ls = (
        ls_b7[ls_b7["band"] >= 2]
        .pivot_table(index="belt", columns="layer", values="km", aggfunc="sum", fill_value=0.0)
    )
    belt_val = (
        ls_b7[ls_b7["band"] > 0]
        .pivot_table(index="belt", columns="layer", values="val_km", aggfunc="sum", fill_value=0.0)
    )

    mk_parts = []
    for f in mk7_files:
        tid = int(f.stem.split("_")[1])
        df = pd.read_parquet(f)
        if len(df):
            df["tile_id"] = tid
            mk_parts.append(df)
    mk = pd.concat(mk_parts, ignore_index=True)
    mk["clat"] = mk["tile_id"].map(lambda t: tile_lats.get(t, (0.0, 0.0, 0.0))[1])
    mk["belt"] = belt_label(mk["clat"].to_numpy())

    m_int = mk["mask"].to_numpy(np.int64)
    has_ls = (m_int & BIT_LANDSLIDE) != 0
    has_wf = (m_int & BIT_WILDFIRE) != 0
    has_ht = (m_int & BIT_HEAT) != 0
    has_dr = (m_int & BIT_DROUGHT) != 0

    mk["km_ls"] = np.where(has_ls, mk["km"], 0.0)
    mk["km_wf"] = np.where(has_wf, mk["km"], 0.0)
    mk["km_ht"] = np.where(has_ht, mk["km"], 0.0)
    mk["km_ls_wf"] = np.where(has_ls & has_wf, mk["km"], 0.0)
    mk["km_ls_ht"] = np.where(has_ls & has_ht, mk["km"], 0.0)
    mk["km_ls_dr"] = np.where(has_ls & has_dr, mk["km"], 0.0)
    mk["km_ls_wf_dr"] = np.where(has_ls & has_wf & has_dr, mk["km"], 0.0)
    mk["km_ls_wf_ht"] = np.where(has_ls & has_wf & has_ht, mk["km"], 0.0)

    casc_cty = (
        mk.groupby(["iso3", "level"], as_index=False)[
            ["km", "km_ls", "km_wf", "km_ht", "km_ls_wf", "km_ls_ht", "km_ls_dr", "km_ls_wf_dr", "km_ls_wf_ht"]
        ]
        .sum()
    )
    mk_mat = mk[mk["level"] == "material"]
    cryo_cty = (
        mk_mat[mk_mat["belt"] == "cryosphere_gt55N"]
        .groupby("iso3", as_index=False)["km_ls"]
        .sum()
        .rename(columns={"km_ls": "cryo_gt55N_ls_material_km"})
    )
    hmtn_cty = (
        mk_mat[mk_mat["belt"] == "high_mountain_25N_45N"]
        .groupby("iso3", as_index=False)["km_ls"]
        .sum()
        .rename(columns={"km_ls": "hmtn_25N_45N_ls_material_km"})
    )

    casc_glob = (
        mk.groupby("level", as_index=False)[
            ["km", "km_ls", "km_wf", "km_ht", "km_ls_wf", "km_ls_ht", "km_ls_dr", "km_ls_wf_dr", "km_ls_wf_ht"]
        ]
        .sum()
    )
    tot_global_km = float(cty_tot["total_road_km"].sum())
    casc_glob["total_road_km"] = tot_global_km
    casc_glob["ls_wf_expected_indep_km"] = (casc_glob["km_ls"] * casc_glob["km_wf"]) / tot_global_km
    casc_glob["ls_wf_enrichment"] = np.where(
        casc_glob["ls_wf_expected_indep_km"] > 0,
        casc_glob["km_ls_wf"] / casc_glob["ls_wf_expected_indep_km"],
        np.nan,
    )
    casc_glob["ls_ht_expected_indep_km"] = (casc_glob["km_ls"] * casc_glob["km_ht"]) / tot_global_km
    casc_glob["ls_ht_enrichment"] = np.where(
        casc_glob["ls_ht_expected_indep_km"] > 0,
        casc_glob["km_ls_ht"] / casc_glob["ls_ht_expected_indep_km"],
        np.nan,
    )

    casc_belt = (
        mk.groupby(["belt", "level"], as_index=False)[
            ["km_ls", "km_wf", "km_ht", "km_ls_wf", "km_ls_ht", "km_ls_wf_dr"]
        ]
        .sum()
    )
    casc_belt["belt_total_road_km"] = casc_belt["belt"].map(belt_tot).fillna(0.0)

    log(f"Loaded mh7 baseline & mk7 cascades: {len(cty_ls)} countries, {tot_global_km:,.0f} km total roads")
    return cty_ls, casc_cty, cryo_cty, hmtn_cty, casc_glob, casc_belt, belt_tot, belt_ls, belt_val


def main() -> int:
    ap = argparse.ArgumentParser(description="IPCC AR6 future landslide & pyro/cryo cascade projections")
    ap.add_argument("--mh7-dir", type=Path, default=REPO / "data" / "interim" / "mh7")
    ap.add_argument("--topo-dir", type=Path, default=REPO / "data" / "processed" / "_topology")
    ap.add_argument("--tile-geojson", type=Path, default=REPO / "data" / "ancillary" / "tile_extents.geojson")
    ap.add_argument("--results-zip", type=Path, default=REPO / "data" / "raw" / "flood_coexposure" / "grfc_processed_results.zip")
    ap.add_argument("--code-zip", type=Path, default=REPO / "data" / "raw" / "flood_coexposure" / "grfc_code.zip")
    ap.add_argument("--out-dir", type=Path, default=REPO / "data" / "processed" / "_future")
    args = ap.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    tile_lats = load_tile_latitudes(args.tile_geojson)
    (
        cty_ls,
        casc_cty,
        cryo_cty,
        hmtn_cty,
        casc_glob,
        casc_belt,
        belt_tot,
        belt_ls,
        belt_val,
    ) = load_mh7_baseline_and_cascades(args.mh7_dir, tile_lats)

    with zipfile.ZipFile(args.results_zip) as zr:
        ar6_w = pd.read_csv(zr.open("data/processed/_ar6/A0_country_ar6_weights.csv"))
        rq = pd.read_csv(zr.open("data/processed/_rq/country_rq.csv"))[["iso3", "income_group", "REGION_WB", "gdp_usd", "population"]]
    with zipfile.ZipFile(args.code_zip) as zc:
        cov = pd.read_csv(zc.open("global-road-flood-coexposure/data/external/country_covariates.csv"))[
            ["iso3", "income_group"]
        ]
    ig_map = {}
    for df_i in (cov, rq):
        for r in df_i.dropna(subset=["income_group"]).itertuples(index=False):
            if str(r.iso3) not in ig_map:
                ig_map[str(r.iso3)] = str(r.income_group)

    w_sum = ar6_w.groupby("iso3")["weight"].transform("sum")
    ar6_w["w_norm"] = np.where(w_sum > 0, ar6_w["weight"] / w_sum, 0.0)

    ar6_mult_rows = []
    for reg, (s_lo, s_md, s_hi) in AR6_RX1DAY_SCALING.items():
        for sc_key, sc in SCENARIOS.items():
            dt = sc["dt_c"]
            p_lo = (1.0 + s_lo) ** dt
            p_md = (1.0 + s_md) ** dt
            p_hi = (1.0 + s_hi) ** dt
            ar6_mult_rows.append(
                {
                    "ar6": reg,
                    "scenario": sc_key,
                    "ssp": sc["ssp"],
                    "year": sc["year"],
                    "gwl_c": sc["gwl_c"],
                    "dt_c": dt,
                    "rx1day_mult_low": p_lo,
                    "rx1day_mult_med": p_md,
                    "rx1day_mult_high": p_hi,
                    "rf_mult_med_b15": p_md ** BETA_CENTRAL,
                    "rf_mult_low_b15": p_lo ** BETA_CENTRAL,
                    "rf_mult_high_b15": p_hi ** BETA_CENTRAL,
                    "rf_mult_med_b10": p_md ** BETA_LOW,
                    "rf_mult_med_b22": p_md ** BETA_HIGH,
                }
            )
    ar6_mult_df = pd.DataFrame(ar6_mult_rows)

    cty_sc_parts = []
    ar6_meta = ar6_w[["ar6", "ar6_name", "ar6_continent"]].drop_duplicates("ar6")
    for sc_key, sc in SCENARIOS.items():
        sub_m = ar6_mult_df[ar6_mult_df["scenario"] == sc_key]
        m = ar6_w.merge(sub_m, on="ar6", how="left")
        agg_cols = [
            "rx1day_mult_low",
            "rx1day_mult_med",
            "rx1day_mult_high",
            "rf_mult_med_b15",
            "rf_mult_low_b15",
            "rf_mult_high_b15",
            "rf_mult_med_b10",
            "rf_mult_med_b22",
        ]
        for c in agg_cols:
            m[c] = m[c] * m["w_norm"]
        cm = m.groupby("iso3", as_index=False)[agg_cols].sum()

        c_df = cty_ls.merge(cm, on="iso3", how="left")
        dt = sc["dt_c"]
        fallback_p = (1.0 + 0.07) ** dt
        c_df["rx1day_mult_med"] = c_df["rx1day_mult_med"].fillna(fallback_p)
        c_df["rx1day_mult_low"] = c_df["rx1day_mult_low"].fillna((1.0 + 0.045) ** dt)
        c_df["rx1day_mult_high"] = c_df["rx1day_mult_high"].fillna((1.0 + 0.095) ** dt)
        c_df["rf_mult_med_b15"] = c_df["rf_mult_med_b15"].fillna(fallback_p ** BETA_CENTRAL)
        c_df["rf_mult_low_b15"] = c_df["rf_mult_low_b15"].fillna(((1.0 + 0.045) ** dt) ** BETA_CENTRAL)
        c_df["rf_mult_high_b15"] = c_df["rf_mult_high_b15"].fillna(((1.0 + 0.095) ** dt) ** BETA_CENTRAL)
        c_df["rf_mult_med_b10"] = c_df["rf_mult_med_b10"].fillna(fallback_p ** BETA_LOW)
        c_df["rf_mult_med_b22"] = c_df["rf_mult_med_b22"].fillna(fallback_p ** BETA_HIGH)

        c_df["scenario"] = sc_key
        c_df["ssp"] = sc["ssp"]
        c_df["year"] = sc["year"]
        c_df["gwl_c"] = sc["gwl_c"]
        c_df["dt_c"] = dt
        c_df["income_group"] = c_df["iso3"].map(ig_map).fillna("Unclassified")

        c_df["rf_val_km_fut_med"] = c_df["rf_val_km"] * c_df["rf_mult_med_b15"]
        c_df["rf_val_km_fut_low"] = c_df["rf_val_km"] * c_df["rf_mult_low_b15"]
        c_df["rf_val_km_fut_high"] = c_df["rf_val_km"] * c_df["rf_mult_high_b15"]
        c_df["rf_val_km_fut_b10"] = c_df["rf_val_km"] * c_df["rf_mult_med_b10"]
        c_df["rf_val_km_fut_b22"] = c_df["rf_val_km"] * c_df["rf_mult_med_b22"]

        c_df["dual_val_km_fut_med"] = c_df["rf_val_km_fut_med"] + c_df["eq_val_km"]
        c_df["dual_val_km_fut_low"] = c_df["rf_val_km_fut_low"] + c_df["eq_val_km"]
        c_df["dual_val_km_fut_high"] = c_df["rf_val_km_fut_high"] + c_df["eq_val_km"]
        c_df["dual_val_km_fut_b10"] = c_df["rf_val_km_fut_b10"] + c_df["eq_val_km"]
        c_df["dual_val_km_fut_b22"] = c_df["rf_val_km_fut_b22"] + c_df["eq_val_km"]

        c_df["dual_escalation_pct_med"] = np.where(
            c_df["dual_val_km"] > 0,
            100.0 * (c_df["dual_val_km_fut_med"] - c_df["dual_val_km"]) / c_df["dual_val_km"],
            0.0,
        )
        c_df["rf_escalation_pct_med"] = 100.0 * (c_df["rf_mult_med_b15"] - 1.0)
        c_df["future_rf_share_of_dual"] = np.where(
            c_df["dual_val_km_fut_med"] > 0,
            c_df["rf_val_km_fut_med"] / c_df["dual_val_km_fut_med"],
            0.0,
        )
        cty_sc_parts.append(c_df)

    df_cty_sc = pd.concat(cty_sc_parts, ignore_index=True)

    topo_cty = pd.read_csv(args.topo_dir / "country_topology_isolation.csv")
    cand = pd.read_parquet(args.topo_dir / "adaptation_candidates.parquet")

    brg = cand[cand["is_bridge"]].copy()
    has_500k_set = set(topo_cty.loc[topo_cty["n_large_centers_500k"] > 0, "iso3"])
    brg["iso_pop_eff"] = np.where(
        brg["iso3"].isin(has_500k_set),
        brg["isolated_pop_if_cut"],
        brg["isolated_pop_hub_if_cut"],
    )
    brg["base_pd_w"] = brg["p_cut_dual"] * brg["iso_pop_eff"]

    iso_prop_rows = []
    for sc_key in SCENARIOS:
        sub_c = df_cty_sc[df_cty_sc["scenario"] == sc_key].set_index("iso3")
        rf_mult_med_map = sub_c["rf_mult_med_b15"].to_dict()
        rf_mult_lo_map = sub_c["rf_mult_low_b15"].to_dict()
        rf_mult_hi_map = sub_c["rf_mult_high_b15"].to_dict()
        rf_mult_b10_map = sub_c["rf_mult_med_b10"].to_dict()
        rf_mult_b22_map = sub_c["rf_mult_med_b22"].to_dict()

        m_med = brg["iso3"].map(rf_mult_med_map).fillna(1.0).to_numpy()
        m_lo = brg["iso3"].map(rf_mult_lo_map).fillna(1.0).to_numpy()
        m_hi = brg["iso3"].map(rf_mult_hi_map).fillna(1.0).to_numpy()
        m_b10 = brg["iso3"].map(rf_mult_b10_map).fillna(1.0).to_numpy()
        m_b22 = brg["iso3"].map(rf_mult_b22_map).fillna(1.0).to_numpy()

        rf_rk = brg["rf_rate_km"].to_numpy()
        eq_rk = brg["eq_rate_km"].to_numpy()
        pop_eff = brg["iso_pop_eff"].to_numpy()

        tmp = pd.DataFrame(
            {
                "iso3": brg["iso3"].to_numpy(),
                "base_w": brg["base_pd_w"].to_numpy(),
                "med_w": (1.0 - np.exp(-(m_med * rf_rk + eq_rk) * W_EFF_KM)) * pop_eff,
                "lo_w": (1.0 - np.exp(-(m_lo * rf_rk + eq_rk) * W_EFF_KM)) * pop_eff,
                "hi_w": (1.0 - np.exp(-(m_hi * rf_rk + eq_rk) * W_EFF_KM)) * pop_eff,
                "b10_w": (1.0 - np.exp(-(m_b10 * rf_rk + eq_rk) * W_EFF_KM)) * pop_eff,
                "b22_w": (1.0 - np.exp(-(m_b22 * rf_rk + eq_rk) * W_EFF_KM)) * pop_eff,
            }
        )
        g_iso = tmp.groupby("iso3", as_index=False).sum()
        for col, rcol in [
            ("med_w", "iso_ratio_med"),
            ("lo_w", "iso_ratio_low"),
            ("hi_w", "iso_ratio_high"),
            ("b10_w", "iso_ratio_b10"),
            ("b22_w", "iso_ratio_b22"),
        ]:
            g_iso[rcol] = np.where(g_iso["base_w"] > 0, g_iso[col] / g_iso["base_w"], np.nan)

        t_m = topo_cty[
            [
                "iso3",
                "exp_iso_pop_500k_dual",
                "exp_iso_pop_hub_dual",
                "exp_iso_person_days_500k_dual",
                "exp_iso_person_days_hub_dual",
                "clearance_days",
            ]
        ].merge(g_iso[["iso3", "iso_ratio_med", "iso_ratio_low", "iso_ratio_high", "iso_ratio_b10", "iso_ratio_b22"]], on="iso3", how="left")

        dual_ratio_map = (sub_c["dual_val_km_fut_med"] / sub_c["dual_val_km"].replace(0, np.nan)).to_dict()
        dual_lo_map = (sub_c["dual_val_km_fut_low"] / sub_c["dual_val_km"].replace(0, np.nan)).to_dict()
        dual_hi_map = (sub_c["dual_val_km_fut_high"] / sub_c["dual_val_km"].replace(0, np.nan)).to_dict()
        dual_b10_map = (sub_c["dual_val_km_fut_b10"] / sub_c["dual_val_km"].replace(0, np.nan)).to_dict()
        dual_b22_map = (sub_c["dual_val_km_fut_b22"] / sub_c["dual_val_km"].replace(0, np.nan)).to_dict()

        t_m["iso_ratio_med"] = t_m["iso_ratio_med"].fillna(t_m["iso3"].map(dual_ratio_map)).fillna(1.0)
        t_m["iso_ratio_low"] = t_m["iso_ratio_low"].fillna(t_m["iso3"].map(dual_lo_map)).fillna(1.0)
        t_m["iso_ratio_high"] = t_m["iso_ratio_high"].fillna(t_m["iso3"].map(dual_hi_map)).fillna(1.0)
        t_m["iso_ratio_b10"] = t_m["iso_ratio_b10"].fillna(t_m["iso3"].map(dual_b10_map)).fillna(1.0)
        t_m["iso_ratio_b22"] = t_m["iso_ratio_b22"].fillna(t_m["iso3"].map(dual_b22_map)).fillna(1.0)

        t_m["scenario"] = sc_key
        t_m["fut_iso_pop_500k_med"] = t_m["exp_iso_pop_500k_dual"] * t_m["iso_ratio_med"]
        t_m["fut_iso_pop_500k_low"] = t_m["exp_iso_pop_500k_dual"] * t_m["iso_ratio_low"]
        t_m["fut_iso_pop_500k_high"] = t_m["exp_iso_pop_500k_dual"] * t_m["iso_ratio_high"]
        t_m["fut_iso_pop_500k_b10"] = t_m["exp_iso_pop_500k_dual"] * t_m["iso_ratio_b10"]
        t_m["fut_iso_pop_500k_b22"] = t_m["exp_iso_pop_500k_dual"] * t_m["iso_ratio_b22"]
        t_m["add_iso_pop_500k_med"] = t_m["fut_iso_pop_500k_med"] - t_m["exp_iso_pop_500k_dual"]

        t_m["fut_iso_pop_hub_med"] = t_m["exp_iso_pop_hub_dual"] * t_m["iso_ratio_med"]
        t_m["add_iso_pop_hub_med"] = t_m["fut_iso_pop_hub_med"] - t_m["exp_iso_pop_hub_dual"]

        t_m["fut_iso_pd_500k_med"] = t_m["exp_iso_person_days_500k_dual"] * t_m["iso_ratio_med"]
        t_m["fut_iso_pd_500k_low"] = t_m["exp_iso_person_days_500k_dual"] * t_m["iso_ratio_low"]
        t_m["fut_iso_pd_500k_high"] = t_m["exp_iso_person_days_500k_dual"] * t_m["iso_ratio_high"]
        t_m["fut_iso_pd_500k_b10"] = t_m["exp_iso_person_days_500k_dual"] * t_m["iso_ratio_b10"]
        t_m["fut_iso_pd_500k_b22"] = t_m["exp_iso_person_days_500k_dual"] * t_m["iso_ratio_b22"]
        t_m["add_iso_pd_500k_med"] = t_m["fut_iso_pd_500k_med"] - t_m["exp_iso_person_days_500k_dual"]

        t_m["fut_iso_pd_hub_med"] = t_m["exp_iso_person_days_hub_dual"] * t_m["iso_ratio_med"]
        t_m["add_iso_pd_hub_med"] = t_m["fut_iso_pd_hub_med"] - t_m["exp_iso_person_days_hub_dual"]
        iso_prop_rows.append(t_m)

    df_iso_prop = pd.concat(iso_prop_rows, ignore_index=True)

    df_cty_sc = df_cty_sc.merge(
        df_iso_prop.drop(columns=["clearance_days"]),
        on=["iso3", "scenario"],
        how="left",
    )
    df_cty_sc.to_csv(args.out_dir / "future_country_scenarios.csv", index=False)

    ar6_rows = []
    for sc_key, sc in SCENARIOS.items():
        sub_c = df_cty_sc[df_cty_sc["scenario"] == sc_key]
        m = ar6_w.merge(sub_c, on="iso3", how="inner")
        for col in [
            "total_road_km",
            "rf_val_km",
            "eq_val_km",
            "dual_val_km",
            "rf_val_km_fut_med",
            "dual_val_km_fut_med",
            "dual_val_km_fut_low",
            "dual_val_km_fut_high",
            "exp_iso_pop_500k_dual",
            "fut_iso_pop_500k_med",
            "add_iso_pop_500k_med",
            "exp_iso_person_days_500k_dual",
            "fut_iso_pd_500k_med",
            "add_iso_pd_500k_med",
        ]:
            m[col] = m[col].fillna(0.0) * m["w_norm"]
        g = m.groupby("ar6", as_index=False)[
            [
                "total_road_km",
                "rf_val_km",
                "eq_val_km",
                "dual_val_km",
                "rf_val_km_fut_med",
                "dual_val_km_fut_med",
                "dual_val_km_fut_low",
                "dual_val_km_fut_high",
                "exp_iso_pop_500k_dual",
                "fut_iso_pop_500k_med",
                "add_iso_pop_500k_med",
                "exp_iso_person_days_500k_dual",
                "fut_iso_pd_500k_med",
                "add_iso_pd_500k_med",
            ]
        ].sum()
        g = g.merge(ar6_meta, on="ar6", how="left")
        g = g.merge(
            ar6_mult_df[ar6_mult_df["scenario"] == sc_key][
                ["ar6", "rx1day_mult_med", "rf_mult_med_b15", "rf_mult_low_b15", "rf_mult_high_b15"]
            ],
            on="ar6",
            how="left",
        )
        g["scenario"] = sc_key
        g["ssp"] = sc["ssp"]
        g["year"] = sc["year"]
        g["dual_escalation_pct_med"] = np.where(
            g["dual_val_km"] > 0,
            100.0 * (g["dual_val_km_fut_med"] - g["dual_val_km"]) / g["dual_val_km"],
            0.0,
        )
        g["eq_tectonic_share_base_pct"] = np.where(
            g["dual_val_km"] > 0, 100.0 * g["eq_val_km"] / g["dual_val_km"], 0.0
        )
        ar6_rows.append(g)

    df_ar6_sc = pd.concat(ar6_rows, ignore_index=True)
    df_ar6_sc.to_csv(args.out_dir / "future_ar6_scenarios.csv", index=False)

    casc_wide = casc_cty.merge(cty_ls[["iso3", "total_road_km", "rf_val_km", "eq_val_km"]], on="iso3", how="left")
    casc_wide["income_group"] = casc_wide["iso3"].map(ig_map).fillna("Unclassified")
    casc_wide = casc_wide.merge(cryo_cty, on="iso3", how="left").merge(hmtn_cty, on="iso3", how="left")
    casc_wide["cryo_gt55N_ls_material_km"] = casc_wide["cryo_gt55N_ls_material_km"].fillna(0.0)
    casc_wide["hmtn_25N_45N_ls_material_km"] = casc_wide["hmtn_25N_45N_ls_material_km"].fillna(0.0)
    casc_wide["ls_wf_expected_indep_km"] = np.where(
        casc_wide["total_road_km"] > 0,
        (casc_wide["km_ls"] * casc_wide["km_wf"]) / casc_wide["total_road_km"],
        0.0,
    )
    casc_wide["ls_wf_enrichment"] = np.where(
        casc_wide["ls_wf_expected_indep_km"] > 0,
        casc_wide["km_ls_wf"] / casc_wide["ls_wf_expected_indep_km"],
        np.nan,
    )
    casc_wide.to_csv(args.out_dir / "cascades_pyro_cryo.csv", index=False)

    sc_summary = {}
    for sc_key, sc in SCENARIOS.items():
        sub = df_cty_sc[df_cty_sc["scenario"] == sc_key]
        rf_base = float(sub["rf_val_km"].sum())
        eq_base = float(sub["eq_val_km"].sum())
        du_base = rf_base + eq_base
        rf_fut = float(sub["rf_val_km_fut_med"].sum())
        du_fut = float(sub["dual_val_km_fut_med"].sum())
        du_lo = float(sub["dual_val_km_fut_low"].sum())
        du_hi = float(sub["dual_val_km_fut_high"].sum())
        du_b10 = float(sub["dual_val_km_fut_b10"].sum())
        du_b22 = float(sub["dual_val_km_fut_b22"].sum())

        iso_base = float(sub["exp_iso_pop_500k_dual"].fillna(0).sum())
        iso_fut = float(sub["fut_iso_pop_500k_med"].fillna(0).sum())
        iso_lo = float(sub["fut_iso_pop_500k_low"].fillna(0).sum())
        iso_hi = float(sub["fut_iso_pop_500k_high"].fillna(0).sum())
        iso_b10 = float(sub["fut_iso_pop_500k_b10"].fillna(0).sum())
        iso_b22 = float(sub["fut_iso_pop_500k_b22"].fillna(0).sum())

        pd_base = float(sub["exp_iso_person_days_500k_dual"].fillna(0).sum())
        pd_fut = float(sub["fut_iso_pd_500k_med"].fillna(0).sum())
        pd_lo = float(sub["fut_iso_pd_500k_low"].fillna(0).sum())
        pd_hi = float(sub["fut_iso_pd_500k_high"].fillna(0).sum())
        pd_b10 = float(sub["fut_iso_pd_500k_b10"].fillna(0).sum())
        pd_b22 = float(sub["fut_iso_pd_500k_b22"].fillna(0).sum())

        sc_summary[sc_key] = {
            "ssp": sc["ssp"],
            "year": sc["year"],
            "gwl_c": sc["gwl_c"],
            "dt_above_1980_2018_c": sc["dt_c"],
            "rf_val_km_base": rf_base,
            "eq_val_km_fixed": eq_base,
            "dual_val_km_base": du_base,
            "rf_val_km_future_med": rf_fut,
            "dual_val_km_future_med": du_fut,
            "rf_escalation_pct_med": 100.0 * (rf_fut - rf_base) / max(rf_base, 1e-9),
            "dual_escalation_pct_med": 100.0 * (du_fut - du_base) / max(du_base, 1e-9),
            "dual_escalation_pct_gcm_iqr": [
                100.0 * (du_lo - du_base) / max(du_base, 1e-9),
                100.0 * (du_hi - du_base) / max(du_base, 1e-9),
            ],
            "dual_escalation_pct_beta_1p0_to_2p2": [
                100.0 * (du_b10 - du_base) / max(du_base, 1e-9),
                100.0 * (du_b22 - du_base) / max(du_base, 1e-9),
            ],
            "base_iso_pop_500k": iso_base,
            "future_iso_pop_500k_med": iso_fut,
            "add_iso_pop_500k_med": iso_fut - iso_base,
            "add_iso_pop_500k_gcm_iqr": [iso_lo - iso_base, iso_hi - iso_base],
            "add_iso_pop_500k_beta_range": [iso_b10 - iso_base, iso_b22 - iso_base],
            "iso_pop_escalation_pct_med": 100.0 * (iso_fut - iso_base) / max(iso_base, 1e-9),
            "base_iso_person_days_500k": pd_base,
            "future_iso_person_days_500k_med": pd_fut,
            "add_iso_person_days_500k_med": pd_fut - pd_base,
            "add_iso_person_days_500k_gcm_iqr": [pd_lo - pd_base, pd_hi - pd_base],
            "add_iso_person_days_500k_beta_range": [pd_b10 - pd_base, pd_b22 - pd_base],
            "iso_pd_escalation_pct_med": 100.0 * (pd_fut - pd_base) / max(pd_base, 1e-9),
        }

    mat_casc = casc_wide[casc_wide["level"] == "material"].sort_values("km_ls_wf", ascending=False)
    top_pyro = mat_casc.head(15)[
        ["iso3", "income_group", "km_ls", "km_wf", "km_ls_wf", "km_ls_wf_dr", "km_ls_ht", "ls_wf_enrichment"]
    ].to_dict(orient="records")

    summary = {
        "seed": SEED,
        "n_countries": int(cty_ls["iso3"].nunique()),
        "n_ar6_regions": int(df_ar6_sc["ar6"].nunique()),
        "baseline_gwl_c": BASE_GWL_C,
        "beta_central": BETA_CENTRAL,
        "beta_sensitivity": [BETA_LOW, BETA_HIGH],
        "global_baseline_decomposition": {
            "total_road_km": float(cty_ls["total_road_km"].sum()),
            "rf_val_km": float(cty_ls["rf_val_km"].sum()),
            "eq_val_km": float(cty_ls["eq_val_km"].sum()),
            "dual_val_km": float(cty_ls["dual_val_km"].sum()),
            "rf_share_pct": 100.0 * float(cty_ls["rf_val_km"].sum()) / max(float(cty_ls["dual_val_km"].sum()), 1e-9),
            "eq_share_pct": 100.0 * float(cty_ls["eq_val_km"].sum()) / max(float(cty_ls["dual_val_km"].sum()), 1e-9),
        },
        "scenarios": sc_summary,
        "pyro_and_heat_cascades_global": casc_glob.to_dict(orient="records"),
        "latitude_belts_cascades": casc_belt.to_dict(orient="records"),
        "latitude_belts_b7_exposed_km": belt_ls.reset_index().to_dict(orient="records"),
        "latitude_belts_b7_val_km": belt_val.reset_index().to_dict(orient="records"),
        "top_15_pyro_geomorphic_countries_material": top_pyro,
        "top_10_ar6_regions_ssp585_2080": (
            df_ar6_sc[df_ar6_sc["scenario"] == "ssp585_2080"]
            .sort_values("dual_val_km_fut_med", ascending=False)
            .head(10)[
                [
                    "ar6",
                    "ar6_name",
                    "dual_val_km",
                    "dual_val_km_fut_med",
                    "dual_escalation_pct_med",
                    "eq_tectonic_share_base_pct",
                    "add_iso_pd_500k_med",
                ]
            ]
            .to_dict(orient="records")
        ),
        "runtime_sec": round(time.time() - t0, 2),
    }

    with open(args.out_dir / "future_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    s245_80 = sc_summary["ssp245_2080"]
    s585_80 = sc_summary["ssp585_2080"]
    mat_row = casc_glob[casc_glob["level"] == "material"].iloc[0]
    log(
        f"DONE Phase 3b/4 in {summary['runtime_sec']:.1f}s | "
        f"SSP2-4.5 2080 dual +{s245_80['dual_escalation_pct_med']:.1f}% (add PD +{s245_80['add_iso_person_days_500k_med']:,.0f}) | "
        f"SSP5-8.5 2080 dual +{s585_80['dual_escalation_pct_med']:.1f}% (add PD +{s585_80['add_iso_person_days_500k_med']:,.0f}) | "
        f"LSxWF material={mat_row['km_ls_wf']:,.0f} km (enrichment={mat_row['ls_wf_enrichment']:.2f}x)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
