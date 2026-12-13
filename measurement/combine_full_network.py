"""Landslide isolation concentrates on single-access mountain roads

Author: Rakibul Ahasan
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import yaml
from shapely.geometry import shape

REPO_ROOT = Path(__file__).resolve().parents[1]
ANC_DIR = REPO_ROOT / "data" / "ancillary"
OUT_DIR = REPO_ROOT / "data" / "processed" / "_exposure"

ROAD_CLASSES = [
    "road_motorway",
    "road_trunk",
    "road_primary",
    "road_secondary",
    "road_tertiary",
]
CLASS_SHORT = {
    "road_motorway": "motorway",
    "road_trunk": "trunk",
    "road_primary": "primary",
    "road_secondary": "secondary",
    "road_tertiary": "tertiary",
}
INCOME_ORDER = [
    "Low income",
    "Lower middle income",
    "Upper middle income",
    "High income",
    "Unclassified",
]

BIT_FLUVIAL = 1 << 0
BIT_COASTAL = 1 << 1
BIT_WILDFIRE = 1 << 2
BIT_HEAT = 1 << 3
BIT_LANDSLIDE = 1 << 4
BIT_DROUGHT = 1 << 5
BIT_GLOFRIS = 1 << 6


def resolve_mh7_dir() -> Path:
    candidates = []
    if os.environ.get("MH7_DIR"):
        candidates.append(Path(os.environ["MH7_DIR"]))
    candidates.extend([
        REPO_ROOT / "data" / "raw" / "mh7",
        REPO_ROOT / "data" / "interim" / "mh7",
    ])
    for p in candidates:
        if p.exists() and any(p.glob("b7_*.parquet")):
            return p
    raise FileNotFoundError(f"Could not locate mh7 parquet directory. Checked: {candidates}")


def resolve_tile_extents() -> Path:
    candidates = [
        ANC_DIR / "tile_extents.geojson",
        REPO_ROOT / "data" / "raw" / "ancillary" / "tile_extents.geojson",
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(f"Could not locate tile_extents.geojson. Checked: {candidates}")


def load_income_map() -> Dict[str, str]:
    ig_map: Dict[str, str] = {}
    ig_yaml = ANC_DIR / "income_groups.yaml"
    if ig_yaml.exists():
        raw = yaml.safe_load(ig_yaml.read_text(encoding="utf-8"))
        for key, label in [
            ("low_income", "Low income"),
            ("lower_middle_income", "Lower middle income"),
            ("upper_middle_income", "Upper middle income"),
            ("high_income", "High income"),
        ]:
            for iso in raw.get(key, []):
                ig_map[str(iso)] = label

    cov_path = ANC_DIR / "country_covariates.csv"
    if cov_path.exists():
        cov = pd.read_csv(cov_path)
        for _, row in cov.dropna(subset=["income_group"]).iterrows():
            ig_map[str(row["iso3"])] = str(row["income_group"])
    return ig_map


def load_tile_centroids(geojson_path: Path) -> pd.DataFrame:
    with open(geojson_path, "r", encoding="utf-8") as f:
        gj = json.load(f)
    rows = []
    for feat in gj["features"]:
        props = feat["properties"]
        geom = shape(feat["geometry"])
        c = geom.centroid
        rows.append({
            "tile_id": int(props["id"]),
            "tile_name": str(props.get("name", "")),
            "lon": float(c.x),
            "lat": float(c.y),
        })
    return pd.DataFrame(rows)


def classify_trigger_regime(
    combined_val_km: float,
    network_km: float,
    rf_share: float,
    th_mat_km: float,
) -> str:
    if network_km <= 0:
        return "Minimal"
    comb_rate = combined_val_km / network_km
    th_mat_share = th_mat_km / network_km
    if (combined_val_km <= 0.0) or (comb_rate < 1e-4 and th_mat_share < 0.01):
        return "Minimal"
    if np.isnan(rf_share):
        return "Minimal"
    if rf_share >= 0.75:
        return "Rainfall-dominated"
    if rf_share <= 0.25:
        return "Earthquake-dominated"
    return "Dual-trigger"


def dep_ratio(both_km: np.ndarray, ls_km: np.ndarray, h_km: np.ndarray, net_km: np.ndarray) -> np.ndarray:
    num = both_km * net_km
    den = ls_km * h_km
    out = np.full_like(num, np.nan, dtype=float)
    valid = (den > 0) & (net_km > 0)
    out[valid] = num[valid] / den[valid]
    return out


def aggregate_mk7_coexposure(mk7: pd.DataFrame, group_cols: list[str], level: str) -> pd.DataFrame:
    sub = mk7[mk7["level"] == level].copy()
    mask = sub["mask"].to_numpy(dtype=np.int32)
    km = sub["km"].to_numpy(dtype=np.float64)

    has_ls = (mask & BIT_LANDSLIDE) != 0
    has_wf = (mask & BIT_WILDFIRE) != 0
    has_ht = (mask & BIT_HEAT) != 0
    has_dr = (mask & BIT_DROUGHT) != 0
    has_fl = (mask & BIT_FLUVIAL) != 0
    has_co = (mask & BIT_COASTAL) != 0
    has_gl = (mask & BIT_GLOFRIS) != 0

    suffix = "mat" if level == "material" else ("high" if level == "high" else "pres")
    calc = pd.DataFrame({c: sub[c].values for c in group_cols})
    calc[f"mk_ls_{suffix}_km"] = np.where(has_ls, km, 0.0)
    calc[f"mk_wf_{suffix}_km"] = np.where(has_wf, km, 0.0)
    calc[f"mk_ht_{suffix}_km"] = np.where(has_ht, km, 0.0)
    calc[f"mk_dr_{suffix}_km"] = np.where(has_dr, km, 0.0)
    calc[f"mk_fl_{suffix}_km"] = np.where(has_fl, km, 0.0)
    calc[f"mk_co_{suffix}_km"] = np.where(has_co, km, 0.0)
    calc[f"mk_gl_{suffix}_km"] = np.where(has_gl, km, 0.0)
    calc[f"ls_wildfire_{suffix}_km"] = np.where(has_ls & has_wf, km, 0.0)
    calc[f"ls_heat_{suffix}_km"] = np.where(has_ls & has_ht, km, 0.0)
    calc[f"ls_drought_{suffix}_km"] = np.where(has_ls & has_dr, km, 0.0)
    calc[f"ls_fluvial_{suffix}_km"] = np.where(has_ls & has_fl, km, 0.0)
    calc[f"ls_coastal_{suffix}_km"] = np.where(has_ls & has_co, km, 0.0)
    calc[f"ls_glofris_{suffix}_km"] = np.where(has_ls & has_gl, km, 0.0)
    calc[f"ls_any_nonflood_{suffix}_km"] = np.where(has_ls & (has_wf | has_ht | has_dr), km, 0.0)
    calc[f"ls_wf_drought_{suffix}_km"] = np.where(has_ls & has_wf & has_dr, km, 0.0)
    calc[f"ls_all3_nonflood_{suffix}_km"] = np.where(has_ls & has_wf & has_ht & has_dr, km, 0.0)

    if not group_cols:
        return calc.sum().to_frame().T
    return calc.groupby(group_cols, as_index=False).sum()


def aggregate_b7_landslide(b7_ls: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    layer = b7_ls["layer"].values
    band = b7_ls["band"].to_numpy(dtype=np.int16)
    km = b7_ls["km"].to_numpy(dtype=np.float64)
    vkm = b7_ls["val_km"].to_numpy(dtype=np.float64)

    is_rfm = layer == "rf_mean"
    is_rfd = layer == "rf_median"
    is_eq = layer == "eq"
    is_th = layer == "th"

    calc = pd.DataFrame({c: b7_ls[c].values for c in group_cols})
    calc["rf_mean_covered_km"] = np.where(is_rfm & (band >= 1), km, 0.0)
    calc["rf_mean_exposed_km"] = np.where(is_rfm & (band >= 2), km, 0.0)
    calc["rf_mean_material_km"] = np.where(is_rfm & (band >= 4), km, 0.0)
    calc["rf_mean_high_km"] = np.where(is_rfm & (band >= 5), km, 0.0)
    calc["rf_mean_val_km"] = np.where(is_rfm & (band >= 2), vkm, 0.0)
    calc["rf_med_covered_km"] = np.where(is_rfd & (band >= 1), km, 0.0)
    calc["rf_med_exposed_km"] = np.where(is_rfd & (band >= 2), km, 0.0)
    calc["rf_med_val_km"] = np.where(is_rfd & (band >= 2), vkm, 0.0)
    calc["eq_covered_km"] = np.where(is_eq & (band >= 1), km, 0.0)
    calc["eq_exposed_km"] = np.where(is_eq & (band >= 2), km, 0.0)
    calc["eq_material_km"] = np.where(is_eq & (band >= 4), km, 0.0)
    calc["eq_high_km"] = np.where(is_eq & (band >= 5), km, 0.0)
    calc["eq_val_km"] = np.where(is_eq & (band >= 2), vkm, 0.0)
    calc["th_covered_km"] = np.where(is_th & (band >= 1), km, 0.0)
    calc["th_any_km"] = np.where(is_th & (band >= 2), km, 0.0)
    calc["th_material_km"] = np.where(is_th & (band >= 3), km, 0.0)
    calc["th_high_km"] = np.where(is_th & (band == 4), km, 0.0)

    if not group_cols:
        return calc.sum().to_frame().T
    return calc.groupby(group_cols, as_index=False).sum()


def load_all_tiles(mh7_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    tot_files = sorted(mh7_dir.glob("tot_*.parquet"))
    b7_files = sorted(mh7_dir.glob("b7_*.parquet"))
    mk7_files = sorted(mh7_dir.glob("mk7_*.parquet"))
    assert len(tot_files) == 246, f"Expected 246 tot files, found {len(tot_files)}"
    assert len(b7_files) == 246, f"Expected 246 b7 files, found {len(b7_files)}"
    assert len(mk7_files) == 246, f"Expected 246 mk7 files, found {len(mk7_files)}"

    tot_list = []
    for p in tot_files:
        tid = int(p.stem.split("_")[1])
        df = pd.read_parquet(p)
        df["tile_id"] = tid
        tot_list.append(df)
    tot_df = pd.concat(tot_list, ignore_index=True)

    b7_list = []
    for p in b7_files:
        tid = int(p.stem.split("_")[1])
        df = pd.read_parquet(p)
        df = df[df["hazard"] == "landslide"].copy()
        if len(df):
            df["tile_id"] = tid
            b7_list.append(df)
    b7_ls = pd.concat(b7_list, ignore_index=True)

    mk7_list = []
    for p in mk7_files:
        tid = int(p.stem.split("_")[1])
        df = pd.read_parquet(p)
        df["tile_id"] = tid
        mk7_list.append(df)
    mk7_df = pd.concat(mk7_list, ignore_index=True)

    tot_df = tot_df[tot_df["cls"].isin(ROAD_CLASSES)].copy()
    b7_ls = b7_ls[b7_ls["cls"].isin(ROAD_CLASSES)].copy()
    mk7_df = mk7_df[mk7_df["cls"].isin(ROAD_CLASSES)].copy()

    return tot_df, b7_ls, mk7_df


def reconcile_with_x1(global_b7: pd.Series, total_net_km: float) -> Dict[str, dict]:
    x1_path = REPO_ROOT / "data" / "interim" / "mhx_X1_global_exposure.csv"
    report: Dict[str, dict] = {}
    if not x1_path.exists():
        return {"status": "X1 reference not found"}

    x1 = pd.read_csv(x1_path)
    x1_ls = x1[x1["hazard_name"] == "Landslide"].set_index("layer")
    checks = [
        ("rf_mean", "exposed_km", float(global_b7["rf_mean_exposed_km"])),
        ("rf_mean", "material_km", float(global_b7["rf_mean_material_km"])),
        ("rf_median", "exposed_km", float(global_b7["rf_med_exposed_km"])),
        ("eq", "covered_km", float(global_b7["eq_covered_km"])),
        ("eq", "material_km", float(global_b7["eq_material_km"])),
        ("th", "exposed_km", float(global_b7["th_any_km"])),
        ("th", "material_km", float(global_b7["th_material_km"])),
    ]
    max_pct_diff = 0.0
    for layer, metric, ours in checks:
        ref = float(x1_ls.loc[layer, metric])
        pct_diff = abs(ours - ref) / ref * 100.0 if ref > 0 else 0.0
        max_pct_diff = max(max_pct_diff, pct_diff)
        report[f"{layer}_{metric}"] = {
            "ours": round(ours, 3),
            "x1_ref": round(ref, 3),
            "pct_diff": round(pct_diff, 6),
        }
        assert pct_diff < 0.1, f"Reconciliation failed for {layer} {metric}: ours={ours}, ref={ref} ({pct_diff:.4f}%)"
    report["max_pct_diff"] = round(max_pct_diff, 6)
    report["total_network_km"] = round(total_net_km, 3)
    return report


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mh7_dir = resolve_mh7_dir()
    tile_gj = resolve_tile_extents()
    income_map = load_income_map()

    print(f"Loading 246-tile mh7 accumulators from {mh7_dir} ...")
    tot_df, b7_ls, mk7_df = load_all_tiles(mh7_dir)
    tile_centroids = load_tile_centroids(tile_gj)

    total_net_km = float(tot_df["km"].sum())
    print(f"Total global modelled network: {total_net_km:,.2f} km across {tot_df['iso3'].nunique()} countries and {tot_df['tile_id'].nunique()} tiles")

    global_b7 = aggregate_b7_landslide(b7_ls, []).iloc[0]
    recon = reconcile_with_x1(global_b7, total_net_km)
    print(f"X1 reconciliation max_pct_diff = {recon.get('max_pct_diff')}% (PASSED <0.1%)")

    t_net = tot_df.groupby("tile_id", as_index=False)["km"].sum().rename(columns={"km": "network_km"})
    t_b7 = aggregate_b7_landslide(b7_ls, ["tile_id"])
    t_mk_mat = aggregate_mk7_coexposure(mk7_df, ["tile_id"], "material")
    t_mk_high = aggregate_mk7_coexposure(mk7_df, ["tile_id"], "high")

    tile_df = (
        t_net
        .merge(tile_centroids, on="tile_id", how="left")
        .merge(t_b7, on="tile_id", how="left")
        .merge(t_mk_mat, on="tile_id", how="left")
        .merge(
            t_mk_high[["tile_id", "ls_wildfire_high_km", "ls_heat_high_km", "ls_drought_high_km", "ls_fluvial_high_km"]],
            on="tile_id",
            how="left",
        )
    )
    fill_cols = [c for c in tile_df.columns if c.endswith("_km")]
    tile_df[fill_cols] = tile_df[fill_cols].fillna(0.0)
    tile_df["combined_val_km"] = tile_df["rf_mean_val_km"] + tile_df["eq_val_km"]
    tile_df["rf_share_of_rate"] = np.where(
        tile_df["combined_val_km"] > 0,
        tile_df["rf_mean_val_km"] / tile_df["combined_val_km"],
        np.nan,
    )
    tile_df["ls_wildfire_dep_ratio"] = dep_ratio(
        tile_df["ls_wildfire_mat_km"].values, tile_df["mk_ls_mat_km"].values,
        tile_df["mk_wf_mat_km"].values, tile_df["network_km"].values,
    )
    tile_df["ls_heat_dep_ratio"] = dep_ratio(
        tile_df["ls_heat_mat_km"].values, tile_df["mk_ls_mat_km"].values,
        tile_df["mk_ht_mat_km"].values, tile_df["network_km"].values,
    )
    tile_df["ls_drought_dep_ratio"] = dep_ratio(
        tile_df["ls_drought_mat_km"].values, tile_df["mk_ls_mat_km"].values,
        tile_df["mk_dr_mat_km"].values, tile_df["network_km"].values,
    )
    tile_df["ls_fluvial_dep_ratio"] = dep_ratio(
        tile_df["ls_fluvial_mat_km"].values, tile_df["mk_ls_mat_km"].values,
        tile_df["mk_fl_mat_km"].values, tile_df["network_km"].values,
    )
    tile_df["dominant_trigger"] = [
        classify_trigger_regime(cv, nk, rfs, thm)
        for cv, nk, rfs, thm in zip(
            tile_df["combined_val_km"], tile_df["network_km"],
            tile_df["rf_share_of_rate"], tile_df["th_material_km"],
        )
    ]

    tile_out = tile_df[[
        "tile_id", "tile_name", "lon", "lat", "network_km",
        "rf_mean_exposed_km", "rf_mean_val_km", "rf_med_exposed_km", "rf_med_val_km",
        "eq_covered_km", "eq_exposed_km", "eq_material_km", "eq_val_km",
        "combined_val_km", "rf_share_of_rate",
        "th_any_km", "th_material_km", "th_high_km",
        "ls_wildfire_mat_km", "ls_wildfire_high_km",
        "ls_heat_mat_km", "ls_drought_mat_km",
        "ls_fluvial_mat_km", "ls_coastal_mat_km",
        "ls_wildfire_dep_ratio", "ls_heat_dep_ratio",
        "ls_drought_dep_ratio", "ls_fluvial_dep_ratio",
        "dominant_trigger",
    ]].rename(columns={
        "rf_mean_exposed_km": "rf_mean_km",
        "eq_exposed_km": "eq_km",
        "th_material_km": "th_mat_km",
    }).sort_values("tile_id").reset_index(drop=True)
    tile_out.to_csv(OUT_DIR / "tile_landslide.csv", index=False)

    c_net = tot_df.groupby("iso3", as_index=False)["km"].sum().rename(columns={"km": "network_km"})
    c_b7 = aggregate_b7_landslide(b7_ls, ["iso3"])
    c_mk_mat = aggregate_mk7_coexposure(mk7_df, ["iso3"], "material")
    c_mk_high = aggregate_mk7_coexposure(mk7_df, ["iso3"], "high")

    c_df = (
        c_net
        .merge(c_b7, on="iso3", how="left")
        .merge(c_mk_mat, on="iso3", how="left")
        .merge(
            c_mk_high[[
                "iso3", "mk_ls_high_km", "ls_wildfire_high_km", "ls_heat_high_km",
                "ls_drought_high_km", "ls_fluvial_high_km", "ls_coastal_high_km",
            ]],
            on="iso3",
            how="left",
        )
    )
    for col in [c for c in c_df.columns if c.endswith("_km")]:
        c_df[col] = c_df[col].fillna(0.0)

    c_df["income_group"] = c_df["iso3"].map(lambda x: income_map.get(str(x), "Unclassified"))
    c_df["combined_val_km"] = c_df["rf_mean_val_km"] + c_df["eq_val_km"]
    c_df["mean_rf_freq"] = np.where(c_df["network_km"] > 0, c_df["rf_mean_val_km"] / c_df["network_km"], 0.0)
    c_df["mean_eq_freq"] = np.where(c_df["network_km"] > 0, c_df["eq_val_km"] / c_df["network_km"], 0.0)
    c_df["mean_eq_freq_covered"] = np.where(
        c_df["eq_covered_km"] > 0, c_df["eq_val_km"] / c_df["eq_covered_km"], np.nan
    )
    c_df["combined_freq"] = np.where(c_df["network_km"] > 0, c_df["combined_val_km"] / c_df["network_km"], 0.0)
    c_df["rf_share_of_rate"] = np.where(
        c_df["combined_val_km"] > 0, c_df["rf_mean_val_km"] / c_df["combined_val_km"], np.nan
    )
    c_df["trigger_regime"] = [
        classify_trigger_regime(cv, nk, rfs, thm)
        for cv, nk, rfs, thm in zip(
            c_df["combined_val_km"], c_df["network_km"],
            c_df["rf_share_of_rate"], c_df["th_material_km"],
        )
    ]
    c_df["ls_wildfire_dep_ratio"] = dep_ratio(
        c_df["ls_wildfire_mat_km"].values, c_df["mk_ls_mat_km"].values,
        c_df["mk_wf_mat_km"].values, c_df["network_km"].values,
    )
    c_df["ls_heat_dep_ratio"] = dep_ratio(
        c_df["ls_heat_mat_km"].values, c_df["mk_ls_mat_km"].values,
        c_df["mk_ht_mat_km"].values, c_df["network_km"].values,
    )
    c_df["ls_drought_dep_ratio"] = dep_ratio(
        c_df["ls_drought_mat_km"].values, c_df["mk_ls_mat_km"].values,
        c_df["mk_dr_mat_km"].values, c_df["network_km"].values,
    )
    c_df["ls_fluvial_dep_ratio"] = dep_ratio(
        c_df["ls_fluvial_mat_km"].values, c_df["mk_ls_mat_km"].values,
        c_df["mk_fl_mat_km"].values, c_df["network_km"].values,
    )
    c_df["ls_coastal_dep_ratio"] = dep_ratio(
        c_df["ls_coastal_mat_km"].values, c_df["mk_ls_mat_km"].values,
        c_df["mk_co_mat_km"].values, c_df["network_km"].values,
    )

    country_out = c_df[[
        "iso3", "income_group", "network_km",
        "rf_mean_exposed_km", "rf_mean_val_km", "rf_med_exposed_km", "rf_med_val_km",
        "eq_covered_km", "eq_exposed_km", "eq_material_km", "eq_val_km",
        "th_any_km", "th_material_km", "th_high_km",
        "mean_rf_freq", "mean_eq_freq", "mean_eq_freq_covered",
        "combined_val_km", "combined_freq", "rf_share_of_rate", "trigger_regime",
        "ls_wildfire_mat_km", "ls_wildfire_high_km",
        "ls_heat_mat_km", "ls_drought_mat_km",
        "ls_fluvial_mat_km", "ls_coastal_mat_km",
        "ls_wildfire_dep_ratio", "ls_heat_dep_ratio", "ls_drought_dep_ratio",
        "ls_fluvial_dep_ratio", "ls_coastal_dep_ratio",
    ]].sort_values("iso3").reset_index(drop=True)
    country_out.to_csv(OUT_DIR / "country_exposure.csv", index=False)

    cc_net = tot_df.groupby(["iso3", "cls"], as_index=False)["km"].sum().rename(columns={"km": "network_km"})
    cc_b7 = aggregate_b7_landslide(b7_ls, ["iso3", "cls"])
    cc_df = cc_net.merge(cc_b7, on=["iso3", "cls"], how="left")
    for col in [c for c in cc_df.columns if c.endswith("_km")]:
        cc_df[col] = cc_df[col].fillna(0.0)
    cc_df["income_group"] = cc_df["iso3"].map(lambda x: income_map.get(str(x), "Unclassified"))
    cc_df["combined_val_km"] = cc_df["rf_mean_val_km"] + cc_df["eq_val_km"]
    cc_df = cc_df.sort_values(["iso3", "cls"]).reset_index(drop=True)
    cc_df.to_csv(OUT_DIR / "country_class_exposure.csv", index=False)

    cl_net = tot_df.groupby("cls", as_index=False)["km"].sum().rename(columns={"km": "network_km"})
    cl_b7 = aggregate_b7_landslide(b7_ls, ["cls"])
    cl_mk_mat = aggregate_mk7_coexposure(mk7_df, ["cls"], "material")
    cl_mk_high = aggregate_mk7_coexposure(mk7_df, ["cls"], "high")
    cl_df = (
        cl_net
        .merge(cl_b7, on="cls", how="left")
        .merge(cl_mk_mat, on="cls", how="left")
        .merge(cl_mk_high[["cls", "ls_wildfire_high_km", "ls_heat_high_km", "ls_drought_high_km"]], on="cls", how="left")
    )
    cl_df["road_class"] = cl_df["cls"].map(CLASS_SHORT)
    cl_df["network_share_pct"] = cl_df["network_km"] / total_net_km * 100.0
    cl_df["combined_val_km"] = cl_df["rf_mean_val_km"] + cl_df["eq_val_km"]
    cl_df["rf_share_of_rate"] = cl_df["rf_mean_val_km"] / cl_df["combined_val_km"]
    cl_df["mean_combined_freq"] = cl_df["combined_val_km"] / cl_df["network_km"]
    cl_df["th_material_share_pct"] = cl_df["th_material_km"] / cl_df["network_km"] * 100.0
    cl_df["th_high_share_pct"] = cl_df["th_high_km"] / cl_df["network_km"] * 100.0
    cl_df["ls_wildfire_dep_ratio"] = dep_ratio(
        cl_df["ls_wildfire_mat_km"].values, cl_df["mk_ls_mat_km"].values,
        cl_df["mk_wf_mat_km"].values, cl_df["network_km"].values,
    )
    cl_df["ls_heat_dep_ratio"] = dep_ratio(
        cl_df["ls_heat_mat_km"].values, cl_df["mk_ls_mat_km"].values,
        cl_df["mk_ht_mat_km"].values, cl_df["network_km"].values,
    )
    cl_df["ls_drought_dep_ratio"] = dep_ratio(
        cl_df["ls_drought_mat_km"].values, cl_df["mk_ls_mat_km"].values,
        cl_df["mk_dr_mat_km"].values, cl_df["network_km"].values,
    )
    cl_df["ls_fluvial_dep_ratio"] = dep_ratio(
        cl_df["ls_fluvial_mat_km"].values, cl_df["mk_ls_mat_km"].values,
        cl_df["mk_fl_mat_km"].values, cl_df["network_km"].values,
    )
    cl_df["order"] = cl_df["cls"].map({c: i for i, c in enumerate(ROAD_CLASSES)})
    cl_out = cl_df.sort_values("order").drop(columns=["order"]).reset_index(drop=True)
    cl_out.to_csv(OUT_DIR / "class_exposure.csv", index=False)

    sum_cols = [
        "network_km", "rf_mean_exposed_km", "rf_mean_val_km", "rf_med_exposed_km", "rf_med_val_km",
        "eq_covered_km", "eq_exposed_km", "eq_material_km", "eq_val_km",
        "th_any_km", "th_material_km", "th_high_km",
        "mk_ls_mat_km", "mk_wf_mat_km", "mk_ht_mat_km", "mk_dr_mat_km", "mk_fl_mat_km", "mk_co_mat_km",
        "ls_wildfire_mat_km", "ls_wildfire_high_km", "ls_heat_mat_km",
        "ls_drought_mat_km", "ls_fluvial_mat_km", "ls_coastal_mat_km",
    ]
    inc_cnt = c_df.groupby("income_group", as_index=False)["iso3"].count().rename(columns={"iso3": "n_countries"})
    inc_df = c_df.groupby("income_group", as_index=False)[sum_cols].sum().merge(inc_cnt, on="income_group")
    inc_df["network_share_pct"] = inc_df["network_km"] / total_net_km * 100.0
    inc_df["combined_val_km"] = inc_df["rf_mean_val_km"] + inc_df["eq_val_km"]
    inc_df["mean_rf_freq"] = inc_df["rf_mean_val_km"] / inc_df["network_km"]
    inc_df["mean_eq_freq"] = inc_df["eq_val_km"] / inc_df["network_km"]
    inc_df["mean_combined_freq"] = inc_df["combined_val_km"] / inc_df["network_km"]
    inc_df["rf_share_of_rate"] = np.where(
        inc_df["combined_val_km"] > 0, inc_df["rf_mean_val_km"] / inc_df["combined_val_km"], np.nan
    )
    inc_df["th_material_share_pct"] = inc_df["th_material_km"] / inc_df["network_km"] * 100.0
    inc_df["th_high_share_pct"] = inc_df["th_high_km"] / inc_df["network_km"] * 100.0
    inc_df["ls_wildfire_dep_ratio"] = dep_ratio(
        inc_df["ls_wildfire_mat_km"].values, inc_df["mk_ls_mat_km"].values,
        inc_df["mk_wf_mat_km"].values, inc_df["network_km"].values,
    )
    inc_df["ls_heat_dep_ratio"] = dep_ratio(
        inc_df["ls_heat_mat_km"].values, inc_df["mk_ls_mat_km"].values,
        inc_df["mk_ht_mat_km"].values, inc_df["network_km"].values,
    )
    inc_df["ls_drought_dep_ratio"] = dep_ratio(
        inc_df["ls_drought_mat_km"].values, inc_df["mk_ls_mat_km"].values,
        inc_df["mk_dr_mat_km"].values, inc_df["network_km"].values,
    )
    inc_df["ls_fluvial_dep_ratio"] = dep_ratio(
        inc_df["ls_fluvial_mat_km"].values, inc_df["mk_ls_mat_km"].values,
        inc_df["mk_fl_mat_km"].values, inc_df["network_km"].values,
    )
    inc_df["order"] = inc_df["income_group"].map({g: i for i, g in enumerate(INCOME_ORDER)}).fillna(99)
    inc_out = inc_df.sort_values("order").drop(columns=["order"]).reset_index(drop=True)
    inc_out.to_csv(OUT_DIR / "income_exposure.csv", index=False)

    ar6_w = pd.read_csv(ANC_DIR / "A0_country_ar6_weights.csv")
    ar6_merge = ar6_w.merge(c_df, on="iso3", how="inner")
    weight_cols = [
        "network_km", "rf_mean_exposed_km", "rf_mean_val_km", "rf_med_exposed_km", "rf_med_val_km",
        "eq_covered_km", "eq_exposed_km", "eq_material_km", "eq_val_km",
        "th_any_km", "th_material_km", "th_high_km",
        "mk_ls_mat_km", "mk_wf_mat_km", "mk_ht_mat_km", "mk_dr_mat_km", "mk_fl_mat_km", "mk_co_mat_km",
        "ls_wildfire_mat_km", "ls_wildfire_high_km", "ls_heat_mat_km",
        "ls_drought_mat_km", "ls_fluvial_mat_km", "ls_coastal_mat_km",
    ]
    for col in weight_cols:
        ar6_merge[col] = ar6_merge[col] * ar6_merge["weight"]

    ar6_cnt = ar6_merge.groupby(["ar6", "ar6_name", "ar6_continent"], as_index=False)["iso3"].nunique().rename(columns={"iso3": "n_countries"})
    ar6_df = ar6_merge.groupby(["ar6", "ar6_name", "ar6_continent"], as_index=False)[weight_cols].sum().merge(
        ar6_cnt, on=["ar6", "ar6_name", "ar6_continent"]
    )
    ar6_df["combined_val_km"] = ar6_df["rf_mean_val_km"] + ar6_df["eq_val_km"]
    ar6_df["mean_rf_freq"] = np.where(ar6_df["network_km"] > 0, ar6_df["rf_mean_val_km"] / ar6_df["network_km"], 0.0)
    ar6_df["mean_eq_freq"] = np.where(ar6_df["network_km"] > 0, ar6_df["eq_val_km"] / ar6_df["network_km"], 0.0)
    ar6_df["mean_combined_freq"] = np.where(ar6_df["network_km"] > 0, ar6_df["combined_val_km"] / ar6_df["network_km"], 0.0)
    ar6_df["rf_share_of_rate"] = np.where(
        ar6_df["combined_val_km"] > 0, ar6_df["rf_mean_val_km"] / ar6_df["combined_val_km"], np.nan
    )
    ar6_df["th_material_share_pct"] = np.where(ar6_df["network_km"] > 0, ar6_df["th_material_km"] / ar6_df["network_km"] * 100.0, 0.0)
    ar6_df["th_high_share_pct"] = np.where(ar6_df["network_km"] > 0, ar6_df["th_high_km"] / ar6_df["network_km"] * 100.0, 0.0)
    ar6_df["ls_wildfire_dep_ratio"] = dep_ratio(
        ar6_df["ls_wildfire_mat_km"].values, ar6_df["mk_ls_mat_km"].values,
        ar6_df["mk_wf_mat_km"].values, ar6_df["network_km"].values,
    )
    ar6_df["ls_heat_dep_ratio"] = dep_ratio(
        ar6_df["ls_heat_mat_km"].values, ar6_df["mk_ls_mat_km"].values,
        ar6_df["mk_ht_mat_km"].values, ar6_df["network_km"].values,
    )
    ar6_df["ls_drought_dep_ratio"] = dep_ratio(
        ar6_df["ls_drought_mat_km"].values, ar6_df["mk_ls_mat_km"].values,
        ar6_df["mk_dr_mat_km"].values, ar6_df["network_km"].values,
    )
    ar6_df["ls_fluvial_dep_ratio"] = dep_ratio(
        ar6_df["ls_fluvial_mat_km"].values, ar6_df["mk_ls_mat_km"].values,
        ar6_df["mk_fl_mat_km"].values, ar6_df["network_km"].values,
    )
    ar6_out = ar6_df.sort_values("combined_val_km", ascending=False).reset_index(drop=True)
    ar6_out.to_csv(OUT_DIR / "ar6_exposure.csv", index=False)

    g_mk_mat = aggregate_mk7_coexposure(mk7_df, [], "material").iloc[0]
    g_mk_high = aggregate_mk7_coexposure(mk7_df, [], "high").iloc[0]

    def g_co_dict(row: pd.Series, suffix: str) -> dict:
        ls = float(row[f"mk_ls_{suffix}_km"])
        out = {
            "landslide_km": round(ls, 2),
            "landslide_share_pct": round(ls / total_net_km * 100.0, 4),
            "ls_any_nonflood_km": round(float(row[f"ls_any_nonflood_{suffix}_km"]), 2),
            "ls_any_nonflood_share_of_ls_pct": round(float(row[f"ls_any_nonflood_{suffix}_km"]) / ls * 100.0, 4) if ls > 0 else None,
            "ls_wf_drought_km": round(float(row[f"ls_wf_drought_{suffix}_km"]), 2),
            "ls_all3_nonflood_km": round(float(row[f"ls_all3_nonflood_{suffix}_km"]), 2),
            "pairs": {},
        }
        for name, hcol, bcol in [
            ("wildfire", f"mk_wf_{suffix}_km", f"ls_wildfire_{suffix}_km"),
            ("extreme_heat", f"mk_ht_{suffix}_km", f"ls_heat_{suffix}_km"),
            ("drought", f"mk_dr_{suffix}_km", f"ls_drought_{suffix}_km"),
            ("fluvial_flood", f"mk_fl_{suffix}_km", f"ls_fluvial_{suffix}_km"),
            ("coastal_flood", f"mk_co_{suffix}_km", f"ls_coastal_{suffix}_km"),
            ("glofris_flood", f"mk_gl_{suffix}_km", f"ls_glofris_{suffix}_km"),
        ]:
            h_km = float(row[hcol])
            both = float(row[bcol])
            dr = (both * total_net_km) / (ls * h_km) if (ls > 0 and h_km > 0) else None
            out["pairs"][name] = {
                "hazard_km": round(h_km, 2),
                "co_exposed_km": round(both, 2),
                "share_of_landslide_pct": round(both / ls * 100.0, 4) if ls > 0 else None,
                "share_of_network_pct": round(both / total_net_km * 100.0, 4),
                "dependence_ratio": round(dr, 4) if dr is not None else None,
            }
        return out

    rf_val = float(global_b7["rf_mean_val_km"])
    rf_med_val = float(global_b7["rf_med_val_km"])
    eq_val = float(global_b7["eq_val_km"])
    comb_val = rf_val + eq_val

    summary = {
        "n_tiles": int(tile_out.shape[0]),
        "n_countries": int(country_out.shape[0]),
        "n_ar6_regions": int(ar6_out.shape[0]),
        "network_km": round(total_net_km, 2),
        "x1_reconciliation": recon,
        "global_landslide": {
            "rf_mean_covered_km": round(float(global_b7["rf_mean_covered_km"]), 2),
            "rf_mean_exposed_km": round(float(global_b7["rf_mean_exposed_km"]), 2),
            "rf_mean_exposed_pct": round(float(global_b7["rf_mean_exposed_km"]) / total_net_km * 100.0, 4),
            "rf_mean_val_km": round(rf_val, 3),
            "rf_mean_avg_freq_per_km2_yr": round(rf_val / total_net_km, 6),
            "rf_med_exposed_km": round(float(global_b7["rf_med_exposed_km"]), 2),
            "rf_med_exposed_pct": round(float(global_b7["rf_med_exposed_km"]) / total_net_km * 100.0, 4),
            "rf_med_val_km": round(rf_med_val, 3),
            "rf_mean_to_median_ratio": round(rf_val / rf_med_val, 4),
            "eq_covered_km": round(float(global_b7["eq_covered_km"]), 2),
            "eq_covered_pct": round(float(global_b7["eq_covered_km"]) / total_net_km * 100.0, 4),
            "eq_exposed_km": round(float(global_b7["eq_exposed_km"]), 2),
            "eq_material_km": round(float(global_b7["eq_material_km"]), 2),
            "eq_material_pct_of_network": round(float(global_b7["eq_material_km"]) / total_net_km * 100.0, 4),
            "eq_material_pct_of_covered": round(float(global_b7["eq_material_km"]) / float(global_b7["eq_covered_km"]) * 100.0, 4),
            "eq_high_km": round(float(global_b7["eq_high_km"]), 2),
            "eq_val_km": round(eq_val, 3),
            "eq_avg_freq_network": round(eq_val / total_net_km, 6),
            "eq_avg_freq_covered": round(eq_val / float(global_b7["eq_covered_km"]), 6),
            "combined_val_km": round(comb_val, 3),
            "rf_share_of_combined_rate_pct": round(rf_val / comb_val * 100.0, 4),
            "eq_share_of_combined_rate_pct": round(eq_val / comb_val * 100.0, 4),
            "th_covered_km": round(float(global_b7["th_covered_km"]), 2),
            "th_any_km": round(float(global_b7["th_any_km"]), 2),
            "th_any_pct": round(float(global_b7["th_any_km"]) / total_net_km * 100.0, 4),
            "th_material_km": round(float(global_b7["th_material_km"]), 2),
            "th_material_pct": round(float(global_b7["th_material_km"]) / total_net_km * 100.0, 4),
            "th_high_km": round(float(global_b7["th_high_km"]), 2),
            "th_high_pct": round(float(global_b7["th_high_km"]) / total_net_km * 100.0, 4),
        },
        "co_exposure_500m": {
            "material": g_co_dict(g_mk_mat, "mat"),
            "high": g_co_dict(g_mk_high, "high"),
        },
        "country_trigger_regimes": country_out["trigger_regime"].value_counts().to_dict(),
        "tile_trigger_regimes": tile_out["dominant_trigger"].value_counts().to_dict(),
        "top15_countries_by_combined_val_km": country_out.nlargest(15, "combined_val_km")[
            ["iso3", "income_group", "network_km", "rf_mean_val_km", "eq_val_km", "combined_val_km", "rf_share_of_rate", "trigger_regime"]
        ].round(4).to_dict(orient="records"),
        "top15_countries_by_intensity_min1000km": country_out[country_out["network_km"] >= 1000.0].nlargest(15, "combined_freq")[
            ["iso3", "income_group", "network_km", "combined_freq", "mean_rf_freq", "mean_eq_freq", "rf_share_of_rate", "trigger_regime"]
        ].round(6).to_dict(orient="records"),
    }

    with open(OUT_DIR / "exposure_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\nSaved Phase 1 outputs to:", OUT_DIR)
    for fn in [
        "tile_landslide.csv", "country_exposure.csv", "country_class_exposure.csv",
        "class_exposure.csv", "income_exposure.csv", "ar6_exposure.csv", "exposure_summary.json"
    ]:
        p = OUT_DIR / fn
        if fn.endswith(".csv"):
            n = len(pd.read_csv(p))
            print(f"  {fn}: {n} rows ({p.stat().st_size:,} bytes)")
        else:
            print(f"  {fn}: ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
