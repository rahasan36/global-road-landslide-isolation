"""Landslide isolation concentrates on single-access mountain roads

Author: Rakibul Ahasan
"""
import argparse
import json
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]

SCENARIOS = ["ssp245_2050", "ssp585_2050", "ssp245_2080", "ssp585_2080"]
HAZARDS = [
    ("Drought, high class", "high", "drought"),
    ("Drought, material class", "material", "drought"),
    ("Wildfire, material class", "material", "wildfire"),
    ("Extreme heat, material class", "material", "extreme_heat"),
    ("River flood, material class", "material", "fluvial_flood"),
    ("Coastal flood, material class", "material", "coastal_flood"),
]
MODES = {"mixed_optimal": "mixed", "bypass_only": "bypass_only", "stabilize_only": "stabilization_only"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", type=Path, default=REPO / "data" / "processed")
    ap.add_argument("--strategic-processed", type=Path, default=REPO / "data" / "processed_strategic")
    ap.add_argument("--out", type=Path, default=REPO / "data" / "figures" / "tables")
    a = ap.parse_args()
    fut_dir, ada_dir = a.out / "_future_all_centers", a.out / "_adaptation_all_centers"
    fut_dir.mkdir(parents=True, exist_ok=True)
    ada_dir.mkdir(parents=True, exist_ok=True)
    res = json.loads((a.processed / "results.json").read_text())

    ce = pd.read_csv(a.processed / "_exposure" / "country_exposure.csv")
    fc = pd.read_csv(a.processed / "_future" / "future_country_scenarios.csv")
    f80 = fc[fc["scenario"] == "ssp585_2080"].merge(ce[["iso3", "combined_freq"]], on="iso3", how="left")
    f80["minimal_baseline"] = f80["combined_val_km"].isna() | (f80["combined_val_km"] < 15.0) | (f80["combined_freq"] < 7e-4)
    f80.rename(columns={"dual_escalation_pct_med": "rate_change_pct"})[
        ["iso3", "income_group", "rate_change_pct", "minimal_baseline"]].to_csv(fut_dir / "country_rate_change_ssp585_2080.csv", index=False)

    sc = res["future"]["scenarios"]
    pd.DataFrame([{
        "scenario": k, "ssp": sc[k]["ssp"], "year": sc[k]["year"],
        "rate_change_pct": sc[k]["dual_escalation_pct_med"],
        "added_person_days": sc[k]["add_iso_person_days_500k_med"],
        "added_person_days_p10": sc[k]["add_iso_person_days_500k_gcm_iqr"][0],
        "added_person_days_p90": sc[k]["add_iso_person_days_500k_gcm_iqr"][1],
    } for k in SCENARIOS]).to_csv(fut_dir / "added_isolation_by_scenario.csv", index=False)

    fa = pd.read_csv(a.processed / "_future" / "future_ar6_scenarios.csv")
    a80 = fa[(fa["scenario"] == "ssp585_2080") & (fa["dual_val_km"] > 0)]
    a80.rename(columns={"eq_tectonic_share_base_pct": "earthquake_share_pct", "dual_escalation_pct_med": "rate_change_pct",
                        "dual_val_km": "baseline_rate_km"})[
        ["ar6", "ar6_name", "earthquake_share_pct", "rate_change_pct", "baseline_rate_km"]].to_csv(fut_dir / "region_rate_change_ssp585_2080.csv", index=False)

    pairs = res["exposure"]["co_exposure_500m"]
    pd.DataFrame([{"hazard": lab, "overlap_ratio": pairs[lvl]["pairs"][key]["dependence_ratio"]} for lab, lvl, key in HAZARDS]).to_csv(
        fut_dir / "hazard_overlap_ratio.csv", index=False)

    curve = pd.read_csv(a.processed / "_topology" / "adaptation_frontier_curve.csv")
    keep = curve[curve["mode"].isin(MODES)].copy()
    keep["mode"] = keep["mode"].map(MODES)
    strategic = pd.read_csv(a.strategic_processed / "_topology" / "adaptation_frontier_curve.csv")
    strategic = strategic[strategic["mode"] == "ead_only"].copy()
    strategic["mode"] = "damage_ranked_strategic_roads"
    cols = {"budget_usd_bn": "budget_usd_bn", "spent_usd": "spent_usd", "n_links_bypass": "links_bypass", "n_links_stabilize": "links_stabilization",
            "pct_global_pd_avoided": "isolation_removed_pct", "pct_global_ead_avoided": "damage_avoided_pct",
            "mc_pct_pd_p05": "isolation_removed_pct_p05", "mc_pct_pd_p95": "isolation_removed_pct_p95"}
    pd.concat([keep, strategic], ignore_index=True)[["mode"] + list(cols)].rename(columns=cols).to_csv(ada_dir / "isolation_removed_by_budget.csv", index=False)

    by = pd.read_csv(a.processed / "_topology" / "adaptation_by_country.csv")
    by = by[(by["spend_10b_usd"] > 0) & (by["pd_avoided_10b"] > 0)]
    by.rename(columns={"spend_10b_usd": "spend_usd", "pd_avoided_10b": "person_days_removed", "n_bypass_10b": "links_treated"})[
        ["iso3", "income_group", "mountain_region", "links_treated", "spend_usd", "person_days_removed"]].to_csv(ada_dir / "treatment_by_country.csv", index=False)
    topo_dir = a.out / "_topology_all_centers"
    topo_dir.mkdir(parents=True, exist_ok=True)
    central = pd.read_csv(a.processed / "_topology" / "country_topology_isolation.csv")
    central.groupby("income_group")[["exp_iso_pop_500k_dual", "exp_iso_pop_500k_10yr", "exp_iso_pop_500k_50yr"]].sum().rename(columns={
        "exp_iso_pop_500k_dual": "annual", "exp_iso_pop_500k_10yr": "cluster_10yr", "exp_iso_pop_500k_50yr": "cluster_50yr"}).reset_index().to_csv(
        topo_dir / "cluster_isolation_by_income.csv", index=False)
    strat = pd.read_csv(a.strategic_processed / "_topology" / "country_topology_isolation.csv")
    flood = pd.read_csv(a.processed / "_validation" / "flood_detour_ref.csv")
    strat.merge(flood[["iso3", "median_detour_ratio"]].rename(columns={"median_detour_ratio": "flood_median_detour"}), on="iso3", how="left").rename(columns={
        "bridge_hazard_ratio": "single_access_hazard_ratio", "mean_dual_rate": "mean_landslide_rate",
        "median_detour_affected_top10pct": "landslide_median_detour", "p90_detour_affected_top10pct": "landslide_p90_detour"})[
        ["iso3", "income_group", "single_access_hazard_ratio", "mean_landslide_rate", "landslide_median_detour", "landslide_p90_detour",
         "flood_median_detour"]].to_csv(topo_dir / "strategic_hazard_ratio_and_detours.csv", index=False)
    print("tables written to", a.out)


if __name__ == "__main__":
    main()
