"""Landslide isolation concentrates on single-access mountain roads

Author: Rakibul Ahasan
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", type=Path, default=REPO / "data" / "figures" / "tables")
    ap.add_argument("--out", type=Path, default=REPO / "data" / "figures" / "tables" / "headline_values.csv")
    args = ap.parse_args()

    T = args.tables
    road_classes, strategic = T / "_road_classes", T / "_topology_strategic"
    lad = pd.read_csv(road_classes / "isolation_scenario_ladder.csv").set_index("scenario")
    by_cty = pd.read_csv(T / "_topology" / "country_topology_isolation.csv")
    allc = pd.read_csv(road_classes / "all_class_redundancy_by_country.csv").set_index("iso3")
    hr_t = pd.read_csv(road_classes / "all_class_single_access_hazard_ratio.csv").set_index("network")
    tot = pd.read_csv(road_classes / "all_class_totals.csv").set_index("quantity")["value"]
    exc = pd.read_csv(road_classes / "all_class_exposure_by_class.csv").set_index("cls")
    seg = pd.read_csv(road_classes / "link_pass_segment_hazard_stats.csv").set_index("layer")
    bld = pd.read_csv(T / "_buildings" / "building_exposure_by_country.csv").set_index("iso3")
    road = pd.read_csv(T / "_validation" / "independent_validation_road_test.csv")
    mapt = pd.read_csv(T / "_validation" / "independent_validation_map_test.csv")
    res = json.loads((T / "results.json").read_text())
    link = json.loads((strategic / "topology_summary.json").read_text())
    reg = pd.read_csv(T / "_future" / "future_ar6_scenarios.csv")
    reg = reg[reg["scenario"] == "ssp585_2080"].set_index("ar6")

    N: list[dict] = []

    def n(key: str, value, source: str) -> float:
        N.append({"key": key, "value": value, "source": source})
        return value

    S, F, L, K, O = (
        "link_level_sourced_constants",
        "five_class_roads_sourced_constants",
        "plus_local_roads_sourced_constants",
        "plus_service_and_tracks_sourced_constants",
        "link_level_original_constants",
    )
    src_l = "isolation_scenario_ladder.csv"
    s_res = n("strategic_residents", lad.loc[S, "isolated_residents_per_year"], f"{src_l}: {S}, isolated_residents_per_year")
    s_rf = n("strategic_residents_rainfall", lad.loc[S, "isolated_residents_rainfall"], f"{src_l}: {S}")
    s_eq = n("strategic_residents_earthquake", lad.loc[S, "isolated_residents_earthquake"], f"{src_l}: {S}")
    s_pd = n("strategic_person_days", lad.loc[S, "isolated_person_days"], f"{src_l}: {S}")
    s_an = n("strategic_single_link_person_days", lad.loc[S, "person_days_single_link_analytic"], f"{src_l}: {S}")
    f_res = n("five_class_residents", lad.loc[F, "isolated_residents_per_year"], f"{src_l}: {F}")
    f_lo = n("five_class_residents_width_low", lad.loc[F, "isolated_residents_width_low"], f"{src_l}: {F}")
    f_hi = n("five_class_residents_width_high", lad.loc[F, "isolated_residents_width_high"], f"{src_l}: {F}")
    f_pd = n("five_class_person_days", lad.loc[F, "isolated_person_days"], f"{src_l}: {F}")
    f_pdl = n("five_class_person_days_low", lad.loc[F, "person_days_low"], f"{src_l}: {F}")
    f_pdh = n("five_class_person_days_high", lad.loc[F, "person_days_high"], f"{src_l}: {F}")
    f_an = n("five_class_single_link_person_days", lad.loc[F, "person_days_single_link_analytic"], f"{src_l}: {F}")
    f_10 = n("five_class_residents_10yr", lad.loc[F, "isolated_10yr_cluster"], f"{src_l}: {F}")
    f_50 = n("five_class_residents_50yr", lad.loc[F, "isolated_50yr_cluster"], f"{src_l}: {F}")
    l_res = n("plus_local_residents", lad.loc[L, "isolated_residents_per_year"], f"{src_l}: {L}")
    k_res = n("plus_tracks_residents", lad.loc[K, "isolated_residents_per_year"], f"{src_l}: {K}")
    o_res = n("original_constants_residents", lad.loc[O, "isolated_residents_per_year"], f"{src_l}: {O}")
    o_pd = n("original_constants_person_days", lad.loc[O, "isolated_person_days"], f"{src_l}: {O}")
    drop_res = n("reduction_residents_pct", 100 * (1 - f_res / s_res), "derived from the two rows above")
    drop_an = n("reduction_single_link_pct", 100 * (1 - f_an / s_an), "derived")
    ratio_sf = n("strategic_over_five_class", s_res / f_res, "derived")
    sh = {g: n(f"person_day_share_{g}", lad.loc[F, f"pd_share_{g}"], f"{src_l}: {F}") for g in ["high_income", "upper_middle_income", "lower_middle_income", "low_income"]}
    lmic = n("person_day_share_low_and_middle", sh["upper_middle_income"] + sh["lower_middle_income"] + sh["low_income"], "derived")
    hi_pd = n("high_income_person_days", by_cty.loc[by_cty["income_group"] == "High income", "exp_iso_person_days_500k_dual"].sum(), "country_topology_isolation.csv (central)")
    top = by_cty.nlargest(8, "exp_iso_person_days_500k_dual").set_index("iso3")["exp_iso_person_days_500k_dual"]
    for iso, v in top.items():
        n(f"person_days_{iso}", v, "country_topology_isolation.csv (central)")
    cty_all = pd.read_csv(road_classes / "isolation_scenarios_by_country.csv", header=[0, 1], index_col=0)
    phl_s = n("PHL_strategic_person_days", cty_all.loc["PHL", (S, "exp_iso_person_days_500k_dual")], "isolation_scenarios_by_country.csv")
    tjk_k = n("TJK_tracks_person_days", cty_all.loc["TJK", (K, "exp_iso_person_days_500k_dual")], "isolation_scenarios_by_country.csv")

    src_a = "all_class_totals.csv"
    tiers = ["strategic", "plus_secondary_tertiary", "plus_local", "plus_service_track"]
    n_full = n("countries_all_classes", int(tot["countries_all_classes"]), src_a)
    n_five = n("countries_five_classes_only", int(tot["countries_five_classes_only"]), src_a)
    segs_five = n("segments_five_classes", tot["segments_five_classes"], src_a)
    segs_full = n("segments_all_class_countries", tot["segments_all_class_countries"], src_a)
    km_str = n("km_strategic", tot["km_strategic"], src_a)
    km_five = n("km_five_classes", tot["km_plus_secondary_tertiary"], src_a)
    km_all = n("km_all_classes", tot["km_plus_service_track_all_class_countries"], src_a)
    sa0 = n("single_access_share_strategic", tot["single_access_km_share_strategic_pct"], src_a)
    sa1 = n("single_access_share_five_classes", tot["single_access_km_share_plus_secondary_tertiary_pct"], src_a)
    saf = [n(f"single_access_share_{t}_all_class_countries", tot[f"single_access_km_share_{t}_all_class_countries_pct"], src_a) for t in tiers]
    sa_drop = n("single_access_length_reduction_pct", 100 * (1 - sa1 / sa0), "derived")
    resolved = n("resolved_km_pct", tot["resolved_km_pct"], src_a)
    src_c = "all_class_redundancy_by_country.csv"
    bgd = [n(f"BGD_single_access_share_{t}", 100 * allc.loc["BGD", f"single_access_km_share_{t}"], src_c) for t in tiers[:3]]
    afg = [n(f"AFG_single_access_share_{t}", 100 * allc.loc["AFG", f"single_access_km_share_{t}"], src_c) for t in tiers[:3]]
    src_h = "all_class_single_access_hazard_ratio.csv"
    hr = [n(f"hazard_ratio_{t}", hr_t.loc[t, "ratio"], src_h) for t in tiers]
    hr_med = [n(f"hazard_ratio_country_median_{t}", hr_t.loc[t, "country_median_ratio"], src_h) for t in tiers]
    hr_n = [n(f"hazard_ratio_countries_above_one_{t}", int(hr_t.loc[t, "countries_ratio_above_one"]), src_h) for t in tiers]
    hr_tot = [n(f"hazard_ratio_countries_with_ratio_{t}", int(hr_t.loc[t, "countries_with_ratio"]), src_h) for t in tiers]
    src_e = "all_class_exposure_by_class.csv"
    sa_km_all = n("all_class_single_access_km", exc["single_access_km"].sum(), src_e)
    sa_km_haz = n("all_class_single_access_km_rf_nonzero", exc["single_access_km_rf_nonzero"].sum(), src_e)
    sa_pct_all = n("all_class_single_access_pct", 100 * sa_km_all / exc["km"].sum(), src_e)
    cls_sa = {c: n(f"single_access_pct_{c}", exc.loc[c, "single_access_pct_of_km"], src_e) for c in ["trunk", "primary", "tertiary", "residential", "unclassified", "track"]}
    tert_km = n("tertiary_km", exc.loc["tertiary", "km"], src_e)
    tert_haz = n("tertiary_pct_rf_nonzero", exc.loc["tertiary", "pct_km_rf_nonzero"], src_e)
    local_km = n("residential_unclassified_km", exc.loc[["residential", "unclassified"], "km"].sum(), src_e)
    local_haz = n("residential_unclassified_pct_rf_nonzero", 100 * exc.loc[["residential", "unclassified"], "km_rf_nonzero"].sum() / local_km, src_e)

    src_k = "link-level topology_summary.json"
    br_km = n("single_access_km", link["total_bridge_km"], src_k)
    br_share = n("single_access_share_pct", link["global_bridge_len_share_pct"], src_k)
    br_med = n("single_access_share_country_median_pct", link["median_country_bridge_len_share_pct"], src_k)
    g_ratio = n("hazard_ratio_global", link["global_bridge_hazard_ratio"], src_k)
    g_br = n("hazard_rate_single_access", link["global_bridge_hazard_rate"], src_k)
    g_nb = n("hazard_rate_meshed", link["global_non_bridge_hazard_rate"], src_k)
    g_med = n("hazard_ratio_country_median", link["median_country_bridge_hazard_ratio"], src_k)
    g_pct = n("hazard_ratio_pct_countries_above_one", link["pct_countries_bridge_hazard_gt_1"], src_k)
    zero_km = n("zero_rainfall_frequency_pct_km", seg.loc["lambda_rf_mean", "zero_link_pct_km"], "link_pass_segment_hazard_stats.csv")
    top1 = n("rainfall_hazard_share_top1pct_km", seg.loc["lambda_rf_mean", "hazard_share_top1pct_km"], "link_pass_segment_hazard_stats.csv")

    sad = json.loads((strategic / "adaptation_summary.json").read_text())
    s_links = n("strategic_only_isolating_links", sad["n_bridges_with_isolation_pd"], "adaptation_summary.json (strategic roads only)")
    s_ead = n("strategic_only_damage_rank_$10B_damage_pct", sad["checkpoints_ead_only"]["$10B"]["pct_global_ead_avoided"], "adaptation_summary.json (strategic roads only)")
    s_eadpd = n("strategic_only_damage_rank_$10B_isolation_pct", sad["checkpoints_ead_only"]["$10B"]["pct_global_pd_avoided"], "adaptation_summary.json (strategic roads only)")
    det = n("detour_p90_high_hazard", link["detour_contrast"]["high_landslide_q75_p90_detour_affected_top10pct"], "link-level topology_summary.json")
    fl_det = n("flood_median_detour", link["flood_vs_landslide_contrast"]["flood_rp100_median_detour_ratio"], "link-level topology_summary.json")
    rho = n("flood_landslide_spearman", link["flood_vs_landslide_contrast"]["spearman_rho_flood_vs_ls_annual_iso"], "link-level topology_summary.json")
    rho_p = n("flood_landslide_spearman_p", link["flood_vs_landslide_contrast"]["spearman_p_flood_vs_ls_annual_iso"], "link-level topology_summary.json")

    fs = res["future"]["scenarios"]
    fut = {}
    for sc in fs:
        for q in ["dual_escalation_pct_med", "rf_escalation_pct_med", "add_iso_person_days_500k_med", "add_iso_pop_500k_med"]:
            fut[(sc, q)] = n(f"{sc}_{q}", fs[sc][q], "results.json future")
    rng = pd.read_csv(T / "_future" / "future_ar6_scenarios.csv")
    rngs = {}
    for sc, g in rng.groupby("scenario"):
        rngs[(sc, "lo")] = n(f"{sc}_combined_low", 100 * (g["dual_val_km_fut_low"].sum() / g["dual_val_km"].sum() - 1), "future_ar6_scenarios.csv")
        rngs[(sc, "hi")] = n(f"{sc}_combined_high", 100 * (g["dual_val_km_fut_high"].sum() / g["dual_val_km"].sum() - 1), "future_ar6_scenarios.csv")
        rngs[(sc, "rf_lo")] = n(f"{sc}_rainfall_low", 100 * ((g["rf_val_km"] * g["rf_mult_low_b15"]).sum() / g["rf_val_km"].sum() - 1), "future_ar6_scenarios.csv")
        rngs[(sc, "rf_hi")] = n(f"{sc}_rainfall_high", 100 * ((g["rf_val_km"] * g["rf_mult_high_b15"]).sum() / g["rf_val_km"].sum() - 1), "future_ar6_scenarios.csv")
    v = reg[reg["dual_val_km"] > 0]
    r_eq = n("region_corr_escalation_earthquake_share", float(v["eq_tectonic_share_base_pct"].corr(v["dual_escalation_pct_med"])), "future_ar6_scenarios.csv")
    r_n = n("region_corr_n", len(v), "future_ar6_scenarios.csv")
    R = {a: (n(f"{a}_escalation", reg.loc[a, "dual_escalation_pct_med"], "future_ar6_scenarios.csv"), reg.loc[a, "eq_tectonic_share_base_pct"], reg.loc[a, "add_iso_pd_500k_med"]) for a in ["WAF", "CAF", "SAS", "SEA", "TIB", "EAS", "WCA", "MED"]}

    ad = res["adaptation"]
    mx = ad["checkpoints_mixed_optimal"]
    a_links = n("adaptation_isolating_links", ad["n_bridges_with_isolation_pd"], "results.json adaptation")
    a_cand = n("adaptation_candidate_links", ad["n_candidate_links"], "results.json adaptation")
    a_base = n("adaptation_baseline_person_days", ad["global_baseline_bridge_pd_500k"], "results.json adaptation")
    for b in ["$0.5B", "$1B"]:
        for q in ["n_links_treated", "bypass_share_of_treated_pct", "pct_global_pd_avoided"]:
            n(f"adaptation_{b}_{q}", mx[b][q], "results.json adaptation")
    a_p05 = n("adaptation_$1B_p05", mx["$1B"]["mc_pct_pd_p05"], "results.json adaptation")
    a_p95 = n("adaptation_$1B_p95", mx["$1B"]["mc_pct_pd_p95"], "results.json adaptation")
    a_stab = n("adaptation_$1B_stabilize_only", ad["checkpoints_stabilize_only"]["$1B"]["pct_global_pd_avoided"], "results.json adaptation")
    a_full = n("adaptation_full_treatment_usd", mx["$10B"]["spent_usd"], "results.json adaptation")
    a_ead = n("adaptation_ead_rank_$10B_damage_pct", ad["checkpoints_ead_only"]["$10B"]["pct_global_ead_avoided"], "results.json adaptation")
    a_eadpd = n("adaptation_ead_rank_$10B_isolation_pct", ad["checkpoints_ead_only"]["$10B"]["pct_global_pd_avoided"], "results.json adaptation")
    ig = ad["by_income_group_at_10B"]
    a_low = n("adaptation_person_days_per_usd_million_low_income", ig["Low income"]["pd_avoided_10b"] / (ig["Low income"]["spend_10b_usd"] / 1e6), "results.json adaptation")
    a_high = n("adaptation_person_days_per_usd_million_high_income", ig["High income"]["pd_avoided_10b"] / (ig["High income"]["spend_10b_usd"] / 1e6), "results.json adaptation")

    va = res["validation"]
    v_oof = n("isolation_out_of_fold_spearman", va["spatial_block_cv"]["topological_isolation_spatial_oof"]["spearman_rho"], "results.json validation")
    v_up = n("isolation_completeness_upside_pct", va["completeness_audit_188_countries"]["undermapping_upside_isolation_pct"], "results.json validation")

    b_tot = n("buildings_total", bld["n_buildings"].sum(), "building_exposure_by_country.csv")
    b_rf = n("buildings_rf_nonzero", bld["n_rf_nonzero"].sum(), "building_exposure_by_country.csv")
    b_th = n("buildings_medium_or_high", (bld["n_th_medium"] + bld["n_th_high"]).sum(), "building_exposure_by_country.csv")
    b_c = {c: n(f"buildings_pct_rf_nonzero_{c}", bld.loc[c, "pct_rf_nonzero"], "building_exposure_by_country.csv") for c in ["NPL", "MDG", "PHL", "BGD"]}

    def rt(dataset: str, country: str):
        r = road[road["dataset"].str.contains(dataset)].iloc[0]
        for q in ["n", "n_distinct_segments", "share_nonzero_link", "network_km_share_nonzero_link", "top_decile_share_link", "auc_link", "auc_ci_low_link", "auc_ci_high_link", "auc_dedup_link"]:
            n(f"road_test_{country}_{q}", r[q], "independent_validation_road_test.csv")
        return r

    def frac(x: float) -> float:
        return 100 * x if x <= 1.0 else x

    ita, usa, npl = rt("FraneItalia", "ITA"), rt("Alaska", "USA"), rt("BIPAD", "NPL")
    mp = mapt[mapt["dataset"].str.contains("COOLR")].set_index("country")["auc"]
    for c, x in mp.items():
        n(f"map_test_coolr_auc_{c}", x, "independent_validation_map_test.csv")

    src_q = "isolation_link_concentration.csv"
    conc = pd.read_csv(road_classes / "isolation_link_concentration.csv").set_index("scenario")
    c_n = {k: n(f"isolating_links_{k}", int(conc.loc[k, "isolating_links"]), src_q) for k in (S, F, L, K)}
    c_90 = {k: n(f"links_for_90pct_{k}", int(conc.loc[k, "links_for_90pct"]), src_q) for k in (S, F, L, K)}
    c_50 = n("links_for_50pct_five_classes", int(conc.loc[F, "links_for_50pct"]), src_q)
    c_km = n("isolating_link_km_five_classes", conc.loc[F, "isolating_link_km"], src_q)
    c_cty = n("countries_with_isolating_links_five_classes", int(conc.loc[F, "countries_with_isolating_links"]), src_q)
    c_pct = n("isolating_link_pct_of_strategic_km", 100 * c_km / link["total_routed_network_km"], "derived")
    centers = n("urban_centers_attached", int(lad.loc[F, "urban_centers"]), f"{src_l}: {F}")
    lk = pd.read_csv(road_classes / "isolation_links_by_scenario.csv")
    top6 = lk[lk["scenario"] == F].nlargest(c_50, "person_days")
    t_len = (n("top_links_length_km_min", top6["length_km"].min(), "isolation_links_by_scenario.csv"), n("top_links_length_km_max", top6["length_km"].max(), "isolation_links_by_scenario.csv"))
    t_p = (n("top_links_closure_probability_min", top6["p_closure"].min(), "isolation_links_by_scenario.csv"), n("top_links_closure_probability_max", top6["p_closure"].max(), "isolation_links_by_scenario.csv"))
    npl_s = n("NPL_strategic_person_days", cty_all.loc["NPL", (S, "exp_iso_person_days_500k_dual")], "isolation_scenarios_by_country.csv")
    npl_f = n("NPL_five_class_person_days", cty_all.loc["NPL", (F, "exp_iso_person_days_500k_dual")], "isolation_scenarios_by_country.csv")

    treat = pd.read_csv(T / "_adaptation_all_centers" / "treatment_by_country.csv")
    t_cty = n("countries_with_person_day_removed", int((treat["person_days_removed"] >= 1.0).sum()), "treatment_by_country.csv")
    sc_tab = pd.read_csv(T / "_topology_all_centers" / "strategic_hazard_ratio_and_detours.csv")
    hr_cty_n = n("countries_with_strategic_hazard_ratio", int(sc_tab["single_access_hazard_ratio"].replace([float("inf"), float("-inf")], float("nan")).notna().sum()), "strategic_hazard_ratio_and_detours.csv")

    pd.DataFrame(N).to_csv(args.out, index=False)
    print(len(N), "values written to", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
