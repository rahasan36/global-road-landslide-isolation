"""Landslide isolation concentrates on single-access mountain roads

Author: Rakibul Ahasan
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as pads

REPO = Path(__file__).resolve().parents[1]
PROCESSED = REPO / "data" / "processed"

TIERS = ["strategic", "plus_secondary_tertiary", "plus_local", "plus_service_track"]
CLASS_ORDER = ["motorway", "trunk", "primary", "secondary", "tertiary", "residential", "unclassified", "living_street", "service", "track", "unknown"]
INCOME = ["High income", "Upper middle income", "Lower middle income", "Low income"]
COLS = {
    "exp_iso_pop_500k_dual": "isolated_residents_per_year",
    "exp_iso_pop_500k_rf": "isolated_residents_rainfall",
    "exp_iso_pop_500k_eq": "isolated_residents_earthquake",
    "exp_iso_person_days_500k_dual": "isolated_person_days",
    "exp_iso_person_days_500k_dual_low": "person_days_low",
    "exp_iso_person_days_500k_dual_high": "person_days_high",
    "bridge_single_cut_pd_500k": "person_days_single_link_analytic",
    "exp_iso_pop_hub_dual": "isolated_from_largest_center",
    "exp_iso_pop_500k_10yr": "isolated_10yr_cluster",
    "exp_iso_pop_500k_50yr": "isolated_50yr_cluster",
    "exp_iso_pop_500k_w25m": "isolated_residents_width_low",
    "exp_iso_pop_500k_w100m": "isolated_residents_width_high",
}
SCENARIOS = {
    "link_level_original_constants": "strategic_original_constants",
    "five_class_roads_original_constants": "five_classes_original_constants",
    "link_level_sourced_constants": "strategic",
    "five_class_roads_sourced_constants": "five_classes",
    "plus_local_roads_sourced_constants": "plus_local",
    "plus_service_and_tracks_sourced_constants": "plus_tracks",
}
FIGURE_SCENARIOS = ["strategic", "five_classes", "plus_local", "plus_tracks"]


def link_table(scenario: str, cand: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "scenario": scenario, "iso3": cand["iso3"], "income_group": cand["income_group"], "cls": cand["cls"],
        "lon": cand["lon"].round(4), "lat": cand["lat"].round(4), "length_km": cand["length_km"].round(3),
        "p_closure": cand["p_cut_dual"], "isolated_residents_if_closed": cand["isolated_pop_if_cut"].round(1),
        "clearance_days": cand["clearance_days"], "person_days": cand["expected_annual_isolated_person_days"],
    })


def concentration(cand: pd.DataFrame) -> dict:
    v = np.sort(cand["expected_annual_isolated_person_days"].to_numpy())[::-1]
    cum = np.cumsum(v) / v.sum()
    return {
        "isolating_links": len(v), "isolating_link_km": cand["length_km"].sum(),
        "countries_with_isolating_links": cand["iso3"].nunique(), "person_days_single_link": v.sum(),
        "links_for_50pct": int(np.searchsorted(cum, 0.5) + 1), "links_for_90pct": int(np.searchsorted(cum, 0.9) + 1),
        "share_top10_links_pct": 100 * cum[min(9, len(cum) - 1)], "share_top25_links_pct": 100 * cum[min(24, len(cum) - 1)],
    }


def all_class_tables(all_class_dir: Path, segment_hazard: Path, out: Path) -> None:
    parts = [pd.read_csv(all_class_dir / "all_class_redundancy_by_country.csv")]
    if "max_tier" not in parts[0].columns:
        parts[0]["max_tier"] = 3
    parts += [pd.read_csv(f) for f in sorted(glob.glob(str(all_class_dir / "per_country" / "summary_*.csv")))]
    s = pd.concat(parts, ignore_index=True).drop_duplicates("iso3", keep="last")
    s.to_csv(out / "all_class_redundancy_by_country.csv", index=False)
    full = s[s["max_tier"] == 3]
    w = s["old_strategic_km"] * (1 - s["old_km_unresolved_share"])
    tot = {
        "countries": len(s),
        "countries_all_classes": len(full),
        "countries_five_classes_only": int((s["max_tier"] < 3).sum()),
        "segments": int(s["segments_in_country"].sum()),
        "old_strategic_km": s["old_strategic_km"].sum(),
        "old_strategic_km_all_class_countries": full["old_strategic_km"].sum(),
        "resolved_km_pct": 100 * w.sum() / s["old_strategic_km"].sum(),
        "segments_five_classes": float(s["segments_plus_secondary_tertiary"].sum()),
        "segments_all_class_countries": float(full["segments_plus_service_track"].sum()),
        "km_strategic_all_class_countries": full["km_strategic"].sum(),
        "km_plus_secondary_tertiary_all_class_countries": full["km_plus_secondary_tertiary"].sum(),
        "km_strategic": s["km_strategic"].sum(),
        "km_plus_secondary_tertiary": s["km_plus_secondary_tertiary"].sum(),
        "km_plus_local_all_class_countries": full["km_plus_local"].sum(),
        "km_plus_service_track_all_class_countries": full["km_plus_service_track"].sum(),
    }
    wf = w[full.index]
    for k, t in enumerate(TIERS):
        if k <= 1:
            tot[f"single_access_km_share_{t}_pct"] = 100 * (s[f"single_access_km_share_{t}"] * w).sum() / w.sum()
        tot[f"single_access_km_share_{t}_all_class_countries_pct"] = 100 * (full[f"single_access_km_share_{t}"] * wf).sum() / wf.sum()
    pd.Series(tot).rename("value").rename_axis("quantity").reset_index().to_csv(out / "all_class_totals.csv", index=False)

    ex = pd.concat([pd.read_csv(f) for f in glob.glob(str(all_class_dir / "all_class_exposure_by_class_*.csv"))], ignore_index=True)
    if "max_tier" not in ex.columns:
        ex["max_tier"] = 3
    ex["max_tier"] = ex["max_tier"].fillna(3)
    ex = ex[ex["iso3"].isin(full["iso3"])]
    g = ex.drop(columns=["iso3", "max_tier"]).groupby("cls").sum(numeric_only=True).reindex(CLASS_ORDER)
    g["pct_km_rf_nonzero"] = 100 * g["km_rf_nonzero"] / g["km"]
    g["single_access_pct_of_km"] = 100 * g["single_access_km"] / g["km"]
    g["mean_rf_all"] = g["rf_rate_km"] / g["km"]
    g["mean_rf_single_access"] = g["single_access_rf_rate_km"] / g["single_access_km"]
    g.reset_index().to_csv(out / "all_class_exposure_by_class.csv", index=False)
    ex.to_csv(out / "all_class_exposure_by_class_by_country.csv", index=False)

    haz = pads.dataset(str(segment_hazard), format="parquet")
    rows = []
    for iso, mt in zip(s["iso3"], s["max_tier"]):
        r = pd.read_parquet(all_class_dir / f"strategic_redundancy_{iso}.parquet")
        r = r[r["resolved"] != "unresolved"]
        h = haz.to_table(columns=["seg", "lambda_rf_mean_link", "lambda_eq_link"], filter=pads.field("iso3") == iso).to_pandas().drop_duplicates("seg").set_index("seg")
        lam = h["lambda_rf_mean_link"].reindex(r["seg"]).to_numpy(float) + h["lambda_eq_link"].reindex(r["seg"]).to_numpy(float)
        lam = np.nan_to_num(lam)
        L = r["length_km"].to_numpy(float)
        row = {"iso3": iso, "max_tier": int(mt), "km": L.sum()}
        for k in range(4):
            sh = r[f"single_access_share_{k}"].to_numpy(float)
            row[f"sa_km_{k}"] = (L * sh).sum()
            row[f"sa_haz_{k}"] = (L * sh * lam).sum()
            row[f"ms_km_{k}"] = (L * (1 - sh)).sum()
            row[f"ms_haz_{k}"] = (L * (1 - sh) * lam).sum()
        rows.append(row)
    hz = pd.DataFrame(rows)
    hz.to_csv(out / "all_class_single_access_hazard_by_country.csv", index=False)
    ratio_rows = []
    for k in range(4):
        d = hz if k <= 1 else hz[hz["max_tier"] == 3]
        S = d.sum(numeric_only=True)
        cr = (d[f"sa_haz_{k}"] / d[f"sa_km_{k}"]) / (d[f"ms_haz_{k}"] / d[f"ms_km_{k}"])
        cr = cr[np.isfinite(cr)]
        ratio_rows.append({
            "network": TIERS[k],
            "countries": len(d),
            "single_access_km": S[f"sa_km_{k}"],
            "single_access_km_pct": 100 * S[f"sa_km_{k}"] / S["km"],
            "rate_single_access": S[f"sa_haz_{k}"] / S[f"sa_km_{k}"],
            "rate_meshed": S[f"ms_haz_{k}"] / S[f"ms_km_{k}"],
            "ratio": (S[f"sa_haz_{k}"] / S[f"sa_km_{k}"]) / (S[f"ms_haz_{k}"] / S[f"ms_km_{k}"]),
            "country_median_ratio": float(cr.median()),
            "countries_ratio_above_one": int((cr > 1).sum()),
            "countries_with_ratio": int(len(cr)),
        })
    pd.DataFrame(ratio_rows).to_csv(out / "all_class_single_access_hazard_ratio.csv", index=False)


def segment_hazard_stats(segment_hazard: Path, out: Path) -> None:
    from scipy.stats import spearmanr

    rows = []
    for layer in ("lambda_rf_mean", "lambda_eq"):
        d = pd.read_parquet(segment_hazard, columns=["length_km", f"{layer}_tile", f"{layer}_link"])
        km = d["length_km"].to_numpy(np.float64)
        tile = d[f"{layer}_tile"].to_numpy(np.float64)
        link = d[f"{layer}_link"].to_numpy(np.float64)
        order = np.argsort(-link, kind="stable")
        cum_km = np.cumsum(km[order]) / km.sum()
        hazard = link[order] * km[order]
        cum_hazard = np.cumsum(hazard) / hazard.sum()
        rows.append({
            "layer": layer,
            "segments": len(d),
            "km": km.sum(),
            "pearson_r": float(np.corrcoef(tile, link)[0, 1]),
            "spearman_rho": float(spearmanr(tile, link)[0]),
            "zero_link_pct_km": 100 * km[link == 0].sum() / km.sum(),
            "zero_tile_pct_km": 100 * km[tile == 0].sum() / km.sum(),
            "hazard_share_top1pct_km": 100 * cum_hazard[np.searchsorted(cum_km, 0.01)],
            "hazard_share_top10pct_km": 100 * cum_hazard[np.searchsorted(cum_km, 0.10)],
            "p99_over_mean_link": float(np.quantile(link, 0.99) / link.mean()),
            "p99_over_mean_tile": float(np.quantile(tile, 0.99) / tile.mean()),
        })
    pd.DataFrame(rows).to_csv(out / "link_pass_segment_hazard_stats.csv", index=False)


def scenario_tables(runs: dict, out: Path, figure_out: Path) -> None:
    rows, conc_rows, links = [], [], []
    tables = {}
    for scenario, folder in runs.items():
        d = pd.read_csv(folder / "country_topology_isolation.csv")
        cand = pd.read_parquet(folder / "adaptation_candidates.parquet")
        cand = cand[cand["expected_annual_isolated_person_days"] > 0]
        tables[scenario] = (d, cand)
        row = {"scenario": scenario, "countries": len(d), "urban_centers": int(d["n_centers"].sum())}
        for c, name in COLS.items():
            row[name] = float(d[c].sum()) if c in d.columns else np.nan
        gi = d.groupby("income_group")["exp_iso_person_days_500k_dual"].sum()
        for ig in INCOME:
            row["pd_share_" + ig.lower().replace(" ", "_")] = 100 * gi.get(ig, 0.0) / gi.sum() if gi.sum() > 0 else np.nan
        top = d.nlargest(6, "exp_iso_person_days_500k_dual")
        row["top6_by_person_days"] = "; ".join(f"{x} {y / 1e6:.2f}M" for x, y in zip(top["iso3"], top["exp_iso_person_days_500k_dual"]))
        rows.append(row)
        conc_rows.append({"scenario": scenario, **concentration(cand)})
        links.append(link_table(scenario, cand))
    pd.DataFrame(rows).to_csv(out / "isolation_scenario_ladder.csv", index=False)
    pd.DataFrame(conc_rows).to_csv(out / "isolation_link_concentration.csv", index=False)
    pd.concat(links, ignore_index=True).to_csv(out / "isolation_links_by_scenario.csv", index=False)
    pd.concat({k: d.set_index("iso3")[list(COLS)] for k, (d, _) in tables.items()}, axis=1).to_csv(out / "isolation_scenarios_by_country.csv")

    fig_links, country, fig_rows = [], None, []
    for scenario, short in SCENARIOS.items():
        if short not in FIGURE_SCENARIOS:
            continue
        d, cand = tables[scenario]
        fig_links.append(link_table(short, cand))
        part = d[["iso3", "income_group", "n_centers", "exp_iso_pop_500k_dual", "exp_iso_person_days_500k_dual",
                  "exp_iso_person_days_500k_dual_low", "exp_iso_person_days_500k_dual_high"]].rename(columns={
            "n_centers": f"urban_centers_{short}", "exp_iso_pop_500k_dual": f"residents_{short}",
            "exp_iso_person_days_500k_dual": f"person_days_{short}",
            "exp_iso_person_days_500k_dual_low": f"person_days_low_{short}",
            "exp_iso_person_days_500k_dual_high": f"person_days_high_{short}"})
        country = part if country is None else country.merge(part.drop(columns="income_group"), on="iso3", how="outer")
        c = concentration(cand)
        row = {
            "scenario": short, "countries": len(d), "urban_centers": int(d["n_centers"].sum()),
            "isolated_residents_per_year": d["exp_iso_pop_500k_dual"].sum(),
            "isolated_person_days": d["exp_iso_person_days_500k_dual"].sum(),
            "person_days_low": d["exp_iso_person_days_500k_dual_low"].sum(),
            "person_days_high": d["exp_iso_person_days_500k_dual_high"].sum(),
            "person_days_single_link_analytic": c["person_days_single_link"], "isolating_links": c["isolating_links"],
            "isolating_link_km": c["isolating_link_km"], "countries_with_isolation": c["countries_with_isolating_links"],
            "links_for_50pct": c["links_for_50pct"], "links_for_90pct": c["links_for_90pct"],
            "share_top10_links_pct": c["share_top10_links_pct"], "share_top25_links_pct": c["share_top25_links_pct"],
        }
        for g in INCOME[::-1]:
            row[f"pd_share_{g.lower().replace(' ', '_')}"] = 100 * d.loc[d["income_group"] == g, "exp_iso_person_days_500k_dual"].sum() / d["exp_iso_person_days_500k_dual"].sum()
        fig_rows.append(row)
    pd.concat(fig_links, ignore_index=True).to_csv(figure_out / "isolation_links.csv", index=False)
    country.sort_values("person_days_five_classes", ascending=False).to_csv(figure_out / "isolation_by_country.csv", index=False)
    pd.DataFrame(fig_rows).to_csv(figure_out / "isolation_scenarios.csv", index=False)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all-class-dir", type=Path, default=PROCESSED / "_all_class")
    ap.add_argument("--segment-hazard", type=Path, default=REPO / "data" / "interim" / "segment_hazard_tile_vs_link.parquet")
    ap.add_argument("--strategic", type=Path, default=REPO / "data" / "processed_strategic" / "_topology")
    ap.add_argument("--five-classes", type=Path, default=PROCESSED / "_topology")
    ap.add_argument("--plus-local", type=Path, default=PROCESSED / "_topology_plus_local")
    ap.add_argument("--plus-tracks", type=Path, default=PROCESSED / "_topology_plus_tracks")
    ap.add_argument("--strategic-original-constants", type=Path, default=PROCESSED / "_topology_strategic_original_constants")
    ap.add_argument("--five-classes-original-constants", type=Path, default=PROCESSED / "_topology_original_constants")
    ap.add_argument("--out", type=Path, default=REPO / "data" / "figures" / "tables" / "_road_classes")
    ap.add_argument("--figure-tables", type=Path, default=REPO / "data" / "figures" / "tables" / "_topology_all_centers")
    ap.add_argument("--skip-all-class", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    args.figure_tables.mkdir(parents=True, exist_ok=True)
    folders = {
        "strategic": args.strategic,
        "five_classes": args.five_classes,
        "plus_local": args.plus_local,
        "plus_tracks": args.plus_tracks,
        "strategic_original_constants": args.strategic_original_constants,
        "five_classes_original_constants": args.five_classes_original_constants,
    }
    if not args.skip_all_class:
        all_class_tables(args.all_class_dir, args.segment_hazard, args.out)
        segment_hazard_stats(args.segment_hazard, args.out)
    scenario_tables({scenario: folders[short] for scenario, short in SCENARIOS.items()}, args.out, args.figure_tables)
    print("tables written to", args.out, "and", args.figure_tables)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
