"""Global landslide hazard on roads and the isolation of settled population

Gathers the small tables the figures of the all-population analysis are drawn
from: isolation by one-degree cell and by country, the share of isolation on
the leading stretches, the distribution of detour times, isolation by hazard
and network form, and copies of the summary tables.

Usage: make_figure_tables.py RESULTS_FOLDER OUT_FOLDER

Author: Rakibul Ahasan
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2])
GRID, DENSITY, LEVEL = "landscan_2026", "density_1500", 50000
MAPS = ("major", "five", "all", "paved")
CLOSURES = ["person_days_major_closures", "person_days_secondary_tertiary_closures", "person_days_local_closures"]
KEEP_PERSON_DAYS = 0.1
COPIES = ["summary/isolation_all_population_world.csv", "summary/isolation_all_population_by_income.csv", "summary/disconnection_and_secondary_access.csv",
          "summary/country_rank_agreement.csv", "summary/leading_stretch_agreement.csv", "summary/cost_of_isolation.csv", "summary/detour_summary.csv",
          "summary/drivers/isolation_drivers.csv", "summary/run_totals.csv", "summary_grip4_all_regions/against_main/grip4_against_main.csv",
          "summary_grip4_all_regions/against_main/grip4_against_main_by_country.csv", "summary_grip4_all_regions/against_main/cost_of_isolation_ranked_on_grip4.csv",
          "summary_earlier_2018/against_main/earlier_2018_against_main.csv", "summary_earlier_2018/against_main/earlier_2018_against_main_by_country.csv",
          "summary_earlier_2018/against_main/cost_of_isolation_ranked_on_earlier_2018.csv",
          "summary_thinning/thinning_summary.csv", "summary_entry_held_fixed/secondary_access_with_entry_held_fixed.csv", "settlements_landscan_2026/settlement_summary.csv", "checks_run/check_summary.csv"]
OTHER_GRID = "ghs_pop_2020"
MINUTES = np.unique(np.round(np.logspace(-1, np.log10(720), 120), 2))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for f in COPIES:
        if (ROOT / f).exists():
            shutil.copy(ROOT / f, OUT / Path(f).name)

    notes = [json.loads(f.read_text()) for f in sorted((ROOT / "earlier_map_2018_edges").glob("*_done.json"))]
    if notes:
        pd.DataFrame([{"iso3": x["iso3"], "km_main": x["km_now"], "km_earlier_2018": x["km_kept"], "km_outside_extract_boundary": x["km_outside_extract_boundary"],
                       **{f"km_main_{name}": x["km_now_by_tier"][k] for k, name in enumerate(("major", "secondary_tertiary", "local"))},
                       **{f"km_earlier_2018_{name}": x["km_kept_by_tier"][k] for k, name in enumerate(("major", "secondary_tertiary", "local"))}} for x in notes]
                     ).to_csv(OUT / "earlier_2018_road_length_by_country.csv", index=False)
    other = ROOT / "summary_ghs_pop" / "disconnection_and_secondary_access.csv"
    if other.exists():
        t = pd.read_csv(other)
        t[t["grid"] == OTHER_GRID].to_csv(OUT / "disconnection_and_secondary_access_ghs_pop.csv", index=False)
        people = pd.read_csv(ROOT / "summary_ghs_pop" / "population_by_country.csv")
        people[people["grid"] == OTHER_GRID].groupby("grid", as_index=False)[["residents", "residents_within_5km_of_a_mapped_road"]].sum().to_csv(OUT / "residents_ghs_pop.csv", index=False)

    cells = pd.read_csv(ROOT / "summary" / "isolation_by_one_degree_cell.csv")
    cells = cells[cells["level"] == LEVEL].groupby(["map", "cell"], as_index=False)[["residents", "person_days", "person_days_major_closures"]].sum()
    cells["lat"] = cells["cell"] // 360 - 90
    cells["lon"] = cells["cell"] % 360 - 180
    cells.to_csv(OUT / "isolation_by_cell.csv", index=False)

    country = pd.read_csv(ROOT / "summary" / "isolation_all_population_by_country.csv")
    country = country[(country["grid"] == GRID) & (country["density"] == DENSITY)]
    wide = country.pivot_table(index=["iso3", "income_group", "level"], columns="map", values=["person_days", "residents_isolated_once_a_year", "residents_with_a_route", "person_days_major_closures"])
    wide.columns = [f"{a}_{b}" for a, b in wide.columns]
    wide.reset_index().to_csv(OUT / "isolation_by_country.csv", index=False)

    edges = pd.read_parquet(ROOT / "summary" / "isolating_edges_all_population.parquet", columns=["level", "iso3", "income_group", "tier", "lon", "lat", "length_km"] + [f"person_days_{m}" for m in MAPS])
    edges = edges[edges["level"] == LEVEL]
    whole = country[country["level"] == LEVEL].groupby("map")["person_days"].sum()
    rows = []
    ranks = np.unique(np.round(np.logspace(0, 6, 200)).astype(int))
    for m in MAPS:
        v = np.sort(edges[f"person_days_{m}"].to_numpy())[::-1]
        v = v[v > 0]
        share = 100 * np.cumsum(v) / whole[m]
        for r in ranks[ranks <= len(v)]:
            rows.append({"map": m, "leading_stretches": int(r), "share_of_isolation_pct": share[r - 1], "stretches": len(v)})
    pd.DataFrame(rows).to_csv(OUT / "stretch_concentration.csv", index=False)
    one = country[(country["level"] == LEVEL) & (country["map"] == "all")].groupby("income_group")[CLOSURES].sum()
    one.columns = pd.Index(range(len(CLOSURES)), name="tier")
    by_class = one.stack().rename("person_days_all").reset_index()
    by_class.to_csv(OUT / "all_roads_isolation_by_class_of_closed_road.csv", index=False)
    edges.nlargest(300, "person_days_all")[["iso3", "income_group", "tier", "lon", "lat", "length_km", "person_days_all", "person_days_major"]].to_csv(OUT / "leading_stretches_all_roads.csv", index=False)

    detours = pd.read_csv(ROOT / "summary" / "detours_for_major_road_stretches.csv")
    detours = detours[detours["person_days_major_map"] >= KEEP_PERSON_DAYS]
    rows = []
    for scope, d in [("World", detours)] + [(g, detours[detours["income_group"] == g]) for g in sorted(detours["income_group"].unique())]:
        weight = d["person_days_major_map"].to_numpy()
        minutes = d["detour_minutes"].to_numpy()
        none = d["no_alternative_on_all_roads"].to_numpy(bool) | (minutes < 0)
        for x in MINUTES:
            within = (minutes > 0) & (minutes <= x)
            rows.append({"scope": scope, "detour_minutes": x, "stretches_pct": 100 * within.mean(), "person_days_pct": 100 * weight[within].sum() / weight.sum()})
        rows.append({"scope": scope, "detour_minutes": np.inf, "stretches_pct": 100 * (~none).mean(), "person_days_pct": 100 * weight[~none].sum() / weight.sum()})
    pd.DataFrame(rows).to_csv(OUT / "detour_time_distribution.csv", index=False)

    drivers = pd.read_csv(ROOT / "summary" / "drivers" / "isolation_drivers_cells.csv")
    drivers = drivers[drivers["level"] == LEVEL].copy()
    drivers["hazard_bin"] = pd.cut(drivers["log_closures_per_100_km"], [-4.01, -3, -2, -1.5, -1, -0.5, 0, 0.5, 3], labels=False)
    drivers["form_bin"] = pd.cut(drivers["no_alternative_share"], [-0.01, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 1.0], labels=False)
    grid = drivers.groupby(["hazard_bin", "form_bin"]).agg(cells=("cell", "size"), residents=("residents", "sum"), person_days=("person_days", "sum"),
                                                            median_person_days_per_1000_residents=("person_days_per_1000_residents", "median")).reset_index()
    grid["person_days_per_1000_residents"] = 1000 * grid["person_days"] / grid["residents"]
    grid.to_csv(OUT / "isolation_by_hazard_and_network_form.csv", index=False)
    print(sorted(p.name for p in OUT.glob("*.csv")))


if __name__ == "__main__":
    main()
