"""Global landslide hazard on roads and the isolation of settled population

Freezes the numbers of the all-population analysis in one long table. Each row
gives a value with the file it comes from, the row of that file (as the values
of its identifying columns) and the column.

Usage: freeze_numbers_all_population.py RESULTS_FOLDER OUT_FILE

Author: Rakibul Ahasan
"""
import sys
from pathlib import Path

import pandas as pd

ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2])
GRID, DENSITY = "landscan_2026", "density_1500"
LEADING_COUNTRIES = 40


def melt(file, keys, where=None):
    path = ROOT / file
    if not path.exists():
        return pd.DataFrame()
    t = pd.read_csv(path)
    if where is not None:
        t = t[where(t)]
    values = [c for c in t.columns if c not in keys and pd.api.types.is_numeric_dtype(t[c])]
    long = t.melt(id_vars=keys, value_vars=values, var_name="column", value_name="frozen_value").dropna(subset=["frozen_value"]).rename(columns={"frozen_value": "value"})
    long["row"] = long[keys].astype(str).apply(lambda r: ", ".join(f"{k}={v}" for k, v in zip(keys, r)), axis=1) if keys else ""
    long["file"] = file
    return long[["file", "row", "column", "value"]]


def main():
    main_case = lambda t: (t["density"] == DENSITY) & (t["grid"] == GRID)
    parts = [
        melt("settlements_landscan_2026/settlement_summary.csv", ["threshold"]),
        melt("summary/run_totals.csv", ["quantity"]),
        melt("summary_entry_held_fixed/secondary_access_with_entry_held_fixed.csv", ["scope", "density", "level", "grid"]),
        melt("summary/isolation_all_population_world.csv", ["density", "level", "grid", "map"]),
        melt("summary/isolation_all_population_by_income.csv", ["density", "level", "grid", "map", "income_group"], main_case),
        melt("summary/disconnection_and_secondary_access.csv", ["scope", "density", "level", "grid"]),
        melt("summary/country_rank_agreement.csv", ["density", "level", "grid", "map"]),
        melt("summary/leading_stretch_agreement.csv", ["level", "map", "leading"]),
        melt("summary/cost_of_isolation.csv", ["level", "map", "budget_usd_bn"]),
        melt("summary/detour_summary.csv", ["scope"]),
        melt("summary/drivers/isolation_drivers.csv", ["level", "reading", "term"]),
        melt("summary_grip4_all_regions/against_main/grip4_against_main.csv", ["level", "scope"]),
        melt("summary_grip4_all_regions/against_main/cost_of_isolation_ranked_on_grip4.csv", ["level", "ranked_on", "budget_usd_bn"]),
        melt("summary_earlier_2018/against_main/earlier_2018_against_main.csv", ["level", "scope"]),
        melt("summary_earlier_2018/against_main/earlier_2018_against_main_by_country.csv", ["iso3", "level", "income_group"], lambda t: t["level"] == 50000),
        melt("summary_earlier_2018/against_main/cost_of_isolation_ranked_on_earlier_2018.csv", ["level", "ranked_on", "budget_usd_bn"]),
        melt("figure_tables/earlier_2018_road_length_by_country.csv", ["iso3"]),
        melt("summary_ghs_pop/disconnection_and_secondary_access.csv", ["scope", "density", "level", "grid"], lambda t: t["grid"] == "ghs_pop_2020"),
        melt("summary_ghs_pop/population_by_country.csv", ["iso3", "grid"], lambda t: t["grid"] == "ghs_pop_2020"),
        melt("summary_thinning/thinning_summary.csv", ["scope", "level", "share_of_lower_class_edges_removed_pct"]),
        melt("checks_run/check_summary.csv", ["iso3"]),
        melt("reproduction/city_totals_by_bridge_search.csv", ["iso3", "basis", "network"], lambda t: t["iso3"].isin(["MMR", "TJK", "MDG"])),
    ]
    country = pd.read_csv(ROOT / "summary" / "isolation_all_population_by_country.csv")
    country = country[main_case(country) & (country["map"].isin(["all", "major"]))]
    lead = country[(country["map"] == "all") & (country["level"] == 50000)].nlargest(LEADING_COUNTRIES, "person_days")["iso3"]
    path = ROOT / "summary" / "leading_countries_all_roads.csv"
    country[country["iso3"].isin(lead)][["iso3", "income_group", "level", "map", "person_days", "residents_isolated_once_a_year", "residents_attached", "residents_with_a_route"]].to_csv(path, index=False)
    parts.append(melt("summary/leading_countries_all_roads.csv", ["iso3", "income_group", "level", "map"]))
    out = pd.concat([p for p in parts if len(p)], ignore_index=True)
    out.to_csv(OUT, index=False)
    print(len(out), "numbers from", out["file"].nunique(), "files")
    print(out.groupby("file").size().to_string())


if __name__ == "__main__":
    main()
