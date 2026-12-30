"""Global landslide hazard on roads and the isolation of settled population

Tables of the manuscript and the Supplementary Information, written as
Markdown from the figure tables. Each table is one section of the output
file, headed by a key.

Usage: make_manuscript_tables.py FIGURE_TABLES_FOLDER OUT_FILE

Author: Rakibul Ahasan
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

LEVEL = 50000
GRID = "landscan_2026"
DENSITY = "density_1500"
GROUPS = ["World", "High income", "Upper middle income", "Lower middle income", "Low income"]
MAP_NAME = {"major": "Major roads", "five": "Five road classes", "paved": "Roads not tagged unpaved", "all": "All mapped roads", "major_roads_ranked_on_all_roads": "Major roads, ranked on all roads"}
GRID_NAME = {"landscan_2026": "LandScan 2026", "landscan_2020": "LandScan 2020", "worldpop_2020": "WorldPop 2020", "ghs_pop_2020": "GHS-POP 2020"}
GRID_ORDER = {"density_1500": 0, "density_300": 1, "landscan_2026": 0, "landscan_2020": 1, "worldpop_2020": 2, "ghs_pop_2020": 3}
COUNTRY = {"AFG": "Afghanistan", "BGD": "Bangladesh", "CHN": "China", "COD": "Democratic Republic of the Congo", "COL": "Colombia", "ETH": "Ethiopia", "IDN": "Indonesia",
           "IND": "India", "KGZ": "Kyrgyzstan", "LBR": "Liberia", "MDG": "Madagascar", "MEX": "Mexico", "MMR": "Myanmar", "MYS": "Malaysia", "NPL": "Nepal", "PAK": "Pakistan",
           "PER": "Peru", "PHL": "Philippines", "PNG": "Papua New Guinea", "THA": "Thailand", "TJK": "Tajikistan", "TUR": "Turkey", "VNM": "Vietnam", "YEM": "Yemen"}
RULE_NAME = {"density_1500": "1,500", "density_300": "300"}
PREDICTOR = {"log_closures_per_100_km": "Expected closures per 100 km of road (log)", "no_alternative_share": "Share of road length with no other mapped route",
             "log_km_per_1000_residents": "Road length per resident (log)", "major_road_share": "Share of major roads", "unpaved_share": "Share tagged unpaved",
             "log_residents": "Residents of the cell (log)", "log_gdp_per_person": "Income per person (log)", "government_effectiveness": "Government effectiveness"}


def million(v, digits=2):
    return f"{v / 1e6:,.{digits}f}"


def number(v, digits=1):
    return f"{v:,.{digits}f}"


def whole(v):
    return f"{int(round(v)):,}"


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def build(root: Path) -> dict[str, str]:
    out = {}
    read = lambda name: pd.read_csv(root / name)
    main = lambda t: t[(t["grid"] == GRID) & (t["density"] == DENSITY)]

    income = main(read("isolation_all_population_by_income.csv"))
    world = main(read("isolation_all_population_world.csv")).assign(income_group="World")
    both = pd.concat([world, income])
    both = both[(both["level"] == LEVEL) & (both["map"] == "all")].set_index("income_group")
    split = read("disconnection_and_secondary_access.csv")
    held = main(read("secondary_access_with_entry_held_fixed.csv"))
    held = held[held["level"] == LEVEL].set_index("scope")
    rows = []
    for g in GROUPS:
        r = both.loc[g]
        rows.append([g, million(r["residents_attached"], 0), million(r["person_days"]), whole(r["residents_isolated_once_a_year"] / 1e3),
                     number(1000 * r["person_days"] / r["residents_attached"], 2),
                     number(100 * (r["person_days_secondary_tertiary_closures"] + r["person_days_local_closures"]) / r["person_days"]),
                     number(held.at[g, "secondary_access_share_pct"]), number(held.at[g, "other_route_share_with_entry_held_fixed_pct"])])
    out["income"] = table(["Income group", "Residents (million)", "Person-days a year (million)", "Isolated at least once a year (thousand)",
                           "Person-days per 1,000 residents", "From minor-road closures (%)", "Secondary access (%)", "Other route with entry held fixed (%)"], rows)

    other = root / "disconnection_and_secondary_access_ghs_pop.csv"
    w = pd.concat([split, pd.read_csv(other)], ignore_index=True) if other.exists() else split
    w = w[(w["scope"] == "World") & (w["level"] == LEVEL)]
    rows = [[GRID_NAME[r["grid"]], RULE_NAME[r["density"]], million(r["major_road_map_person_days"]), million(r["five_person_days"]), million(r["paved_person_days"]),
             million(r["all_roads_person_days"]), number(r["major_over_all"], 2), number(r["secondary_access_share_pct"]),
             number(100 * r["other_class_closures_person_days"] / r["all_roads_person_days"])]
            for _, r in w.sort_values(["density", "grid"], key=lambda c: c.map(GRID_ORDER)).iterrows()]
    out["sensitivity"] = table(["Population grid", "Density rule", "Major roads", "Five classes", "Not tagged unpaved", "All roads",
                                "Major over all roads", "Secondary access (%)", "From minor-road closures (%)"], rows)

    w = main(split)
    w = w[w["scope"] == "World"].sort_values("level")
    rows = [[whole(r["level"]), million(r["major_person_days"]), million(r["five_person_days"]), million(r["paved_person_days"]), million(r["all_person_days"]),
             million(r["totally_disconnected_person_days"]), number(r["secondary_access_share_pct"]), million(r["other_class_closures_person_days"])] for _, r in w.iterrows()]
    out["levels"] = table(["Smallest destination", "Major roads", "Five classes", "Not tagged unpaved", "All roads", "Total disconnection",
                           "Secondary access (%)", "Minor-road closures"], rows)

    rank = main(read("country_rank_agreement.csv")).sort_values(["level", "map"], key=lambda c: c.map({"major": 0, "five": 1, "paved": 2}) if c.name == "map" else c)
    rows = [[whole(r["level"]), MAP_NAME[r["map"]], whole(r["countries"]), number(r["spearman_rank_correlation_with_all_roads"], 2), whole(r["leading_20_countries_shared"]),
             whole(r["countries_over_twice_all_roads"]), whole(r["countries_under_half_all_roads"])] for _, r in rank.iterrows()]
    out["rank"] = table(["Smallest destination", "Road map", "Countries", "Spearman coefficient", "Leading 20 shared", "Over twice all roads", "Under half all roads"], rows)

    lead = read("leading_stretch_agreement.csv")
    lead = lead[(lead["level"] == LEVEL) & (lead["map"] != "all")].sort_values(["map", "leading"], key=lambda c: c.map({"major": 0, "five": 1, "paved": 2}) if c.name == "map" else c)
    rows = [[MAP_NAME[r["map"]], whole(r["stretches_on_map"]), whole(r["leading"]), whole(r["shared_with_all_roads"]), number(r["share_of_map_isolation_on_leading_pct"]),
             number(r["all_roads_isolation_on_them_pct"]), number(r["all_roads_isolation_on_own_leading_pct"])] for _, r in lead.iterrows()]
    out["leading"] = table(["Road map", "Stretches with at least 0.1 person-days", "Leading stretches", "Shared with all roads", "Share of the map's isolation (%)", "Share of all-roads isolation (%)",
                            "All-roads share on its own leading stretches (%)"], rows)

    cost = read("cost_of_isolation.csv")
    cost = cost[cost["level"] == LEVEL].sort_values(["map", "budget_usd_bn"], key=lambda c: c.map({"all": 0, "five": 1, "paved": 2, "major": 3, "major_roads_ranked_on_all_roads": 4}) if c.name == "map" else c)
    rows = [[MAP_NAME[r["map"]], number(r["budget_usd_bn"], 2).rstrip("0").rstrip("."), whole(r["stretches_funded"]), million(r["person_days_removed_on_all_roads"]),
             million(r["cost_of_isolation_person_days"]), number(r["cost_of_isolation_pct_of_removable"]),
             number(100 * r["spending_on_stretches_with_no_isolation_on_all_roads_usd"] / r["spent_usd"])] for _, r in cost.iterrows()]
    out["budget"] = table(["Ranked on", "Budget (USD billion)", "Stretches funded", "Removed on all roads (million person-days)",
                           "Cost of isolation (million person-days)", "Cost of isolation (% of removable)", "Spending on stretches under 0.1 person-days on all roads (%)"], rows)

    grip = read("grip4_against_main.csv")
    grip = grip[grip["level"] == LEVEL].set_index("scope")
    measures = [("Countries", lambda r: whole(r["countries"])), ("Road length on the main map (million km)", lambda r: million(r["road_km_main"])),
                ("Road length on GRIP4 (million km)", lambda r: million(r["road_km_grip4"])),
                ("GRIP4 length outside the largest connected part (%)", lambda r: number(r["grip4_km_outside_largest_connected_part_pct"])),
                ("Isolation on the main map", lambda r: million(r["person_days_main"])), ("Isolation on GRIP4", lambda r: million(r["person_days_grip4"])),
                ("Isolation on GRIP4 relative to the main map", lambda r: number(r["grip4_over_main"], 2)),
                ("Spearman coefficient of country totals", lambda r: number(r["spearman_rank_correlation"], 2)),
                ("Countries with GRIP4 over twice the main map", lambda r: whole(r["countries_over_twice_main"])),
                ("Countries with GRIP4 under half the main map", lambda r: whole(r["countries_under_half_main"]))]
    out["grip4"] = table(["Measure"] + GROUPS, [[name] + [value(grip.loc[g]) for g in GROUPS] for name, value in measures])

    gb = read("cost_of_isolation_ranked_on_grip4.csv")
    gb = gb[gb["level"] == LEVEL].sort_values("budget_usd_bn")
    rows = [[number(r["budget_usd_bn"], 2).rstrip("0").rstrip("."), whole(r["stretches_funded"]), number(r["median_km_of_funded_stretches"], 1),
             million(r["person_days_removable_on_main_map"]), million(r["person_days_removed_on_main_map"], 3), number(r["cost_of_isolation_pct_of_removable"])] for _, r in gb.iterrows()]
    out["grip4_budget"] = table(["Budget (USD billion)", "GRIP4 stretches funded", "Median length funded (km)", "Removed, ranked on the main map (million person-days)",
                                 "Removed, ranked on GRIP4 (million person-days)", "Cost of isolation (% of removable)"], rows)

    if (root / "earlier_2018_against_main_by_country.csv").exists():
        early = read("earlier_2018_against_main_by_country.csv")
        early = early[early["level"] == LEVEL].merge(read("earlier_2018_road_length_by_country.csv"), on="iso3", suffixes=("", "_built")).sort_values("person_days_main", ascending=False)
        share = lambda r, name: number(100 * r[f"km_earlier_2018_{name}"] / r[f"km_main_{name}"], 0)
        rows = [[COUNTRY.get(r["iso3"], r["iso3"]), whole(r["km_main_built"] / 1e3), number(100 * r["km_earlier_2018_built"] / r["km_main_built"], 0), share(r, "major"),
                 share(r, "secondary_tertiary"), share(r, "local"), whole(r["person_days_main"] / 1e3), whole(r["person_days_earlier_2018"] / 1e3),
                 number(r["person_days_earlier_2018"] / r["person_days_main"], 2)] for _, r in early.iterrows()]
        out["earlier"] = table(["Country", "Road length today (thousand km)", "On the 2018 map (%)", "Major roads (%)", "Secondary and tertiary (%)", "Local roads (%)",
                                "Isolation today (thousand person-days)", "Isolation on the 2018 map", "2018 map over today"], rows)
        eb = read("cost_of_isolation_ranked_on_earlier_2018.csv")
        eb = eb[eb["level"] == LEVEL].sort_values("budget_usd_bn")
        rows = [[number(r["budget_usd_bn"], 2).rstrip("0").rstrip("."), whole(r["stretches_funded"]), million(r["person_days_removable_on_main_map"]),
                 million(r["person_days_removed_on_main_map"], 3), number(r["cost_of_isolation_pct_of_removable"])] for _, r in eb.iterrows()]
        out["earlier_budget"] = table(["Budget (USD billion)", "Stretches funded on the 2018 map", "Removed, ranked on the main map (million person-days)",
                                       "Removed, ranked on the 2018 map (million person-days)", "Cost of isolation (% of removable)"], rows)
        es = read("earlier_2018_against_main.csv")
        out["earlier_scopes"] = es[es["level"] == LEVEL].round(3).to_csv(index=False)

    thin = read("thinning_summary.csv")
    thin = thin[thin["level"] == LEVEL]
    rows = []
    for g in GROUPS:
        for _, r in thin[thin["scope"] == g].sort_values("share_of_lower_class_edges_removed_pct").iterrows():
            rows.append([g, whole(r["countries"]), whole(r["share_of_lower_class_edges_removed_pct"]), million(r["person_days_full_map"]), million(r["person_days_thinned_mean"]),
                         f"{million(r['person_days_thinned_low'])} to {million(r['person_days_thinned_high'])}", number(r["thinned_over_full"], 2),
                         number(r["residents_left_without_any_route_pct"])])
    out["thinning"] = table(["Scope", "Countries", "Edges removed (%)", "Full map", "Thinned map, mean", "Range of three draws", "Thinned over full", "Residents without any route (%)"], rows)

    drv = read("isolation_drivers.csv")
    drv = drv[drv["level"] == LEVEL]
    logit = drv[drv["reading"].str.startswith("any isolation")].set_index("term")
    linear = drv[drv["reading"].str.startswith("log10 person-days")].set_index("term")
    forest = drv[drv["reading"].str.startswith("random forest")].set_index("term")
    signed = lambda v, digits: f"{v + 0.0:.{digits}f}".replace("-0." + "0" * digits, "0." + "0" * digits).replace("-", "\u2212")
    interval = lambda r: f"{signed(r['estimate'], 2)} ({signed(r['low_95'], 2)} to {signed(r['high_95'], 2)})"
    rows = [[label, interval(logit.loc[name]), interval(linear.loc[name]), signed(forest.loc[f"loss of R squared when {name} is shuffled", "estimate"], 3)] for name, label in PREDICTOR.items()]
    out["drivers"] = table(["Predictor", "Any isolation (logistic coefficient)", "Isolation where present (linear coefficient)", "Loss of explained variance when shuffled"], rows)
    out["drivers_fit"] = "\n".join(f"{r['reading']} | {r['term']} | {r['estimate']:.3f}" for _, r in drv[~drv["term"].isin(PREDICTOR)].iterrows())

    sett = read("settlement_summary.csv").set_index("threshold")
    rows = [[RULE_NAME[k], whole(sett.loc[k, "settlements_5000"]), whole(sett.loc[k, "settlements_25000"]), whole(sett.loc[k, "settlements_50000"]), whole(sett.loc[k, "settlements_500000"]),
             million(sett.loc[k, "population_50000"], 0), million(sett.loc[k, "largest_settlement"], 1), whole(sett.loc[k, "database_centers_inside_settlement_50000"])]
            for k in ("density_1500", "density_300")]
    out["settlements"] = table(["Density (residents per km^2^)", "At least 5,000", "At least 25,000", "At least 50,000", "At least 500,000",
                                "Residents in settlements of at least 50,000 (million)", "Largest settlement (million)", "Database centers inside a settlement of at least 50,000"], rows)

    chk = read("check_summary.csv")
    chk = chk.set_index("iso3")
    measures = [("Stretches removed one at a time", lambda r: whole(r["stretches_checked"])), ("Residents cut off, by the search", lambda r: whole(r["residents_behind_bridge_search"])),
                ("Residents cut off, by direct removal", lambda r: whole(r["residents_behind_removal"])), ("Largest gap for one stretch (residents)", lambda r: number(r["largest_gap_residents"], 1)),
                ("Largest gap between two runs (person-days)", lambda r: number(r["largest_gap_between_two_runs_person_days"], 1)),
                ("Population cells sampled", lambda r: whole(r["cells_checked"])), ("Cells within 5 km of the network as run (%)", lambda r: number(r["cells_within_5_km_as_run_pct"], 2)),
                ("Cells within 5 km of the nearest node (%)", lambda r: number(r["cells_within_5_km_of_nearest_node_pct"], 2)),
                ("Cells where the two rules differ", lambda r: whole(r["cells_where_the_two_differ"]))]
    names = {"TJK": "Tajikistan", "NPL": "Nepal", "MDG": "Madagascar"}
    out["checks"] = table(["Measure"] + [names.get(c, c) for c in chk.index], [[name] + [value(chk.loc[c]) for c in chk.index] for name, value in measures])
    return out


def main():
    root, target = Path(sys.argv[1]), Path(sys.argv[2])
    tables = build(root)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n\n".join(f"### {key}\n\n{text}" for key, text in tables.items()) + "\n", encoding="utf-8")
    print(f"{len(tables)} tables written to {target}")


if __name__ == "__main__":
    main()
