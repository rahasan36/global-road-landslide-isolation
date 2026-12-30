"""Global landslide hazard on roads and the isolation of settled population

Gathers the country results of run_all_population.py and measures what a less
complete road map gets wrong: totals by road map, the split of isolation
reported on the major-road map into total disconnection and secondary access,
the agreement of country ranks and of leading stretches between maps, and the
cost of isolation, which is the isolation a fixed budget fails to remove
because stretches were ranked on a less complete map.

Treatment is slope stabilization of 5 to 40% of a stretch, rising with its
landslide frequency, at the unit cost of the country's income group, and it
removes 80% of the closures of the stretch. Stretches are funded in order of
person-days removed per dollar on the map in use, and the result is counted on
all mapped roads.

Usage: summarize_all_population.py PROJECT_FOLDER RUN_FOLDER OUT_FOLDER

Author: Rakibul Ahasan
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

PROJECT, RUN, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sys.path.insert(0, str(PROJECT / "topology"))
import adaptation_frontier as af  # noqa: E402

W, DAYS = 0.070, 3.0
GRID, DENSITY = "landscan_2026", "density_1500"
LEVELS = (5000, 25000, 50000, 500000)
LEVEL = 50000
KEEP_PERSON_DAYS = 0.1
ELIGIBLE = "major_roads_ranked_on_all_roads"
BUDGETS = (1.0e8, 2.5e8, 5.0e8, 1.0e9, 2.0e9, 5.0e9, 1.0e10)
TOP = (100, 1000, 10000)
GROUPS = ("High income", "Upper middle income", "Lower middle income", "Low income", "Unclassified")
ALIAS = {"SDS": "SSD", "PSX": "PSE", "KOS": "XKX", "SAH": "ESH", "SOL": "SOM", "CYN": "CYP"}
CLOSURES = ["person_days_major_closures", "person_days_secondary_tertiary_closures", "person_days_local_closures"]


def gather(pattern, reader=pd.read_csv):
    frames = [reader(f) for f in sorted((RUN / "countries").glob(pattern)) if f.stat().st_size > 5]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def stabilization_cost(length_km, closures, group):
    rate = closures / W
    active = np.clip((rate / np.maximum(length_km, 1e-9)) / 0.05, 0.05, 0.40)
    treated = np.minimum(length_km, np.maximum(0.20, length_km * active))
    return treated * np.array([af.STAB_COST_USD_KM.get(g, af.STAB_COST_USD_KM["Unclassified"]) for g in group])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    covariates = pd.read_csv(PROJECT / "data" / "ancillary" / "country_covariates.csv").set_index("iso3")
    group = lambda codes: pd.Series(codes).map(lambda c: covariates["income_group"].get(ALIAS.get(c, c), "Unclassified")).fillna("Unclassified").to_numpy()
    notes = pd.DataFrame([json.load(open(f)) for f in sorted((RUN / "countries").glob("*_done.json"))])
    notes.to_csv(OUT / "run_notes_by_country.csv", index=False)
    numbers = {"countries_in_boundary_file": len(notes), "countries_with_results": int((notes["status"] == "ok").sum()),
               "edges": float(notes["edges"].sum()), "road_km": float(notes["km"].sum()), "road_km_unpaved": float(notes["km_unpaved"].sum())}
    for k, name in enumerate(("major", "secondary_tertiary", "local")):
        numbers[f"road_km_{name}"] = float(notes["km_by_tier"].dropna().map(lambda x: x[k]).sum())
        numbers[f"road_km_no_alternative_{name}"] = float(notes["km_no_alternative_by_tier"].dropna().map(lambda x: x[k]).sum())
        numbers[f"closures_per_year_{name}"] = float(notes["closures_per_year_by_tier"].dropna().map(lambda x: x[k]).sum())

    people = gather("*_population.csv")
    people.to_csv(OUT / "population_by_country.csv", index=False)
    for g, part in people.groupby("grid"):
        numbers[f"residents_{g}"] = float(part["residents"].sum())
        numbers[f"residents_within_5km_of_a_mapped_road_{g}"] = float(part["residents_within_5km_of_a_mapped_road"].sum())

    totals = gather("*_totals.csv")
    totals["person_days"] = totals[CLOSURES].sum(axis=1)
    maps = [m for m in ("major", "five", "all", "paved") if m in set(totals["map"])] + sorted(set(totals["map"]) - {"major", "five", "all", "paved"})
    totals.insert(1, "income_group", group(totals["iso3"]))
    totals.to_csv(OUT / "isolation_all_population_by_country.csv", index=False)
    keys = ["density", "level", "grid", "map"]
    measures = CLOSURES + ["person_days", "residents_isolated_once_a_year", "residents_isolated_once_a_year_major_closures", "residents_attached", "residents_with_a_route"]
    world = totals.groupby(keys)[measures].sum().reset_index()
    world.to_csv(OUT / "isolation_all_population_world.csv", index=False)
    by_income = totals.groupby(keys + ["income_group"])[measures].sum().reset_index()
    by_income.to_csv(OUT / "isolation_all_population_by_income.csv", index=False)

    rows = []
    for scope, table in [("World", world.assign(income_group="World"))] + [(g, by_income[by_income["income_group"] == g]) for g in GROUPS]:
        for (density, level, grid), part in table.groupby(["density", "level", "grid"]):
            p = part.set_index("map")
            if not {"major", "all"} <= set(p.index):
                continue
            a, b = p.at["major", "person_days"], p.at["all", "person_days_major_closures"]
            row = {"scope": scope, "density": density, "level": level, "grid": grid,
                   "major_road_map_person_days": a, "totally_disconnected_person_days": b, "secondary_access_person_days": a - b,
                   "secondary_access_share_pct": 100 * (a - b) / a if a > 0 else np.nan,
                   "other_class_closures_person_days": p.at["all", "person_days"] - b, "all_roads_person_days": p.at["all", "person_days"]}
            for m in maps:
                if m in p.index:
                    row[f"{m}_person_days"] = p.at[m, "person_days"]
                    row[f"{m}_residents_isolated_once_a_year"] = p.at[m, "residents_isolated_once_a_year"]
                    row[f"{m}_over_all"] = p.at[m, "person_days"] / p.at["all", "person_days"] if p.at["all", "person_days"] > 0 else np.nan
            rows.append(row)
    split = pd.DataFrame(rows)
    split.to_csv(OUT / "disconnection_and_secondary_access.csv", index=False)

    rows = []
    for (density, level, grid), part in totals.groupby(["density", "level", "grid"]):
        wide = part.pivot(index="iso3", columns="map", values="person_days").fillna(0.0)
        if "all" not in wide:
            continue
        for m in maps:
            if m == "all" or m not in wide:
                continue
            both = wide[(wide[m] > 0) | (wide["all"] > 0)]
            rho = spearmanr(both[m], both["all"])[0] if len(both) > 2 else np.nan
            order_m, order_a = both[m].sort_values(ascending=False).index, both["all"].sort_values(ascending=False).index
            rows.append({"density": density, "level": level, "grid": grid, "map": m, "countries": len(both), "spearman_rank_correlation_with_all_roads": rho,
                         "leading_20_countries_shared": len(set(order_m[:20]) & set(order_a[:20])),
                         "countries_over_twice_all_roads": int((both[m] > 2 * both["all"]).sum()), "countries_under_half_all_roads": int((both[m] < 0.5 * both["all"]).sum())})
    ranks = pd.DataFrame(rows)

    frames = []
    for f in sorted((RUN / "countries").glob("*_edges.parquet")):
        e = pd.read_parquet(f)
        e = e[e["density"] == DENSITY]
        if not len(e):
            continue
        e["person_days"] = DAYS * e["closures_per_year"] * e[f"residents_behind_{GRID}"]
        wide = e.pivot_table(index=["level", "edge"], columns="map", values="person_days", aggfunc="first").fillna(0.0)
        behind = e.pivot_table(index=["level", "edge"], columns="map", values=f"residents_behind_{GRID}", aggfunc="first").fillna(0.0).add_prefix("residents_behind_")
        first = e.drop_duplicates(["level", "edge"]).set_index(["level", "edge"])[["iso3", "node_a", "node_b", "tier", "cls", "lon", "lat", "length_km", "minutes", "unpaved", "closures_per_year"]]
        frames.append(first.join(wide.add_prefix("person_days_")).join(behind).reset_index())
    edges = pd.concat(frames, ignore_index=True)
    for m in maps:
        for column in (f"person_days_{m}", f"residents_behind_{m}"):
            edges[column] = edges[column].fillna(0.0) if column in edges else 0.0
    edges["income_group"] = group(edges["iso3"])
    edges["stabilization_cost_usd"] = stabilization_cost(edges["length_km"].to_numpy(float), edges["closures_per_year"].to_numpy(float), edges["income_group"].to_numpy())
    edges.to_parquet(OUT / "isolating_edges_all_population.parquet", index=False)
    lead = edges.sort_values("person_days_all", ascending=False).groupby("level").head(2000)
    lead.to_csv(OUT / "isolating_edges_all_population.csv", index=False)

    overlap, budget = [], []
    for level, part in edges.groupby("level"):
        truth = part["person_days_all"].to_numpy()
        cost = part["stabilization_cost_usd"].to_numpy()
        whole = world[(world["density"] == DENSITY) & (world["grid"] == GRID) & (world["level"] == level)].set_index("map")["person_days"]
        total = float(whole.get("all", truth.sum()))
        major_road = part["tier"].to_numpy() == 0
        order_all = np.argsort(-truth, kind="stable")
        for m in maps + [ELIGIBLE]:
            seen = np.where(major_road, truth, 0.0) if m == ELIGIBLE else part[f"person_days_{m}"].to_numpy()
            on_map = total if m == ELIGIBLE else float(whole.get(m, seen.sum()))
            order = np.argsort(-seen, kind="stable")
            for k in TOP if m != ELIGIBLE else ():
                k_m, k_a = order[:k][seen[order[:k]] > 0], order_all[:k][truth[order_all[:k]] > 0]
                overlap.append({"level": level, "map": m, "leading": k, "stretches_on_map": int((seen > 0).sum()), "shared_with_all_roads": int(len(np.intersect1d(k_m, k_a))),
                                "share_of_map_isolation_on_leading_pct": 100 * seen[k_m].sum() / on_map if on_map > 0 else np.nan,
                                "all_roads_isolation_on_them_pct": 100 * truth[k_m].sum() / total if total > 0 else np.nan,
                                "all_roads_isolation_on_own_leading_pct": 100 * truth[k_a].sum() / total if total > 0 else np.nan})
            ratio = np.where(seen > 0, seen / cost, -1.0)
            by_ratio = np.argsort(-ratio, kind="stable")
            by_ratio = by_ratio[ratio[by_ratio] > 0]
            spent = np.cumsum(cost[by_ratio])
            best_ratio = np.where(truth > 0, truth / cost, -1.0)
            best_order = np.argsort(-best_ratio, kind="stable")
            best_order = best_order[best_ratio[best_order] > 0]
            best_spent = np.cumsum(cost[best_order])
            for b in BUDGETS:
                chosen, best = by_ratio[spent <= b], best_order[best_spent <= b]
                removed, believed, possible = af.EFF_A_CENTRAL * truth[chosen].sum(), af.EFF_A_CENTRAL * seen[chosen].sum(), af.EFF_A_CENTRAL * truth[best].sum()
                budget.append({"level": level, "map": m, "budget_usd_bn": b / 1e9, "stretches_funded": int(len(chosen)), "spent_usd": float(cost[chosen].sum()),
                               "person_days_expected_on_this_map": believed, "person_days_removed_on_all_roads": removed, "person_days_removable_with_all_roads": possible,
                               "cost_of_isolation_person_days": possible - removed, "cost_of_isolation_pct_of_removable": 100 * (possible - removed) / possible if possible > 0 else np.nan,
                               "all_roads_isolation_person_days": total, "removed_pct_of_all_roads_isolation": 100 * removed / total if total > 0 else np.nan,
                               "funded_stretches_with_no_isolation_on_all_roads": int((truth[chosen] == 0).sum()),
                               "spending_on_stretches_with_no_isolation_on_all_roads_usd": float(cost[chosen][truth[chosen] == 0].sum())})
    overlap, budget = pd.DataFrame(overlap), pd.DataFrame(budget)

    detours = gather("*_detours.csv")
    rows = []
    if len(detours):
        detours["income_group"] = group(detours["iso3"])
        at_level = edges[edges["level"] == LEVEL].set_index(["iso3", "edge"])["person_days_major"].rename("person_days_major_map")
        detours = detours.join(at_level, on=["iso3", "edge"])
        detours["person_days_major_map"] = detours["person_days_major_map"].fillna(0.0)
        detours.to_csv(OUT / "detours_for_major_road_stretches.csv", index=False)
        main = detours[detours["person_days_major_map"] >= KEEP_PERSON_DAYS]
        for scope, d in [("World", main)] + [(g, main[main["income_group"] == g]) for g in GROUPS]:
            if not len(d):
                continue
            weight = d["person_days_major_map"]
            found = d["detour_minutes"] > 0
            f = d[found]
            fw = weight[found]
            rows.append({"scope": scope, "stretches": len(d), "no_other_mapped_route_pct": 100 * d["no_alternative_on_all_roads"].mean(),
                         "no_other_mapped_route_pct_weighted_by_person_days": 100 * weight[d["no_alternative_on_all_roads"]].sum() / weight.sum(),
                         "detour_found": int(found.sum()), "detour_beyond_12_hours": int((d["detour_minutes"] < 0).sum()), "not_searched": int(d["detour_minutes"].isna().sum() - d["no_alternative_on_all_roads"].sum()),
                         "median_detour_minutes": f["detour_minutes"].median(), "quartile_1_detour_minutes": f["detour_minutes"].quantile(0.25), "quartile_3_detour_minutes": f["detour_minutes"].quantile(0.75),
                         "detours_over_60_minutes_pct": 100 * (f["detour_minutes"] > 60).mean(), "detours_over_60_minutes_pct_weighted_by_person_days": 100 * fw[f["detour_minutes"] > 60].sum() / fw.sum(),
                         "median_added_minutes": (f["detour_minutes"] - f["minutes"]).median(),
                         "detour_km_unpaved_pct": 100 * f["detour_unpaved_km"].sum() / f["detour_km"].sum(),
                         "detours_with_landslide_hazard_pct": 100 * (f["detour_closures_per_year"] > 0).mean(),
                         "detours_with_more_closures_than_the_stretch_pct": 100 * (f["detour_closures_per_year"] > f["closures_per_year"]).mean()})
    detour_summary = pd.DataFrame(rows)
    detour_summary.to_csv(OUT / "detour_summary.csv", index=False)

    cells = gather("*_cells.csv")
    cells[cells["density"] == DENSITY].to_csv(OUT / "isolation_by_one_degree_cell.csv", index=False)
    gather("*_roads_by_cell.csv").to_csv(OUT / "roads_by_one_degree_cell.csv", index=False)

    ranks.to_csv(OUT / "country_rank_agreement.csv", index=False)
    overlap.to_csv(OUT / "leading_stretch_agreement.csv", index=False)
    budget.to_csv(OUT / "cost_of_isolation.csv", index=False)
    measures_long = pd.concat([split.assign(measure="disconnection"), ranks.assign(measure="country_ranks"), overlap.assign(measure="leading_stretches"),
                               budget.assign(measure="cost_of_isolation"), detour_summary.assign(measure="detours")], ignore_index=True)
    measures_long.insert(0, "measure", measures_long.pop("measure"))
    measures_long.to_csv(OUT / "network_information_measures.csv", index=False)
    pd.Series(numbers, name="value").rename_axis("quantity").to_csv(OUT / "run_totals.csv")
    if len(split):
        print(split[(split["scope"] == "World") & (split["density"] == DENSITY) & (split["grid"] == GRID)].round(1).to_string())
    print(ranks[(ranks["density"] == DENSITY) & (ranks["grid"] == GRID)].round(3).to_string())
    print(budget[budget["budget_usd_bn"] == 1.0].round(1).to_string())
    print(detour_summary.round(1).to_string())


if __name__ == "__main__":
    main()
