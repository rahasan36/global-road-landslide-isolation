"""Global landslide hazard on roads and the isolation of settled population

Compares the isolation estimated on another road map (GRIP4, or an earlier
state of the main map) with the estimate on the main road map, country by
country. It reports the road length each map holds, the isolation each map
gives for the same residents and destinations, the agreement of country ranks
and the cost of isolation: the isolation a fixed budget fails to remove when
stretches are ranked on the other map. A stretch funded on the other map
removes the isolation of the main-map stretches within 500 m of it.

Usage: compare_road_maps.py PROJECT_FOLDER MAIN_SUMMARY_FOLDER OTHER_SUMMARY_FOLDER OUT_FOLDER LABEL

Author: Rakibul Ahasan
"""
import ast
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

PROJECT, MAIN, OTHER, OUT, LABEL = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), sys.argv[5]
sys.path.insert(0, str(PROJECT / "topology"))
import adaptation_frontier as af  # noqa: E402

GRID, DENSITY = "landscan_2026", "density_1500"
BUDGETS = (1.0e8, 2.5e8, 5.0e8, 1.0e9, 2.0e9, 5.0e9, 1.0e10)
MATCH_KM = 0.5
EARTH_KM = 6371.0088
GROUPS = ("High income", "Upper middle income", "Lower middle income", "Low income", "Unclassified")


def xyz(lon, lat):
    lon, lat = np.radians(np.asarray(lon, float)), np.radians(np.asarray(lat, float))
    return np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)]) * EARTH_KM


def notes(folder):
    t = pd.read_csv(folder / "run_notes_by_country.csv")
    t = t[t["status"] == "ok"].set_index("iso3")
    tiers = t["km_by_tier"].map(ast.literal_eval)
    out = pd.DataFrame({"km": t["km"], "km_major": tiers.map(lambda x: x[0]), "km_secondary_tertiary": tiers.map(lambda x: x[1]), "km_local": tiers.map(lambda x: x[2])})
    if "km_outside_largest_connected_part" in t:
        out["km_outside_largest_connected_part"] = t["km_outside_largest_connected_part"]
    return out


def totals(folder):
    t = pd.read_csv(folder / "isolation_all_population_by_country.csv")
    t = t[(t["grid"] == GRID) & (t["density"] == DENSITY) & (t["map"] == "all")]
    return t.set_index(["iso3", "level"])[["income_group", "person_days", "residents_isolated_once_a_year", "residents_attached", "residents_with_a_route"]]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    km = notes(MAIN).join(notes(OTHER), how="inner", lsuffix="_main", rsuffix=f"_{LABEL}")
    both = totals(MAIN).join(totals(OTHER).drop(columns="income_group"), how="inner", lsuffix="_main", rsuffix=f"_{LABEL}").reset_index()
    both = both.merge(km, left_on="iso3", right_index=True, how="left")
    both.to_csv(OUT / f"{LABEL}_against_main_by_country.csv", index=False)

    rows = []
    for level, part in both.groupby("level"):
        for scope, p in [("World", part)] + [(g, part[part["income_group"] == g]) for g in GROUPS]:
            if len(p) < 1:
                continue
            a, b = p["person_days_main"], p[f"person_days_{LABEL}"]
            seen = (a > 0) | (b > 0)
            rows.append({"level": level, "scope": scope, "countries": len(p), "road_km_main": p["km_main"].sum(), f"road_km_{LABEL}": p[f"km_{LABEL}"].sum(),
                         f"{LABEL}_km_over_main_km": p[f"km_{LABEL}"].sum() / p["km_main"].sum(),
                         f"median_country_{LABEL}_km_over_main_km": (p[f"km_{LABEL}"] / p["km_main"]).median(),
                         f"{LABEL}_km_outside_largest_connected_part_pct": 100 * p.get(f"km_outside_largest_connected_part_{LABEL}", p.get("km_outside_largest_connected_part", pd.Series(np.nan, index=p.index))).sum() / p[f"km_{LABEL}"].sum(),
                         "person_days_main": a.sum(), f"person_days_{LABEL}": b.sum(), f"{LABEL}_over_main": b.sum() / a.sum() if a.sum() > 0 else np.nan,
                         f"median_country_{LABEL}_over_main": (b[a > 0] / a[a > 0]).median(),
                         "residents_isolated_once_a_year_main": p["residents_isolated_once_a_year_main"].sum(), f"residents_isolated_once_a_year_{LABEL}": p[f"residents_isolated_once_a_year_{LABEL}"].sum(),
                         "spearman_rank_correlation": spearmanr(a[seen], b[seen])[0] if seen.sum() > 2 else np.nan,
                         "countries_over_twice_main": int((b > 2 * a).sum()), "countries_under_half_main": int((b < 0.5 * a).sum())})
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / f"{LABEL}_against_main.csv", index=False)

    countries = set(both["iso3"])
    main_edges = pd.read_parquet(MAIN / "isolating_edges_all_population.parquet", columns=["level", "iso3", "lon", "lat", "person_days_all", "stabilization_cost_usd", "income_group"])
    other_edges = pd.read_parquet(OTHER / "isolating_edges_all_population.parquet", columns=["level", "iso3", "lon", "lat", "length_km", "person_days_all", "stabilization_cost_usd", "income_group"])
    main_edges, other_edges = main_edges[main_edges["iso3"].isin(countries) & (main_edges["person_days_all"] > 0)], other_edges[other_edges["iso3"].isin(countries) & (other_edges["person_days_all"] > 0)]
    rows = []
    for level in sorted(set(main_edges["level"]) & set(other_edges["level"])):
        m, o = main_edges[main_edges["level"] == level].reset_index(drop=True), other_edges[other_edges["level"] == level].reset_index(drop=True)
        truth, cost_m = m["person_days_all"].to_numpy(), m["stabilization_cost_usd"].to_numpy()
        seen, cost_o = o["person_days_all"].to_numpy(), o["stabilization_cost_usd"].to_numpy()
        best = np.argsort(-truth / cost_m, kind="stable")
        best_spent = np.cumsum(cost_m[best])
        order = np.argsort(-seen / cost_o, kind="stable")
        spent = np.cumsum(cost_o[order])
        tree = cKDTree(xyz(m["lon"], m["lat"]))
        points = xyz(o["lon"], o["lat"])
        reach = 2.0 * EARTH_KM * np.sin((MATCH_KM + o["length_km"].to_numpy(float) / 2.0) / (2.0 * EARTH_KM))
        for b in BUDGETS:
            chosen = order[spent <= b]
            near = tree.query_ball_point(points[chosen], reach[chosen])
            hit = np.unique(np.concatenate([np.asarray(x, np.int64) for x in near])) if len(chosen) else np.zeros(0, np.int64)
            without = int(sum(len(x) == 0 for x in near))
            possible = af.EFF_A_CENTRAL * truth[best[best_spent <= b]].sum()
            removed = af.EFF_A_CENTRAL * truth[hit].sum()
            rows.append({"level": level, "ranked_on": LABEL, "budget_usd_bn": b / 1e9, "stretches_funded": int(len(chosen)), "spent_usd": float(cost_o[chosen].sum()),
                         f"person_days_expected_on_{LABEL}": af.EFF_A_CENTRAL * seen[chosen].sum(), "person_days_removed_on_main_map": removed, "person_days_removable_on_main_map": possible,
                         "cost_of_isolation_person_days": possible - removed, "cost_of_isolation_pct_of_removable": 100 * (possible - removed) / possible if possible > 0 else np.nan,
                         "funded_stretches_with_no_main_map_isolation_nearby": without, "median_km_of_funded_stretches": float(np.median(o["length_km"].to_numpy()[chosen])) if len(chosen) else np.nan,
                         "spending_on_them_usd": float(cost_o[chosen][[len(x) == 0 for x in near]].sum()) if len(chosen) else 0.0,
                         "main_map_isolation_person_days": float(truth.sum())})
    budget = pd.DataFrame(rows)
    budget.to_csv(OUT / f"cost_of_isolation_ranked_on_{LABEL}.csv", index=False)
    pd.set_option("display.width", 300)
    pd.set_option("display.max_columns", 40)
    print(summary[summary["level"] == 50000].round(3).to_string())
    print(budget[budget["budget_usd_bn"] == 1.0].round(1).to_string())


if __name__ == "__main__":
    main()
