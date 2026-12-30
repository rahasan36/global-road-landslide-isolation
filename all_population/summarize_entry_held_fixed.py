"""Global landslide hazard on roads and the isolation of settled population

Summarizes the run of the map all_roads_major_entry. That map keeps the
residents, their entry nodes and the destinations of the major-road map and
lets them travel on all mapped roads. Isolation from closures of major roads on
it is the part of the major-road estimate that no other mapped route removes,
with the entry point held fixed. The table sets it beside total disconnection
as counted with residents attached to the nearest node of all mapped roads.

Usage: summarize_entry_held_fixed.py RUN_FOLDER OUT_FOLDER SUMMARY_FOLDER [SUMMARY_FOLDER ...]

Author: Rakibul Ahasan
"""
import sys
from pathlib import Path

import pandas as pd

RUN, OUT = Path(sys.argv[1]), Path(sys.argv[2])
SUMMARIES = [Path(x) for x in sys.argv[3:]]
ENTRY = "all_roads_major_entry"
GROUPS = ("High income", "Upper middle income", "Lower middle income", "Low income", "Unclassified")
CLOSURES = ["person_days_major_closures", "person_days_secondary_tertiary_closures", "person_days_local_closures"]
KEYS = ["density", "level", "grid"]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    main_run = pd.concat([pd.read_csv(f / "isolation_all_population_by_country.csv") for f in SUMMARIES], ignore_index=True)
    main_run = main_run.drop_duplicates(["iso3", "map"] + KEYS)
    income = main_run.drop_duplicates("iso3").set_index("iso3")["income_group"]
    held = pd.concat([pd.read_csv(f) for f in sorted((RUN / "countries").glob("*_totals.csv")) if f.stat().st_size > 5], ignore_index=True)
    held = held[held["map"] == ENTRY]
    held["income_group"] = held["iso3"].map(income).fillna("Unclassified")
    held.to_csv(OUT / "entry_held_fixed_by_country.csv", index=False)
    main_run = main_run[main_run["iso3"].isin(held["iso3"])]

    rows = []
    for scope in ("World",) + GROUPS:
        m = main_run if scope == "World" else main_run[main_run["income_group"] == scope]
        h = held if scope == "World" else held[held["income_group"] == scope]
        major = m[m["map"] == "major"].groupby(KEYS)[["person_days", "residents_with_a_route"]].sum()
        every = m[m["map"] == "all"].groupby(KEYS)["person_days_major_closures"].sum()
        fixed = h.groupby(KEYS)[CLOSURES + ["residents_with_a_route"]].sum()
        for key in fixed.index:
            if key not in major.index or key not in every.index:
                continue
            a, b, c = major.at[key, "person_days"], every.at[key], fixed.at[key, "person_days_major_closures"]
            rows.append(dict(zip(KEYS, key), scope=scope, countries=int(h["iso3"].nunique()), major_road_map_person_days=a, totally_disconnected_person_days=b,
                             secondary_access_share_pct=100 * (a - b) / a if a > 0 else float("nan"),
                             disconnected_with_entry_held_fixed_person_days=c,
                             other_route_share_with_entry_held_fixed_pct=100 * (a - c) / a if a > 0 else float("nan"),
                             minor_road_closures_with_entry_held_fixed_person_days=fixed.at[key, CLOSURES[1]] + fixed.at[key, CLOSURES[2]],
                             residents_with_a_route_on_major_road_map=major.at[key, "residents_with_a_route"],
                             residents_counted_with_entry_held_fixed=fixed.at[key, "residents_with_a_route"]))
    table = pd.DataFrame(rows)[["scope"] + KEYS + [c for c in rows[0] if c not in KEYS and c != "scope"]]
    table.to_csv(OUT / "secondary_access_with_entry_held_fixed.csv", index=False)
    show = table[(table["density"] == "density_1500") & (table["level"] == 50000)]
    print(show.drop(columns=["density", "level"]).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
