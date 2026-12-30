"""Global landslide hazard on roads and the isolation of settled population

Summarizes the thinning test. A random share of the secondary, tertiary and
local edges was removed from the map of all roads, three times for each share,
and isolation was counted again. The table gives the isolation on each thinned
map against the isolation on the full map, for the world and by income group.

Usage: summarize_thinning.py PROJECT_FOLDER RUN_FOLDER OUT_FOLDER

Author: Rakibul Ahasan
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT, RUN, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
GRID = "landscan_2026"
ALIAS = {"SDS": "SSD", "PSX": "PSE", "KOS": "XKX", "SAH": "ESH", "SOL": "SOM", "CYN": "CYP"}
CLOSURES = ["person_days_major_closures", "person_days_secondary_tertiary_closures", "person_days_local_closures"]
GROUPS = ("High income", "Upper middle income", "Lower middle income", "Low income", "Unclassified")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    covariates = pd.read_csv(PROJECT / "data" / "ancillary" / "country_covariates.csv").set_index("iso3")
    t = pd.concat([pd.read_csv(f) for f in sorted((RUN / "countries").glob("*_totals.csv"))], ignore_index=True)
    t = t[t["grid"] == GRID].copy()
    t["person_days"] = t[CLOSURES].sum(axis=1)
    t["income_group"] = t["iso3"].map(lambda c: covariates["income_group"].get(ALIAS.get(c, c), "Unclassified")).fillna("Unclassified")
    parts = t["map"].str.split("_", expand=True)
    t["share_removed_pct"] = np.where(t["map"] == "all", 0.0, pd.to_numeric(parts[1], errors="coerce"))
    t["draw"] = np.where(t["map"] == "all", 0, pd.to_numeric(parts[2], errors="coerce"))
    t.to_csv(OUT / "thinning_by_country.csv", index=False)
    rows = []
    for scope, part in [("World", t)] + [(g, t[t["income_group"] == g]) for g in GROUPS]:
        if not len(part):
            continue
        for level, p in part.groupby("level"):
            full = p[p["map"] == "all"]
            base, base_people, base_route = full["person_days"].sum(), full["residents_isolated_once_a_year"].sum(), full["residents_with_a_route"].sum()
            for share, q in p[p["map"] != "all"].groupby("share_removed_pct"):
                by_draw = q.groupby("draw")[["person_days", "residents_isolated_once_a_year", "residents_with_a_route", "person_days_major_closures"]].sum()
                rows.append({"scope": scope, "level": level, "countries": p["iso3"].nunique(), "share_of_lower_class_edges_removed_pct": share, "draws": len(by_draw),
                             "person_days_full_map": base, "person_days_thinned_mean": by_draw["person_days"].mean(), "person_days_thinned_low": by_draw["person_days"].min(), "person_days_thinned_high": by_draw["person_days"].max(),
                             "thinned_over_full": by_draw["person_days"].mean() / base if base > 0 else np.nan,
                             "residents_isolated_once_a_year_full_map": base_people, "residents_isolated_once_a_year_thinned_mean": by_draw["residents_isolated_once_a_year"].mean(),
                             "residents_with_a_route_full_map": base_route, "residents_with_a_route_thinned_mean": by_draw["residents_with_a_route"].mean(),
                             "residents_left_without_any_route_pct": 100 * (1 - by_draw["residents_with_a_route"].mean() / base_route) if base_route > 0 else np.nan})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "thinning_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(out[out["level"] == 50000].round(3).to_string())


if __name__ == "__main__":
    main()
