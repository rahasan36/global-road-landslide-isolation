"""Global landslide hazard on roads and the isolation of settled population

Tests what is associated with landslide isolation across one-degree cells and
across countries. The unit is the part of a one-degree cell that lies in one
country. Isolation is counted on all mapped roads, in person-days a year per
1,000 residents. The predictors describe the hazard on the roads (expected
closures per 100 km), the form of the network (share of road length with no
other mapped route, road length per resident, share of major roads, share
tagged unpaved), the residents of the cell and the country (income per person
and government effectiveness).

Three readings are given: a two-part regression with standard errors clustered
by country (whether a cell has any isolation, and how much where it has), the
share of variance each group of predictors explains alone and adds to the
others, and a random forest scored on countries held out of the fit.

Usage: isolation_drivers.py PROJECT_FOLDER SUMMARY_FOLDER OUT_FOLDER

Author: Rakibul Ahasan
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GroupKFold

PROJECT, SUMMARY, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
LEVELS = (5000, 25000, 50000, 500000)
MAIN_LEVEL = 50000
MIN_RESIDENTS = 1000.0
ANY = 0.01
ALIAS = {"SDS": "SSD", "PSX": "PSE", "KOS": "XKX", "SAH": "ESH", "SOL": "SOM", "CYN": "CYP"}
GROUPS = {"hazard": ["log_closures_per_100_km"],
          "network": ["no_alternative_share", "log_km_per_1000_residents", "major_road_share", "unpaved_share"],
          "residents": ["log_residents"],
          "country": ["log_gdp_per_person", "government_effectiveness"]}
PREDICTORS = [x for group in GROUPS.values() for x in group]


def cells():
    roads = pd.read_csv(SUMMARY / "roads_by_one_degree_cell.csv")
    wide = roads.groupby(["iso3", "cell"])[["km", "km_no_alternative", "km_unpaved", "closures_per_year"]].sum()
    wide["km_major"] = roads[roads["tier"] == 0].groupby(["iso3", "cell"])["km"].sum()
    wide = wide.fillna(0.0).reset_index()
    iso = pd.read_csv(SUMMARY / "isolation_by_one_degree_cell.csv")
    iso = iso[iso["map"] == "all"]
    covariates = pd.read_csv(PROJECT / "data" / "ancillary" / "country_covariates.csv").set_index("iso3")
    frames = []
    for level in LEVELS:
        t = iso[iso["level"] == level].merge(wide, on=["iso3", "cell"], how="inner")
        t = t[(t["residents"] >= MIN_RESIDENTS) & (t["km"] > 0)].copy()
        key = t["iso3"].map(lambda c: ALIAS.get(c, c))
        t["income_group"] = key.map(covariates["income_group"]).fillna("Unclassified")
        t["log_gdp_per_person"] = np.log(key.map(covariates["gdp_pc_ppp"]))
        t["government_effectiveness"] = key.map(covariates["gov_effectiveness"])
        t["person_days_per_1000_residents"] = 1000.0 * t["person_days"] / t["residents"]
        t["log_closures_per_100_km"] = np.log10(100.0 * t["closures_per_year"] / t["km"] + 1e-4)
        t["no_alternative_share"] = t["km_no_alternative"] / t["km"]
        t["log_km_per_1000_residents"] = np.log10(1000.0 * t["km"] / t["residents"])
        t["major_road_share"] = t["km_major"] / t["km"]
        t["unpaved_share"] = t["km_unpaved"] / t["km"]
        t["log_residents"] = np.log10(t["residents"])
        t["latitude"] = t["cell"] // 360 - 90 + 0.5
        t["longitude"] = t["cell"] % 360 - 180 + 0.5
        frames.append(t)
    return pd.concat(frames, ignore_index=True)


def standardized(t, names):
    x = t[names]
    return (x - x.mean()) / x.std(ddof=0)


def r_squared(y, x):
    return sm.OLS(y, sm.add_constant(x)).fit().rsquared


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    table = cells()
    table.to_csv(OUT / "isolation_drivers_cells.csv", index=False)
    rows = []
    for level in LEVELS:
        t = table[table["level"] == level].dropna(subset=PREDICTORS).reset_index(drop=True)
        y = t["person_days_per_1000_residents"].to_numpy()
        some = y > ANY
        use = [n for n in PREDICTORS if t[n].std() > 0 and t.loc[some, n].std() > 0]
        x = standardized(t, use)
        base = {"level": level, "cells": len(t), "countries": t["iso3"].nunique(), "cells_with_isolation": int(some.sum())}
        logit = sm.Logit(some.astype(float), sm.add_constant(x)).fit(disp=0, cov_type="cluster", cov_kwds={"groups": t["iso3"].to_numpy()})
        xs, ys = standardized(t[some], use), np.log10(y[some])
        ols = sm.OLS(ys, sm.add_constant(xs)).fit(cov_type="cluster", cov_kwds={"groups": t.loc[some, "iso3"].to_numpy()})
        for name in use:
            rows.append(dict(base, reading="any isolation in the cell (logit, per standard deviation)", term=name, estimate=logit.params[name], low_95=logit.conf_int().loc[name, 0], high_95=logit.conf_int().loc[name, 1], p_value=logit.pvalues[name]))
            rows.append(dict(base, reading="log10 person-days per 1,000 residents where isolated (per standard deviation)", term=name, estimate=ols.params[name], low_95=ols.conf_int().loc[name, 0], high_95=ols.conf_int().loc[name, 1], p_value=ols.pvalues[name]))
        rows.append(dict(base, reading="any isolation in the cell (logit, per standard deviation)", term="pseudo R squared", estimate=logit.prsquared))
        rows.append(dict(base, reading="log10 person-days per 1,000 residents where isolated (per standard deviation)", term="R squared", estimate=ols.rsquared))
        full = r_squared(ys, xs)
        for group, listed in GROUPS.items():
            names = [n for n in listed if n in use]
            rest = [n for n in use if n not in names]
            if not names:
                continue
            rows.append(dict(base, reading="variance of log10 person-days per 1,000 residents where isolated", term=f"{group} alone", estimate=r_squared(ys, xs[names])))
            rows.append(dict(base, reading="variance of log10 person-days per 1,000 residents where isolated", term=f"{group} added to the others", estimate=full - r_squared(ys, xs[rest])))
        fixed = pd.get_dummies(t.loc[some, "iso3"], drop_first=True).astype(float).to_numpy()
        rows.append(dict(base, reading="variance of log10 person-days per 1,000 residents where isolated", term="country of the cell alone", estimate=r_squared(ys, fixed)))
        target = np.log10(y + ANY)
        features = t[use].to_numpy()
        groups = t["iso3"].to_numpy()
        predicted = np.zeros(len(t))
        importance = np.zeros(len(use))
        folds = list(GroupKFold(n_splits=5).split(features, target, groups))
        for train, test in folds:
            forest = RandomForestRegressor(n_estimators=300, min_samples_leaf=5, n_jobs=2, random_state=7).fit(features[train], target[train])
            predicted[test] = forest.predict(features[test])
            importance += permutation_importance(forest, features[test], target[test], n_repeats=5, random_state=7, n_jobs=2).importances_mean / len(folds)
        rows.append(dict(base, reading="random forest on countries held out", term="R squared", estimate=1.0 - ((target - predicted) ** 2).sum() / ((target - target.mean()) ** 2).sum()))
        for name, value in zip(use, importance):
            rows.append(dict(base, reading="random forest on countries held out", term=f"loss of R squared when {name} is shuffled", estimate=value))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "isolation_drivers.csv", index=False)
    pd.set_option("display.width", 250)
    print(out[out["level"] == MAIN_LEVEL].drop(columns=["level"]).round(3).to_string())


if __name__ == "__main__":
    main()
