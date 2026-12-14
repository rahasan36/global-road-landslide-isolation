"""Landslide isolation concentrates on single-access mountain roads

Author: Rakibul Ahasan
"""

import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

BASE_URL = "https://raw.githubusercontent.com/mathause/cmip_indices_regional/main"
REPO_URL = "https://github.com/mathause/cmip_indices_regional"
SOURCE = (
    "Hauser, M. (2021) Multi-model-median regional means at warming levels for "
    "selected indices (CMIP6), doi:10.5281/zenodo.4603427, companion to IPCC AR6 "
    "WGI Chapter 11 Tables 11.SM.2 to 11.SM.8 (Seneviratne et al. 2021)"
)
LEVELS = ["1.5", "2.0", "3.0", "4.0"]
REGIONS = [
    "GIC", "NWN", "NEN", "WNA", "CNA", "ENA", "NCA", "SCA", "CAR", "NWS", "NSA",
    "NES", "SAM", "SWS", "SES", "SSA", "NEU", "WCE", "EEU", "MED", "SAH", "WAF",
    "CAF", "NEAF", "SEAF", "WSAF", "ESAF", "MDG", "RAR", "WSB", "ESB", "RFE",
    "WCA", "ECA", "TIB", "EAS", "ARP", "SAS", "SEA", "NAU", "CAU", "EAU", "SAU",
    "NZ", "EAN", "WAN",
]


def remote_path(kind, index):
    return f"indices_{kind}/csv/cmip_indices_{kind}_regional_{index}.csv"


def fetch(data_dir, kind, index):
    rel = remote_path(kind, index)
    local = data_dir / Path(rel).name
    if not local.exists():
        data_dir.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(f"{BASE_URL}/{rel}", local)
    return pd.read_csv(local, comment="#")


def per_model_slopes(models):
    long = models.melt(
        id_vars=["abbrevs", "model", "exp"],
        value_vars=LEVELS,
        var_name="gwl",
        value_name="pct",
    ).dropna(subset=["pct"])
    long["gwl"] = long["gwl"].astype(float)
    long["xy"] = long["gwl"] * long["pct"]
    long["xx"] = long["gwl"] ** 2
    grouped = long.groupby(["abbrevs", "model"])
    sums = grouped[["xy", "xx"]].sum()
    sums["n_levels"] = grouped["gwl"].nunique()
    sums = sums[sums["n_levels"] >= 2]
    sums["slope"] = sums["xy"] / sums["xx"]
    return sums["slope"].reset_index()


def summarize(values):
    return (
        float(np.median(values)),
        float(np.percentile(values, 10)),
        float(np.percentile(values, 90)),
    )


def build_index(data_dir, index):
    median = fetch(data_dir, "multi_model_median", index).set_index("abbrevs")
    models = fetch(data_dir, "all_models_one_ens", index)
    pooled = models.groupby("abbrevs")[LEVELS].median().round(2)
    max_diff = float((pooled.loc[REGIONS] - median.loc[REGIONS, LEVELS]).abs().max().max())
    slopes = per_model_slopes(models)
    tag = index.lower()
    rows = []
    for code in REGIONS:
        name = median.loc[code, "names"]
        s = slopes.loc[slopes["abbrevs"] == code, "slope"].to_numpy()
        med, low, high = summarize(s)
        rows.append(
            {
                "region_code": code,
                "region_name": name,
                "metric": f"{tag}_pct_per_degC",
                "value_median": round(med, 2),
                "value_low": round(low, 2),
                "value_high": round(high, 2),
                "low_high_definition": "10th and 90th percentile across models",
                "n_models": int(len(s)),
                "baseline_or_definition": (
                    f"Percent change in regional mean {index} per degree C of global "
                    "warming relative to 1850-1900. Per model, least-squares slope "
                    "through the origin of percent change against global warming "
                    "level (1.5, 2, 3, 4 C), pooling the SSP runs of that model that "
                    "reach each level, models with at least two levels. Median across "
                    "models computed here from the per-model file."
                ),
                "source": SOURCE,
                "url": f"{REPO_URL}/blob/main/{remote_path('all_models_one_ens', index)}",
            }
        )
        sub = models[models["abbrevs"] == code]
        for level in LEVELS:
            sims = sub[["model", level]].dropna()
            v = sims[level].to_numpy()
            _, low, high = summarize(v)
            rows.append(
                {
                    "region_code": code,
                    "region_name": name,
                    "metric": f"{tag}_pct_change_gwl{level}",
                    "value_median": float(median.loc[code, level]),
                    "value_low": round(low, 2),
                    "value_high": round(high, 2),
                    "low_high_definition": (
                        "10th and 90th percentile across pooled model-scenario simulations"
                    ),
                    "n_models": int(sims["model"].nunique()),
                    "baseline_or_definition": (
                        f"Percent change in regional mean {index} at +{level} C global "
                        "warming relative to 1850-1900. Median as published (pooled "
                        f"over {len(v)} model-scenario simulations, one ensemble member "
                        "per model). Low and high computed here from the per-model file."
                    ),
                    "source": SOURCE,
                    "url": f"{REPO_URL}/blob/main/{remote_path('multi_model_median', index)}",
                }
            )
    return rows, max_diff


def main():
    repo = Path(__file__).resolve().parents[1]
    data_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else repo / "data" / "raw" / "cmip_indices_regional"
    rows = []
    for index in ["Rx1day", "Rx5day"]:
        index_rows, max_diff = build_index(data_dir, index)
        print(f"{index}: max abs difference, pooled median vs published median = {max_diff:.3f}")
        rows.extend(index_rows)
    out = pd.DataFrame(rows)
    out.to_csv(repo / "data" / "ancillary" / "rx1day_scaling_by_ar6_region.csv", index=False)
    print(f"rows written: {len(out)}, regions: {out['region_code'].nunique()}")
    for metric in ["rx1day_pct_per_degC", "rx5day_pct_per_degC", "rx1day_pct_change_gwl2.0"]:
        sel = out[out["metric"] == metric]
        lo = sel.loc[sel["value_median"].idxmin()]
        hi = sel.loc[sel["value_median"].idxmax()]
        print(
            f"{metric}: min {lo['value_median']} ({lo['region_code']}), "
            f"max {hi['value_median']} ({hi['region_code']}), "
            f"median of regions {sel['value_median'].median():.2f}, "
            f"n_models {sel['n_models'].min()} to {sel['n_models'].max()}"
        )


if __name__ == "__main__":
    main()
