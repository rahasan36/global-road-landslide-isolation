"""Landslide isolation concentrates on single-access mountain roads

Author: Rakibul Ahasan
"""
from __future__ import annotations

import argparse
import json
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
SEED = 20261203
MC_DRAWS = 200

BUDGET_GRID_USD = [
    1.0e8,
    2.5e8,
    5.0e8,
    1.0e9,
    2.0e9,
    3.0e9,
    5.0e9,
    7.5e9,
    1.0e10,
    1.5e10,
    2.0e10,
    3.0e10,
    4.0e10,
    5.0e10,
]

W_EFF_KM = 0.050

HIT_FOOTPRINT_KM = 0.080
DAMAGE_RATIO_CENTRAL = 0.55
BASE_RECON_COST_USD_KM = {
    "motorway": 5.0e6,
    "trunk": 2.0e6,
    "primary": 1.0e6,
}
ROCKS_IG_MULT = {
    "High income": 1.35,
    "Upper middle income": 1.00,
    "Lower middle income": 0.75,
    "Low income": 0.65,
    "Unclassified": 0.90,
}

STAB_COST_USD_KM = {
    "High income": 4.2e6,
    "Upper middle income": 2.6e6,
    "Lower middle income": 1.8e6,
    "Low income": 1.4e6,
    "Unclassified": 2.2e6,
}
EFF_A_CENTRAL = 0.80

FEEDER_COST_USD_KM = {
    "High income": 1.45e6,
    "Upper middle income": 1.00e6,
    "Lower middle income": 0.65e6,
    "Low income": 0.45e6,
    "Unclassified": 0.85e6,
}
BRIDGE_BYPASS_USD = {
    "High income": 18.0e6,
    "Upper middle income": 13.0e6,
    "Lower middle income": 9.0e6,
    "Low income": 6.5e6,
    "Unclassified": 11.0e6,
}
EFF_B_ISO_CENTRAL = 0.95
EFF_B_EAD_CENTRAL = 0.15

DISCOUNT_RATES = {
    "Low income": 0.12,
    "Lower middle income": 0.09,
    "Upper middle income": 0.06,
    "High income": 0.03,
    "Unclassified": 0.07,
}
DESIGN_LIFE_YRS = 20.0

MOUNTAIN_BELT_MAP = {
    "SAS": "Himalaya & South Asia",
    "TIB": "Himalaya & Tibetan Plateau",
    "EAS": "East Asia & Pacific Rim",
    "SEA": "Southeast Asia & Maritime",
    "NWS": "Andes (Northern & Central)",
    "SAM": "Andes (Northern & Central)",
    "SWS": "Andes (Southern)",
    "SCA": "Central America & Caribbean",
    "NCA": "Central America & Caribbean",
    "CAR": "Central America & Caribbean",
    "WNA": "North American Cordillera",
    "NWN": "North American Cordillera",
    "WCE": "Alps & European Mountains",
    "MED": "Mediterranean & Caucasus",
    "WCA": "Central Asia & Iran-Zagros",
    "NEAF": "East African Rift & Highlands",
    "SEAF": "East African Rift & Highlands",
    "NZ": "New Zealand & Oceania",
    "EAU": "New Zealand & Oceania",
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def npv_factor(r: np.ndarray, T: float = DESIGN_LIFE_YRS) -> np.ndarray:
    return np.where(r > 1e-9, (1.0 - np.power(1.0 + r, -T)) / r, T)


def solve_mckp_frontier(
    cost_a: np.ndarray,
    ben_a: np.ndarray,
    ead_a: np.ndarray,
    cost_b: np.ndarray,
    ben_b: np.ndarray,
    ead_b: np.ndarray,
    can_b: np.ndarray,
    budgets: list[float],
    mode: str = "mixed",
):
    n = len(cost_a)
    seg_link = []
    seg_dc = []
    seg_db = []
    seg_de = []
    seg_to = []
    seg_from = []

    for i in range(n):
        opts = [(0, 0.0, 0.0, 0.0)]
        if mode in ("mixed", "mixed_optimal", "stabilize_only", "ead_only") and cost_a[i] > 0 and ben_a[i] > 0:
            opts.append((1, float(cost_a[i]), float(ben_a[i]), float(ead_a[i])))
        if mode in ("mixed", "mixed_optimal", "bypass_only") and can_b[i] and cost_b[i] > 0 and ben_b[i] > 0:
            opts.append((2, float(cost_b[i]), float(ben_b[i]), float(ead_b[i])))
        if len(opts) == 1:
            continue

        opts.sort(key=lambda x: (x[1], -x[2]))

        nd = [opts[0]]
        for o in opts[1:]:
            if o[2] > nd[-1][2] + 1e-12:
                if o[1] <= nd[-1][1] + 1e-9:
                    nd[-1] = o
                else:
                    nd.append(o)

        hull = [nd[0]]
        for o in nd[1:]:
            while len(hull) >= 2:
                c0, b0 = hull[-2][1], hull[-2][2]
                c1, b1 = hull[-1][1], hull[-1][2]
                c2, b2 = o[1], o[2]
                if (b1 - b0) * (c2 - c1) <= (b2 - b1) * (c1 - c0):
                    hull.pop()
                else:
                    break
            hull.append(o)

        for k in range(len(hull) - 1):
            o0, o1 = hull[k], hull[k + 1]
            dc = o1[1] - o0[1]
            db = o1[2] - o0[2]
            de = o1[3] - o0[3]
            if dc > 0 and db > 0:
                seg_link.append(i)
                seg_from.append(o0[0])
                seg_to.append(o1[0])
                seg_dc.append(dc)
                seg_db.append(db)
                seg_de.append(de)

    seg_link = np.asarray(seg_link, dtype=np.int64)
    seg_from = np.asarray(seg_from, dtype=np.int8)
    seg_to = np.asarray(seg_to, dtype=np.int8)
    seg_dc = np.asarray(seg_dc, dtype=np.float64)
    seg_db = np.asarray(seg_db, dtype=np.float64)
    seg_de = np.asarray(seg_de, dtype=np.float64)

    slopes = seg_db / seg_dc
    order = np.argsort(slopes)[::-1]

    seg_link = seg_link[order]
    seg_from = seg_from[order]
    seg_to = seg_to[order]
    seg_dc = seg_dc[order]
    seg_db = seg_db[order]
    seg_de = seg_de[order]

    cum_c = np.cumsum(seg_dc)
    cum_b = np.cumsum(seg_db)
    cum_e = np.cumsum(seg_de)

    curve_rows = []
    states_saved = {}
    choice = np.zeros(n, dtype=np.int8)
    ptr = 0

    for B in budgets:
        while ptr < len(cum_c) and cum_c[ptr] <= B:
            choice[seg_link[ptr]] = seg_to[ptr]
            ptr += 1

        spent = float(cum_c[ptr - 1]) if ptr > 0 else 0.0
        ben_tot = float(cum_b[ptr - 1]) if ptr > 0 else 0.0
        ead_tot = float(cum_e[ptr - 1]) if ptr > 0 else 0.0

        n_a = int((choice == 1).sum())
        n_b = int((choice == 2).sum())
        spend_a = float(cost_a[choice == 1].sum())
        spend_b = float(cost_b[choice == 2].sum())
        curve_rows.append(
            {
                "mode": mode,
                "budget_usd": B,
                "budget_usd_bn": B / 1e9,
                "spent_usd": spent,
                "benefit_avoided": ben_tot,
                "ead_avoided_usd_yr": ead_tot,
                "n_links_stabilize": n_a,
                "n_links_bypass": n_b,
                "n_links_treated": n_a + n_b,
                "spend_stabilize_usd": spend_a,
                "spend_bypass_usd": spend_b,
                "bypass_share_of_treated_pct": 100.0 * n_b / max(n_a + n_b, 1),
                "bypass_share_of_spend_pct": 100.0 * spend_b / max(spend_a + spend_b, 1e-9),
            }
        )
        if B in (1.0e8, 2.5e8, 5.0e8, 1.0e9, 2.0e9, 3.0e9, 5.0e9, 7.5e9, 1.0e10, 1.5e10, 2.0e10, 3.0e10, 4.0e10, 5.0e10):
            states_saved[B] = choice.copy()

    return curve_rows, states_saved


def main() -> int:
    ap = argparse.ArgumentParser(description="Global stabilize-vs-bypass engineering adaptation frontier")
    ap.add_argument("--topo-dir", type=Path, default=REPO / "data" / "processed" / "_topology")
    ap.add_argument("--results-zip", type=Path, default=REPO / "data" / "raw" / "flood_coexposure" / "grfc_processed_results.zip")
    ap.add_argument("--out-dir", type=Path, default=REPO / "data" / "processed" / "_topology")
    ap.add_argument("--parameters", type=Path, default=REPO / "data" / "ancillary" / "isolation_parameters.json")
    args = ap.parse_args()
    global W_EFF_KM
    if args.parameters.exists():
        W_EFF_KM = float(json.loads(args.parameters.read_text())["w_eff_km"])

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    cand = pd.read_parquet(args.topo_dir / "adaptation_candidates.parquet")
    cty_topo = pd.read_csv(args.topo_dir / "country_topology_isolation.csv")

    with zipfile.ZipFile(args.results_zip) as zr:
        ar6 = pd.read_csv(zr.open("data/processed/_ar6/A0_country_ar6_weights.csv"))
    dom_ar6 = (
        ar6.sort_values(["iso3", "weight"], ascending=[True, False])
        .drop_duplicates("iso3")
        .set_index("iso3")["ar6"]
        .to_dict()
    )
    cand["ar6"] = cand["iso3"].map(dom_ar6).fillna("OTHER")
    cand["mountain_region"] = cand["ar6"].map(MOUNTAIN_BELT_MAP).fillna("Other Regions")

    ig = cand["income_group"].fillna("Unclassified").to_numpy()
    cls = cand["cls"].fillna("primary").to_numpy()
    L = cand["length_km"].to_numpy(np.float64)
    dual_rate = cand["dual_rate"].to_numpy(np.float64)
    dual_rk = cand["rf_rate_km"].to_numpy(np.float64) + cand["eq_rate_km"].to_numpy(np.float64)
    is_bridge = cand["is_bridge"].to_numpy(bool)

    lambda_hits = dual_rk * W_EFF_KM
    base_cost_km = np.array([BASE_RECON_COST_USD_KM.get(c, 1.0e6) for c in cls], dtype=np.float64)
    rocks_mult = np.array([ROCKS_IG_MULT.get(g, 0.90) for g in ig], dtype=np.float64)
    recon_cost_km = base_cost_km * rocks_mult

    direct_ead = lambda_hits * HIT_FOOTPRINT_KM * DAMAGE_RATIO_CENTRAL * recon_cost_km

    pd_500k = cand["expected_annual_isolated_person_days"].to_numpy(np.float64)
    pd_hub = cand["expected_annual_hub_person_days"].to_numpy(np.float64)
    has_500k_iso = set(cty_topo.loc[cty_topo["n_large_centers_500k"] > 0, "iso3"])
    is_500k_cty = cand["iso3"].isin(has_500k_iso).to_numpy()
    pd_primary = np.where(is_500k_cty, pd_500k, pd_hub)

    f_active = np.clip(dual_rate / 0.05, 0.05, 0.40)
    L_stab = np.minimum(L, np.maximum(0.20, L * f_active))
    stab_unit = np.array([STAB_COST_USD_KM.get(g, 2.2e6) for g in ig], dtype=np.float64)
    cost_a = L_stab * stab_unit

    L_feeder = np.maximum(1.0, np.minimum(L, 8.0))
    feeder_unit = np.array([FEEDER_COST_USD_KM.get(g, 0.85e6) for g in ig], dtype=np.float64)
    bridge_unit = np.array([BRIDGE_BYPASS_USD.get(g, 11.0e6) for g in ig], dtype=np.float64)
    cost_b_feeder = L_feeder * feeder_unit
    cost_b = np.minimum(cost_b_feeder, bridge_unit)
    uses_bridge_bypass = bridge_unit < cost_b_feeder

    ben_a_pd = EFF_A_CENTRAL * pd_primary
    ben_b_pd = EFF_B_ISO_CENTRAL * pd_primary
    ead_a = EFF_A_CENTRAL * direct_ead
    ead_b = EFF_B_EAD_CENTRAL * direct_ead

    r_disc = np.array([DISCOUNT_RATES.get(g, 0.07) for g in ig], dtype=np.float64)
    pv_fac = npv_factor(r_disc, DESIGN_LIFE_YRS)
    npv_ead_a = ead_a * pv_fac
    npv_ead_b = ead_b * pv_fac

    tot_pd_global = float(pd_primary.sum())
    tot_pd_500k_global = float(pd_500k.sum())
    tot_ead_global = float(direct_ead.sum())
    log(
        f"Loaded {len(cand):,} candidate links ({is_bridge.sum():,} bridges): "
        f"bridge single-cut PD={tot_pd_global:,.0f} (500k={tot_pd_500k_global:,.0f}), "
        f"candidate direct EAD=${tot_ead_global/1e6:,.1f}M/yr"
    )

    rows_mixed, states_mixed = solve_mckp_frontier(
        cost_a, ben_a_pd, ead_a, cost_b, ben_b_pd, ead_b, is_bridge, BUDGET_GRID_USD, mode="mixed_optimal"
    )
    rows_stab, _ = solve_mckp_frontier(
        cost_a, ben_a_pd, ead_a, cost_b, ben_b_pd, ead_b, is_bridge, BUDGET_GRID_USD, mode="stabilize_only"
    )
    rows_byp, _ = solve_mckp_frontier(
        cost_a, ben_a_pd, ead_a, cost_b, ben_b_pd, ead_b, is_bridge, BUDGET_GRID_USD, mode="bypass_only"
    )
    rows_ead, states_ead = solve_mckp_frontier(
        cost_a, ead_a, ead_a, cost_b, ead_b, ead_b, is_bridge, BUDGET_GRID_USD, mode="ead_only"
    )

    all_curve = []
    for r in rows_mixed + rows_stab + rows_byp:
        r["pd_avoided_yr"] = r.pop("benefit_avoided")
        r["pct_global_pd_avoided"] = 100.0 * r["pd_avoided_yr"] / max(tot_pd_global, 1e-9)
        r["pct_global_ead_avoided"] = 100.0 * r["ead_avoided_usd_yr"] / max(tot_ead_global, 1e-9)
        all_curve.append(r)

    for r in rows_ead:
        B = r["budget_usd"]
        r["ead_avoided_usd_yr"] = r.pop("benefit_avoided")
        r["pct_global_ead_avoided"] = 100.0 * r["ead_avoided_usd_yr"] / max(tot_ead_global, 1e-9)
        if B in states_ead:
            ch = states_ead[B]
            pd_av = float(ben_a_pd[ch == 1].sum() + ben_b_pd[ch == 2].sum())
        else:
            pd_av = np.nan
        r["pd_avoided_yr"] = pd_av
        r["pct_global_pd_avoided"] = (
            100.0 * pd_av / max(tot_pd_global, 1e-9) if np.isfinite(pd_av) else np.nan
        )
        all_curve.append(r)

    rng = np.random.default_rng(SEED)
    active_pd_idx = np.nonzero(pd_primary > 0)[0]
    mc_budgets = [1.0e9, 5.0e9, 1.0e10, 2.0e10, 5.0e10]
    mc_pct_pd = {B: np.zeros(MC_DRAWS) for B in mc_budgets}
    mc_byp_share = {B: np.zeros(MC_DRAWS) for B in mc_budgets}

    ca_sub = cost_a[active_pd_idx]
    cb_sub = cost_b[active_pd_idx]
    pd_sub = pd_primary[active_pd_idx]
    ea_sub = direct_ead[active_pd_idx]
    br_sub = is_bridge[active_pd_idx]

    for m in range(MC_DRAWS):
        eff_a_m = rng.triangular(0.70, 0.80, 0.90)
        eff_b_m = rng.triangular(0.90, 0.95, 0.98)
        cm_a = float(np.exp(rng.normal(0.0, 0.15)))
        cm_b = float(np.exp(rng.normal(0.0, 0.15)))
        rows_m, _ = solve_mckp_frontier(
            ca_sub * cm_a,
            eff_a_m * pd_sub,
            eff_a_m * ea_sub,
            cb_sub * cm_b,
            eff_b_m * pd_sub,
            EFF_B_EAD_CENTRAL * ea_sub,
            br_sub,
            mc_budgets,
            mode="mixed_optimal",
        )
        for rm in rows_m:
            B = rm["budget_usd"]
            mc_pct_pd[B][m] = 100.0 * rm["benefit_avoided"] / max(tot_pd_global, 1e-9)
            mc_byp_share[B][m] = rm["bypass_share_of_treated_pct"]

    mc_band_map = {}
    for B in mc_budgets:
        mc_band_map[B] = {
            "pct_pd_p05": float(np.percentile(mc_pct_pd[B], 5)),
            "pct_pd_p50": float(np.percentile(mc_pct_pd[B], 50)),
            "pct_pd_p95": float(np.percentile(mc_pct_pd[B], 95)),
            "bypass_share_p05": float(np.percentile(mc_byp_share[B], 5)),
            "bypass_share_p95": float(np.percentile(mc_byp_share[B], 95)),
        }

    df_curve = pd.DataFrame(all_curve)
    df_curve["mc_pct_pd_p05"] = df_curve.apply(
        lambda r: mc_band_map.get(r["budget_usd"], {}).get("pct_pd_p05", np.nan)
        if r["mode"] == "mixed_optimal"
        else np.nan,
        axis=1,
    )
    df_curve["mc_pct_pd_p95"] = df_curve.apply(
        lambda r: mc_band_map.get(r["budget_usd"], {}).get("pct_pd_p95", np.nan)
        if r["mode"] == "mixed_optimal"
        else np.nan,
        axis=1,
    )
    df_curve.to_csv(args.out_dir / "adaptation_frontier_curve.csv", index=False)

    ch10 = states_mixed[1.0e10]
    ch5 = states_mixed[5.0e9]
    ch20 = states_mixed[2.0e10]

    cand["choice_10b"] = ch10
    cand["cost_a_usd"] = cost_a
    cand["cost_b_usd"] = cost_b
    cand["direct_ead_usd"] = direct_ead
    cand["pd_primary"] = pd_primary
    cand["spend_10b_usd"] = np.where(ch10 == 1, cost_a, np.where(ch10 == 2, cost_b, 0.0))
    cand["pd_avoided_10b"] = np.where(ch10 == 1, ben_a_pd, np.where(ch10 == 2, ben_b_pd, 0.0))
    cand["ead_avoided_10b_usd"] = np.where(ch10 == 1, ead_a, np.where(ch10 == 2, ead_b, 0.0))
    cand["npv_ead_avoided_10b_usd"] = np.where(ch10 == 1, npv_ead_a, np.where(ch10 == 2, npv_ead_b, 0.0))
    cand["spend_5b_usd"] = np.where(ch5 == 1, cost_a, np.where(ch5 == 2, cost_b, 0.0))
    cand["pd_avoided_5b"] = np.where(ch5 == 1, ben_a_pd, np.where(ch5 == 2, ben_b_pd, 0.0))
    cand["spend_20b_usd"] = np.where(ch20 == 1, cost_a, np.where(ch20 == 2, cost_b, 0.0))
    cand["pd_avoided_20b"] = np.where(ch20 == 1, ben_a_pd, np.where(ch20 == 2, ben_b_pd, 0.0))

    cpd_a = np.divide(cost_a, ben_a_pd, out=np.full_like(cost_a, np.inf), where=ben_a_pd > 0)
    cpd_b = np.divide(cost_b, ben_b_pd, out=np.full_like(cost_b, np.inf), where=(is_bridge) & (ben_b_pd > 0))
    cand["bypass_beats_stabilize"] = cpd_b < cpd_a

    cty_rows = []
    for iso, g in cand.groupby("iso3"):
        n_a10 = int((g["choice_10b"] == 1).sum())
        n_b10 = int((g["choice_10b"] == 2).sum())
        sp10 = float(g["spend_10b_usd"].sum())
        pd_tot = float(g["pd_primary"].sum())
        pd_av10 = float(g["pd_avoided_10b"].sum())
        ead_tot = float(g["direct_ead_usd"].sum())
        ead_av10 = float(g["ead_avoided_10b_usd"].sum())
        cty_rows.append(
            {
                "iso3": iso,
                "income_group": str(g["income_group"].iloc[0]),
                "ar6": str(g["ar6"].iloc[0]),
                "mountain_region": str(g["mountain_region"].iloc[0]),
                "n_candidate_links": int(len(g)),
                "n_bridges_exposed": int(g["is_bridge"].sum()),
                "baseline_pd_primary": pd_tot,
                "baseline_direct_ead_usd": ead_tot,
                "spend_5b_usd": float(g["spend_5b_usd"].sum()),
                "pd_avoided_5b": float(g["pd_avoided_5b"].sum()),
                "spend_10b_usd": sp10,
                "pd_avoided_10b": pd_av10,
                "pct_pd_avoided_10b": 100.0 * pd_av10 / pd_tot if pd_tot > 0 else 0.0,
                "ead_avoided_10b_usd": ead_av10,
                "n_stabilize_10b": n_a10,
                "n_bypass_10b": n_b10,
                "bypass_share_10b_pct": 100.0 * n_b10 / max(n_a10 + n_b10, 1),
                "cost_per_pd_avoided_10b_usd": sp10 / pd_av10 if pd_av10 > 0 else np.nan,
                "spend_20b_usd": float(g["spend_20b_usd"].sum()),
                "pd_avoided_20b": float(g["pd_avoided_20b"].sum()),
            }
        )
    df_cty_ad = pd.DataFrame(cty_rows).sort_values("pd_avoided_10b", ascending=False).reset_index(drop=True)
    df_cty_ad.to_csv(args.out_dir / "adaptation_by_country.csv", index=False)

    by_ig = {}
    for grp, g in cand.groupby("income_group"):
        n_a = int((g["choice_10b"] == 1).sum())
        n_b = int((g["choice_10b"] == 2).sum())
        by_ig[str(grp)] = {
            "baseline_pd": float(g["pd_primary"].sum()),
            "spend_10b_usd": float(g["spend_10b_usd"].sum()),
            "pd_avoided_10b": float(g["pd_avoided_10b"].sum()),
            "pct_own_pd_avoided_10b": 100.0 * float(g["pd_avoided_10b"].sum()) / max(float(g["pd_primary"].sum()), 1e-9),
            "n_stabilize_10b": n_a,
            "n_bypass_10b": n_b,
            "bypass_share_10b_pct": 100.0 * n_b / max(n_a + n_b, 1),
        }

    by_reg = {}
    for reg, g in cand.groupby("mountain_region"):
        n_a = int((g["choice_10b"] == 1).sum())
        n_b = int((g["choice_10b"] == 2).sum())
        by_reg[str(reg)] = {
            "baseline_pd": float(g["pd_primary"].sum()),
            "spend_10b_usd": float(g["spend_10b_usd"].sum()),
            "pd_avoided_10b": float(g["pd_avoided_10b"].sum()),
            "pct_own_pd_avoided_10b": 100.0 * float(g["pd_avoided_10b"].sum()) / max(float(g["pd_primary"].sum()), 1e-9),
            "n_stabilize_10b": n_a,
            "n_bypass_10b": n_b,
            "bypass_share_10b_pct": 100.0 * n_b / max(n_a + n_b, 1),
        }

    def pick(mode: str, b_bn: float) -> dict:
        sub = df_curve[(df_curve["mode"] == mode) & (np.isclose(df_curve["budget_usd_bn"], b_bn))]
        return sub.iloc[0].to_dict() if len(sub) else {}

    summary = {
        "seed": SEED,
        "mc_draws": MC_DRAWS,
        "n_candidate_links": int(len(cand)),
        "n_exposed_bridges": int(is_bridge.sum()),
        "n_bridges_with_isolation_pd": int((pd_primary > 0).sum()),
        "global_baseline_bridge_pd_primary": tot_pd_global,
        "global_baseline_bridge_pd_500k": tot_pd_500k_global,
        "global_baseline_candidate_direct_ead_usd": tot_ead_global,
        "share_of_isolating_bridges_where_bypass_beats_stabilize_pct": 100.0
        * float(cand.loc[pd_primary > 0, "bypass_beats_stabilize"].mean())
        if (pd_primary > 0).any()
        else 0.0,
        "share_of_bridges_using_valley_bridge_vs_feeder_pct": 100.0
        * float(uses_bridge_bypass[is_bridge].mean())
        if is_bridge.any()
        else 0.0,
        "checkpoints_mixed_optimal": {
            f"${b_bn:g}B": pick("mixed_optimal", b_bn) for b_bn in [0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0]
        },
        "checkpoints_stabilize_only": {
            f"${b_bn:g}B": pick("stabilize_only", b_bn) for b_bn in [1.0, 5.0, 10.0, 20.0, 50.0]
        },
        "checkpoints_bypass_only": {
            f"${b_bn:g}B": pick("bypass_only", b_bn) for b_bn in [1.0, 5.0, 10.0, 20.0, 50.0]
        },
        "checkpoints_ead_only": {
            f"${b_bn:g}B": pick("ead_only", b_bn) for b_bn in [1.0, 5.0, 10.0, 20.0, 50.0]
        },
        "mc_uncertainty_bands": {f"${B/1e9:g}B": v for B, v in mc_band_map.items()},
        "by_income_group_at_10B": by_ig,
        "by_mountain_region_at_10B": by_reg,
        "top_10_countries_at_10B": df_cty_ad.head(10)[
            [
                "iso3",
                "income_group",
                "spend_10b_usd",
                "pd_avoided_10b",
                "pct_pd_avoided_10b",
                "n_stabilize_10b",
                "n_bypass_10b",
            ]
        ].to_dict(orient="records"),
        "runtime_sec": round(time.time() - t0, 2),
    }

    with open(args.out_dir / "adaptation_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    p5 = pick("mixed_optimal", 5.0)
    p10 = pick("mixed_optimal", 10.0)
    s10 = pick("stabilize_only", 10.0)
    log(
        f"DONE Phase 3a in {summary['runtime_sec']:.1f}s: "
        f"$5B avoids {p5.get('pct_global_pd_avoided', 0):.1f}% PD | "
        f"$10B mixed avoids {p10.get('pct_global_pd_avoided', 0):.1f}% PD "
        f"(vs {s10.get('pct_global_pd_avoided', 0):.1f}% stabilize-only; "
        f"bypass share={p10.get('bypass_share_of_treated_pct', 0):.1f}%)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
