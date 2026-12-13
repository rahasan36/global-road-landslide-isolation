"""Landslide isolation concentrates on single-access mountain roads

Author: Rakibul Ahasan
"""
from __future__ import annotations

import json
import math
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Tuple

import esda
import geopandas as gpd
import libpysal
import numpy as np
import openpyxl
import pandas as pd
import statsmodels.api as sm
import yaml
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[1]
ANC_DIR = REPO_ROOT / "data" / "ancillary"
EXP_DIR = REPO_ROOT / "data" / "processed" / "_exposure"
OUT_DIR = REPO_ROOT / "data" / "processed" / "_damage"
NE_SHP = REPO_ROOT / "data" / "figures" / "naturalearth" / "ne_10m_admin_0_countries.shp"

N_MC = 3000
SEED = 20261201

ROAD_CLASSES = [
    "road_motorway",
    "road_trunk",
    "road_primary",
    "road_secondary",
    "road_tertiary",
]
WB_INCOME_GROUPS = [
    "Low income",
    "Lower middle income",
    "Upper middle income",
    "High income",
]

W_EFF_LOW = 0.020
W_EFF_MODE = 0.050
W_EFF_HIGH = 0.120
W_EFF_SENSITIVITY = [0.025, 0.050, 0.100]

COST_SCHEDULES: Dict[str, Dict[str, float]] = {
    "flat": {
        "Low income": 1.00,
        "Lower middle income": 1.00,
        "Upper middle income": 1.00,
        "High income": 1.00,
        "Unclassified": 1.00,
    },
    "rocks_income_graded": {
        "Low income": 0.45,
        "Lower middle income": 0.65,
        "Upper middle income": 0.90,
        "High income": 1.40,
        "Unclassified": 0.65,
    },
    "spread_2x": {
        "Low income": 0.30,
        "Lower middle income": 0.55,
        "Upper middle income": 0.90,
        "High income": 1.80,
        "Unclassified": 0.55,
    },
}


def resolve_nirandjan_xlsx() -> Path:
    candidates = [
        REPO_ROOT / "data" / "ancillary" / "Table_D2_Hazard_Fragility_and_Vulnerability_Curves_V1.1.0.xlsx",
        REPO_ROOT / "data" / "raw" / "vulnerability" / "Table_D2_Hazard_Fragility_and_Vulnerability_Curves_V1.1.0.xlsx",
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(f"Nirandjan vulnerability workbook not found in {candidates}")


def map_curve_to_road_classes(detail: str) -> List[str]:
    d = (detail or "").strip().lower()
    if "motorway" in d:
        return ["road_motorway"]
    if "national" in d:
        return ["road_trunk", "road_primary"]
    if "regional" in d:
        return ["road_primary"]
    if "county" in d or "country" in d:
        return ["road_secondary"]
    if "local" in d or "rural" in d:
        return ["road_tertiary"]
    return list(ROAD_CLASSES)


def parse_nirandjan_landslide_curves(xlsx_path: Path) -> Tuple[pd.DataFrame, Dict[str, Tuple[np.ndarray, np.ndarray]]]:
    wb = openpyxl.load_workbook(xlsx_path, data_only=True)
    ws = wb["L_Categorical"]

    rows = []
    class_curve_entries: Dict[str, List[List[float]]] = {c: [] for c in ROAD_CLASSES}

    for col in range(1, ws.max_column + 1):
        curve_id = ws.cell(1, col).value
        infra = ws.cell(2, col).value
        detail = ws.cell(3, col).value
        if infra is None or "road" not in str(infra).lower():
            continue

        hazard_header = None
        for lc in range(col - 1, max(0, col - 5), -1):
            hv = ws.cell(5, lc).value
            if isinstance(hv, str) and hv.strip() and "damage factor" not in hv.lower():
                hazard_header = hv.strip()
                break

        levels: List[Tuple[str, float]] = []
        for r in range(6, ws.max_row + 1):
            val = ws.cell(r, col).value
            if val is None:
                continue
            try:
                fval = float(val)
            except (TypeError, ValueError):
                continue
            lbl = None
            for lc in range(col - 1, max(0, col - 6), -1):
                lv = ws.cell(r, lc).value
                if isinstance(lv, str) and lv.strip():
                    lbl = lv.strip()
                    break
            levels.append((lbl or f"level_{len(levels) + 1}", fval))

        if not levels:
            continue

        vals = [v for _, v in levels]
        lbls = [l for l, _ in levels]
        n_lvl = len(vals)
        if n_lvl == 1:
            df_central = vals[0]
        elif n_lvl % 2 == 1:
            df_central = vals[n_lvl // 2]
        else:
            df_central = 0.5 * (vals[n_lvl // 2 - 1] + vals[n_lvl // 2])

        assigned = map_curve_to_road_classes(str(detail or ""))
        for cls in assigned:
            class_curve_entries[cls].append(vals)

        rows.append({
            "curve_id": str(curve_id).strip(),
            "excel_col": col,
            "infrastructure_type": str(infra).strip(),
            "detail": str(detail).strip() if detail is not None else "N/A",
            "hazard_header": hazard_header or "Categorical landslide occurrence",
            "level_labels": " | ".join(lbls),
            "damage_factors": " | ".join(f"{v:.4g}" for v in vals),
            "n_levels": n_lvl,
            "df_low": float(min(vals)),
            "df_central": float(df_central),
            "df_high": float(max(vals)),
            "df_mean": float(np.mean(vals)),
            "assigned_classes": ";".join(assigned),
        })

    curves_df = pd.DataFrame(rows)
    assert len(curves_df) == 34, f"Expected 34 road curves in L_Categorical, parsed {len(curves_df)}"

    class_cdfs: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for cls in ROAD_CLASSES:
        curve_list = class_curve_entries[cls]
        k_curves = len(curve_list)
        all_v = []
        all_w = []
        for cvals in curve_list:
            w_each = 1.0 / (k_curves * len(cvals))
            for v in cvals:
                all_v.append(v)
                all_w.append(w_each)
        order = np.argsort(all_v)
        sv = np.array(all_v, dtype=np.float64)[order]
        sw = np.array(all_w, dtype=np.float64)[order]
        cdf = np.cumsum(sw)
        cdf[-1] = 1.0
        class_cdfs[cls] = (sv, cdf)

    return curves_df, class_cdfs


def sample_empirical_cdf(u: np.ndarray, sorted_vals: np.ndarray, cdf: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(cdf, u, side="left")
    idx = np.clip(idx, 0, len(sorted_vals) - 1)
    return sorted_vals[idx]


def triang_ppf(u: np.ndarray, low: float, mode: float, high: float) -> np.ndarray:
    c = (mode - low) / (high - low)
    return stats.triang.ppf(u, c=c, loc=low, scale=high - low)


def load_unit_cost_params() -> Dict[str, Tuple[float, float, float]]:
    params = yaml.safe_load((ANC_DIR / "params.yaml").read_text(encoding="utf-8"))
    uc = params["unit_costs"]
    out = {}
    for cls in ROAD_CLASSES:
        d = uc[cls]
        out[cls] = (float(d["low"]), float(d["mode"]), float(d["high"]))
    return out


def gini_coefficient(x: np.ndarray) -> float:
    arr = np.asarray(x, dtype=np.float64)
    arr = arr[np.isfinite(arr) & (arr >= 0)]
    if len(arr) == 0 or arr.sum() == 0:
        return float("nan")
    arr = np.sort(arr)
    n = len(arr)
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(idx * arr)) / (n * np.sum(arr)) - (n + 1.0) / n)


def lorenz_summary(values: np.ndarray) -> dict:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr) & (arr >= 0)]
    total = float(arr.sum())
    desc = np.sort(arr)[::-1]
    n = len(arr)
    return {
        "n": int(n),
        "gini": round(gini_coefficient(arr), 4),
        "top1_share_pct": round(float(desc[:1].sum() / total * 100.0), 2) if total > 0 else None,
        "top5_share_pct": round(float(desc[:5].sum() / total * 100.0), 2) if total > 0 else None,
        "top10_share_pct": round(float(desc[:10].sum() / total * 100.0), 2) if total > 0 else None,
        "top20_share_pct": round(float(desc[:20].sum() / total * 100.0), 2) if total > 0 else None,
        "top10pct_units_share_pct": round(float(desc[:max(1, int(round(0.1 * n)))].sum() / total * 100.0), 2) if total > 0 else None,
    }


def kruskal_dunn_holm(df: pd.DataFrame, value_col: str, group_col: str = "income_group") -> dict:
    sub = df[[group_col, value_col]].dropna().copy()
    sub = sub[sub[group_col].isin(WB_INCOME_GROUPS)].copy()
    groups = [sub.loc[sub[group_col] == g, value_col].to_numpy(dtype=np.float64) for g in WB_INCOME_GROUPS]
    ns = [len(g) for g in groups]
    n_total = sum(ns)
    k = len(WB_INCOME_GROUPS)

    H, p_kw = stats.kruskal(*groups)
    eps2 = max(0.0, float((H - k + 1) / (n_total - k))) if n_total > k else float("nan")
    eta2_h = float(H / (n_total - 1)) if n_total > 1 else float("nan")

    all_vals = sub[value_col].to_numpy(dtype=np.float64)
    ranks = stats.rankdata(all_vals)
    sub["rank"] = ranks
    _, counts = np.unique(all_vals, return_counts=True)
    tie_corr = np.sum(counts**3 - counts) / (12.0 * (n_total - 1))
    var_base = (n_total * (n_total + 1) / 12.0) - tie_corr

    mean_ranks = {g: float(sub.loc[sub[group_col] == g, "rank"].mean()) for g in WB_INCOME_GROUPS}
    medians = {g: float(sub.loc[sub[group_col] == g, value_col].median()) for g in WB_INCOME_GROUPS}
    iqrs = {
        g: float(
            np.percentile(sub.loc[sub[group_col] == g, value_col], 75)
            - np.percentile(sub.loc[sub[group_col] == g, value_col], 25)
        )
        for g in WB_INCOME_GROUPS
    }
    counts_map = {g: int((sub[group_col] == g).sum()) for g in WB_INCOME_GROUPS}

    pairs = list(combinations(WB_INCOME_GROUPS, 2))
    raw_p = []
    z_vals = []
    for g1, g2 in pairs:
        se = math.sqrt(var_base * (1.0 / counts_map[g1] + 1.0 / counts_map[g2]))
        z = (mean_ranks[g1] - mean_ranks[g2]) / se if se > 0 else 0.0
        p = float(2.0 * stats.norm.sf(abs(z)))
        z_vals.append(z)
        raw_p.append(p)

    m = len(raw_p)
    order = np.argsort(raw_p)
    adj_p = np.zeros(m, dtype=np.float64)
    running_max = 0.0
    for idx_pos, orig_idx in enumerate(order):
        val = min(1.0, raw_p[orig_idx] * (m - idx_pos))
        running_max = max(running_max, val)
        adj_p[orig_idx] = running_max

    row = {
        "metric": value_col,
        "n_total": int(n_total),
        "kw_H": float(H),
        "kw_p": float(p_kw),
        "epsilon2": float(eps2),
        "eta2_H": float(eta2_h),
    }
    for g in WB_INCOME_GROUPS:
        tag = g.lower().replace(" ", "_")
        row[f"n_{tag}"] = counts_map[g]
        row[f"median_{tag}"] = medians[g]
        row[f"iqr_{tag}"] = iqrs[g]
    for (g1, g2), z, p_raw, p_holm in zip(pairs, z_vals, raw_p, adj_p):
        short = {
            "Low income": "LI",
            "Lower middle income": "LMI",
            "Upper middle income": "UMI",
            "High income": "HI",
        }
        pkey = f"{short[g1]}_vs_{short[g2]}"
        row[f"dunn_z_{pkey}"] = float(z)
        row[f"dunn_p_raw_{pkey}"] = float(p_raw)
        row[f"dunn_p_holm_{pkey}"] = float(p_holm)
    return row


def run_hc3_regression(df: pd.DataFrame, model_name: str, y_col: str, x_cols: List[str]) -> List[dict]:
    sub = df[[y_col] + x_cols].replace([np.inf, -np.inf], np.nan).dropna().copy()
    y = sub[y_col].to_numpy(dtype=np.float64)
    X_raw = sub[x_cols].copy()
    X = sm.add_constant(X_raw, has_constant="add")
    fit = sm.OLS(y, X).fit(cov_type="HC3")

    y_sd = float(np.std(y, ddof=1))
    vifs: Dict[str, float] = {}
    X_mat = X_raw.to_numpy(dtype=np.float64)
    for j, col in enumerate(x_cols):
        if len(x_cols) == 1:
            vifs[col] = 1.0
        else:
            other = np.delete(X_mat, j, axis=1)
            other_c = sm.add_constant(other, has_constant="add")
            r2_j = sm.OLS(X_mat[:, j], other_c).fit().rsquared
            vifs[col] = float(1.0 / (1.0 - r2_j)) if r2_j < 1.0 else float("inf")

    ci = fit.conf_int(alpha=0.05)
    rows = []
    for term in fit.params.index:
        beta = float(fit.params[term])
        se = float(fit.bse[term])
        tval = float(fit.tvalues[term])
        pval = float(fit.pvalues[term])
        lo, hi = float(ci.loc[term, 0]), float(ci.loc[term, 1])
        std_beta = float(beta * np.std(sub[term].to_numpy(dtype=np.float64), ddof=1) / y_sd) if term in x_cols and y_sd > 0 else np.nan
        rows.append({
            "model": model_name,
            "dependent_var": y_col,
            "term": term,
            "coef": beta,
            "hc3_se": se,
            "t_stat": tval,
            "p_value": pval,
            "ci95_low": lo,
            "ci95_high": hi,
            "std_beta": std_beta,
            "vif": vifs.get(term, np.nan),
            "n_obs": int(fit.nobs),
            "r2": float(fit.rsquared),
            "adj_r2": float(fit.rsquared_adj),
            "f_stat": float(fit.fvalue) if np.isfinite(fit.fvalue) else np.nan,
            "f_pvalue": float(fit.f_pvalue) if np.isfinite(fit.f_pvalue) else np.nan,
        })
    return rows


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    xlsx_path = resolve_nirandjan_xlsx()
    curves_df, class_cdfs = parse_nirandjan_landslide_curves(xlsx_path)
    curves_df.to_csv(OUT_DIR / "nirandjan_landslide_curves.csv", index=False)
    print(f"Parsed {len(curves_df)} Nirandjan L_Categorical road curves.")

    class_dr_summary = {}
    for cls in ROAD_CLASSES:
        sv, cdf = class_cdfs[cls]
        w = np.diff(np.concatenate([[0.0], cdf]))
        mean_dr = float(np.sum(sv * w))
        med_dr = float(sample_empirical_cdf(np.array([0.5]), sv, cdf)[0])
        p05_dr = float(sample_empirical_cdf(np.array([0.05]), sv, cdf)[0])
        p95_dr = float(sample_empirical_cdf(np.array([0.95]), sv, cdf)[0])
        class_dr_summary[cls] = {
            "n_curves": int(sum(cls in s.split(";") for s in curves_df["assigned_classes"])),
            "mean": round(mean_dr, 4),
            "p05": round(p05_dr, 4),
            "median": round(med_dr, 4),
            "p95": round(p95_dr, 4),
        }
    print("Road class damage factor ensembles:", json.dumps(class_dr_summary, indent=2))

    ce = pd.read_csv(EXP_DIR / "country_exposure.csv")
    cc = pd.read_csv(EXP_DIR / "country_class_exposure.csv")
    tiles = pd.read_csv(EXP_DIR / "tile_landslide.csv")
    cov = pd.read_csv(ANC_DIR / "country_covariates.csv")
    comp = pd.read_csv(ANC_DIR / "completeness_by_country.csv")
    unit_costs = load_unit_cost_params()

    isos = ce["iso3"].tolist()
    n_c = len(isos)
    n_k = len(ROAD_CLASSES)
    iso_to_idx = {iso: i for i, iso in enumerate(isos)}
    cls_to_idx = {c: j for j, c in enumerate(ROAD_CLASSES)}

    rf_mean_mat = np.zeros((n_c, n_k), dtype=np.float64)
    rf_med_mat = np.zeros((n_c, n_k), dtype=np.float64)
    eq_mat = np.zeros((n_c, n_k), dtype=np.float64)
    net_mat = np.zeros((n_c, n_k), dtype=np.float64)

    for _, row in cc.iterrows():
        i = iso_to_idx[row["iso3"]]
        j = cls_to_idx[row["cls"]]
        rf_mean_mat[i, j] = float(row["rf_mean_val_km"])
        rf_med_mat[i, j] = float(row["rf_med_val_km"])
        eq_mat[i, j] = float(row["eq_val_km"])
        net_mat[i, j] = float(row["network_km"])

    income_arr = ce["income_group"].tolist()
    sched_mults = {
        sname: np.array([smap.get(ig, 1.0) for ig in income_arr], dtype=np.float64)
        for sname, smap in COST_SCHEDULES.items()
    }

    print(f"Running {N_MC} Monte Carlo realizations (seed={SEED}) ...")

    u_uc_s = rng.uniform(0.0, 1.0, size=N_MC)
    u_dr_s = rng.uniform(0.0, 1.0, size=N_MC)
    u_w_s = rng.uniform(0.0, 1.0, size=N_MC)
    u_rf_s = rng.uniform(0.0, 1.0, size=N_MC)

    w_eff_s = triang_ppf(u_w_s, W_EFF_LOW, W_EFF_MODE, W_EFF_HIGH)
    uc_s = np.column_stack([
        triang_ppf(u_uc_s, *unit_costs[cls]) for cls in ROAD_CLASSES
    ])
    dr_s = np.column_stack([
        sample_empirical_cdf(u_dr_s, *class_cdfs[cls]) for cls in ROAD_CLASSES
    ])
    unit_loss_s = uc_s * dr_s * w_eff_s[:, None]

    ead_rf_med_s = rf_med_mat @ unit_loss_s.T
    ead_rf_mean_s = rf_mean_mat @ unit_loss_s.T
    ead_rf_s = (1.0 - u_rf_s[None, :]) * ead_rf_med_s + u_rf_s[None, :] * ead_rf_mean_s
    ead_eq_s = eq_mat @ unit_loss_s.T
    ead_tot_s_flat = ead_rf_s + ead_eq_s

    g_rf_med_k = rf_med_mat.sum(axis=0)
    g_rf_mean_k = rf_mean_mat.sum(axis=0)
    g_eq_k = eq_mat.sum(axis=0)
    class_ead_s_flat = (
        ((1.0 - u_rf_s[None, :]) * g_rf_med_k[:, None] + u_rf_s[None, :] * g_rf_mean_k[:, None] + g_eq_k[:, None])
        * unit_loss_s.T
    )

    val_rf_tot_c_s = (1.0 - u_rf_s[None, :]) * rf_med_mat.sum(axis=1)[:, None] + u_rf_s[None, :] * rf_mean_mat.sum(axis=1)[:, None]
    eael_rf_s = val_rf_tot_c_s * w_eff_s[None, :]
    eael_eq_s = eq_mat.sum(axis=1)[:, None] * w_eff_s[None, :]
    eael_tot_s = eael_rf_s + eael_eq_s

    global_mc_shared = ead_tot_s_flat.sum(axis=0)
    global_mc_rf_shared = ead_rf_s.sum(axis=0)
    global_mc_eq_shared = ead_eq_s.sum(axis=0)
    np.save(OUT_DIR / "global_mc_shared.npy", global_mc_shared)

    u_uc_i = rng.uniform(0.0, 1.0, size=(n_c, N_MC))
    u_dr_i = rng.uniform(0.0, 1.0, size=(n_c, N_MC))
    u_w_i = rng.uniform(0.0, 1.0, size=(n_c, N_MC))
    u_rf_i = rng.uniform(0.0, 1.0, size=(n_c, N_MC))

    w_eff_i = triang_ppf(u_w_i, W_EFF_LOW, W_EFF_MODE, W_EFF_HIGH)
    ead_tot_i_flat = np.zeros((n_c, N_MC), dtype=np.float64)
    for j, cls in enumerate(ROAD_CLASSES):
        uc_ij = triang_ppf(u_uc_i, *unit_costs[cls])
        dr_ij = sample_empirical_cdf(u_dr_i, *class_cdfs[cls])
        val_ij = (1.0 - u_rf_i) * rf_med_mat[:, j : j + 1] + u_rf_i * rf_mean_mat[:, j : j + 1] + eq_mat[:, j : j + 1]
        ead_tot_i_flat += val_ij * w_eff_i * uc_ij * dr_ij

    global_mc_indep = ead_tot_i_flat.sum(axis=0)
    np.save(OUT_DIR / "global_mc_indep.npy", global_mc_indep)

    mc_se_mean = float(np.std(global_mc_shared, ddof=1) / math.sqrt(N_MC))
    mc_cv_mean = mc_se_mean / float(np.mean(global_mc_shared))
    print(f"Global EAD (flat, shared): median=${np.median(global_mc_shared)/1e9:.3f}B "
          f"[5-95% shared: ${np.percentile(global_mc_shared,5)/1e9:.3f}B - ${np.percentile(global_mc_shared,95)/1e9:.3f}B; "
          f"indep: ${np.percentile(global_mc_indep,5)/1e9:.3f}B - ${np.percentile(global_mc_indep,95)/1e9:.3f}B], MC CV={mc_cv_mean:.4f}")

    uc_mode_vec = np.array([unit_costs[c][1] for c in ROAD_CLASSES], dtype=np.float64)
    uc_mean_vec = np.array([sum(unit_costs[c]) / 3.0 for c in ROAD_CLASSES], dtype=np.float64)
    dr_mean_vec = np.array([class_dr_summary[c]["mean"] for c in ROAD_CLASSES], dtype=np.float64)

    det_sens = {}
    for w_val in W_EFF_SENSITIVITY:
        eael_rf_mean = float(rf_mean_mat.sum() * w_val)
        eael_rf_med = float(rf_med_mat.sum() * w_val)
        eael_eq = float(eq_mat.sum() * w_val)
        ead_rf_mean_mode = float(((rf_mean_mat.sum(axis=0)) * w_val * uc_mode_vec * dr_mean_vec).sum())
        ead_rf_med_mode = float(((rf_med_mat.sum(axis=0)) * w_val * uc_mode_vec * dr_mean_vec).sum())
        ead_eq_mode = float(((eq_mat.sum(axis=0)) * w_val * uc_mode_vec * dr_mean_vec).sum())
        ead_rf_mean_mean = float(((rf_mean_mat.sum(axis=0)) * w_val * uc_mean_vec * dr_mean_vec).sum())
        ead_eq_mean = float(((eq_mat.sum(axis=0)) * w_val * uc_mean_vec * dr_mean_vec).sum())
        det_sens[f"W_{int(round(w_val*1000))}m"] = {
            "W_eff_km": w_val,
            "eael_rf_mean_km_yr": round(eael_rf_mean, 2),
            "eael_rf_med_km_yr": round(eael_rf_med, 2),
            "eael_eq_km_yr": round(eael_eq, 2),
            "eael_comb_rf_mean_km_yr": round(eael_rf_mean + eael_eq, 2),
            "eael_comb_rf_med_km_yr": round(eael_rf_med + eael_eq, 2),
            "ead_comb_rf_mean_mode_uc_usd": round(ead_rf_mean_mode + ead_eq_mode, 2),
            "ead_comb_rf_med_mode_uc_usd": round(ead_rf_med_mode + ead_eq_mode, 2),
            "ead_comb_rf_mean_mean_uc_usd": round(ead_rf_mean_mean + ead_eq_mean, 2),
            "ead_rf_mean_mode_uc_usd": round(ead_rf_mean_mode, 2),
            "ead_eq_mode_uc_usd": round(ead_eq_mode, 2),
        }

    ead_s_rf_mean_only = (ead_rf_mean_s + ead_eq_s).sum(axis=0)
    ead_s_rf_med_only = (ead_rf_med_s + ead_eq_s).sum(axis=0)

    uc_05 = np.array([triang_ppf(np.array([0.5]), *unit_costs[c])[0] for c in ROAD_CLASSES])
    dr_05 = np.array([sample_empirical_cdf(np.array([0.5]), *class_cdfs[c])[0] for c in ROAD_CLASSES])
    w_05 = float(triang_ppf(np.array([0.5]), W_EFF_LOW, W_EFF_MODE, W_EFF_HIGH)[0])
    val_05_mat = 0.5 * rf_med_mat + 0.5 * rf_mean_mat + eq_mat

    prof_uc = val_05_mat @ (uc_s * dr_05[None, :] * w_05).T
    prof_dr = val_05_mat @ (uc_05[None, :] * dr_s * w_05).T
    base_05_c = (val_05_mat * (uc_05 * dr_05)[None, :]).sum(axis=1)
    prof_w = base_05_c[:, None] * w_eff_s[None, :]
    rf_med_base_c = (rf_med_mat * (uc_05 * dr_05 * w_05)[None, :]).sum(axis=1)
    rf_mean_base_c = (rf_mean_mat * (uc_05 * dr_05 * w_05)[None, :]).sum(axis=1)
    eq_base_c = (eq_mat * (uc_05 * dr_05 * w_05)[None, :]).sum(axis=1)
    prof_rf = (1.0 - u_rf_s[None, :]) * rf_med_base_c[:, None] + u_rf_s[None, :] * rf_mean_base_c[:, None] + eq_base_c[:, None]

    def var_decomp_row(scope: str, tot_draws: np.ndarray, p_uc: np.ndarray, p_dr: np.ndarray, p_w: np.ndarray, p_rf: np.ndarray) -> dict:
        if np.any(tot_draws <= 0):
            return {
                "scope": scope, "var_log_total": np.nan,
                "share_unit_cost_pct": np.nan, "share_damage_ratio_pct": np.nan,
                "share_w_eff_pct": np.nan, "share_rf_freq_model_pct": np.nan,
                "norm_share_unit_cost_pct": np.nan, "norm_share_damage_ratio_pct": np.nan,
                "norm_share_w_eff_pct": np.nan, "norm_share_rf_freq_model_pct": np.nan,
                "sum_first_order_pct": np.nan,
            }
        vt = float(np.var(np.log(tot_draws), ddof=1))
        v_uc = float(np.var(np.log(p_uc), ddof=1))
        v_dr = float(np.var(np.log(p_dr), ddof=1))
        v_w = float(np.var(np.log(p_w), ddof=1))
        v_rf = float(np.var(np.log(p_rf), ddof=1))
        v_sum = v_uc + v_dr + v_w + v_rf
        return {
            "scope": scope,
            "var_log_total": vt,
            "var_unit_cost": v_uc,
            "var_damage_ratio": v_dr,
            "var_w_eff": v_w,
            "var_rf_freq_model": v_rf,
            "share_unit_cost_pct": (v_uc / vt * 100.0) if vt > 0 else np.nan,
            "share_damage_ratio_pct": (v_dr / vt * 100.0) if vt > 0 else np.nan,
            "share_w_eff_pct": (v_w / vt * 100.0) if vt > 0 else np.nan,
            "share_rf_freq_model_pct": (v_rf / vt * 100.0) if vt > 0 else np.nan,
            "norm_share_unit_cost_pct": (v_uc / v_sum * 100.0) if v_sum > 0 else np.nan,
            "norm_share_damage_ratio_pct": (v_dr / v_sum * 100.0) if v_sum > 0 else np.nan,
            "norm_share_w_eff_pct": (v_w / v_sum * 100.0) if v_sum > 0 else np.nan,
            "norm_share_rf_freq_model_pct": (v_rf / v_sum * 100.0) if v_sum > 0 else np.nan,
            "sum_first_order_pct": (v_sum / vt * 100.0) if vt > 0 else np.nan,
        }

    vd_rows = [
        var_decomp_row(
            "GLOBAL",
            global_mc_shared,
            prof_uc.sum(axis=0),
            prof_dr.sum(axis=0),
            prof_w.sum(axis=0),
            prof_rf.sum(axis=0),
        )
    ]
    for i, iso in enumerate(isos):
        if ead_tot_s_flat[i].min() > 0:
            vd_rows.append(
                var_decomp_row(iso, ead_tot_s_flat[i], prof_uc[i], prof_dr[i], prof_w[i], prof_rf[i])
            )
    vd_df = pd.DataFrame(vd_rows)
    vd_countries = vd_df[vd_df["scope"] != "GLOBAL"]
    med_row = {"scope": "COUNTRY_MEDIAN"}
    for col in [c for c in vd_df.columns if c != "scope"]:
        med_row[col] = float(vd_countries[col].median())
    vd_df = pd.concat([vd_df.iloc[:1], pd.DataFrame([med_row]), vd_countries], ignore_index=True)
    vd_df.to_csv(OUT_DIR / "variance_decomposition.csv", index=False)
    print("Global variance decomposition (% of Var(log EAD)):",
          {k: round(float(vd_df.loc[0, k]), 2) for k in ["norm_share_unit_cost_pct", "norm_share_damage_ratio_pct", "norm_share_w_eff_pct", "norm_share_rf_freq_model_pct", "sum_first_order_pct"]})

    c_df = ce.copy()
    c_df["eael_rf_mean_w50_km"] = c_df["rf_mean_val_km"] * W_EFF_MODE
    c_df["eael_rf_med_w50_km"] = c_df["rf_med_val_km"] * W_EFF_MODE
    c_df["eael_eq_w50_km"] = c_df["eq_val_km"] * W_EFF_MODE
    c_df["eael_comb_w50_km"] = c_df["combined_val_km"] * W_EFF_MODE

    c_df["eael_rf_med_km"] = np.median(eael_rf_s, axis=1)
    c_df["eael_eq_med_km"] = np.median(eael_eq_s, axis=1)
    c_df["eael_tot_med_km"] = np.median(eael_tot_s, axis=1)
    c_df["eael_tot_p05_km"] = np.percentile(eael_tot_s, 5, axis=1)
    c_df["eael_tot_p95_km"] = np.percentile(eael_tot_s, 95, axis=1)
    c_df["eael_per_10000km"] = np.where(c_df["network_km"] > 0, c_df["eael_comb_w50_km"] / c_df["network_km"] * 10000.0, 0.0)
    c_df["eael_mc_per_10000km"] = np.where(c_df["network_km"] > 0, c_df["eael_tot_med_km"] / c_df["network_km"] * 10000.0, 0.0)

    for sname, mult in sched_mults.items():
        s_mat = ead_tot_s_flat * mult[:, None]
        i_mat = ead_tot_i_flat * mult[:, None]
        rf_mat_s = ead_rf_s * mult[:, None]
        eq_mat_s = ead_eq_s * mult[:, None]
        c_df[f"ead_med_{sname}"] = np.median(s_mat, axis=1)
        c_df[f"ead_mean_{sname}"] = np.mean(s_mat, axis=1)
        c_df[f"ead_p05_shared_{sname}"] = np.percentile(s_mat, 5, axis=1)
        c_df[f"ead_p95_shared_{sname}"] = np.percentile(s_mat, 95, axis=1)
        c_df[f"ead_p05_indep_{sname}"] = np.percentile(i_mat, 5, axis=1)
        c_df[f"ead_p95_indep_{sname}"] = np.percentile(i_mat, 95, axis=1)
        if sname == "flat":
            c_df["ead_rf_med_flat"] = np.median(rf_mat_s, axis=1)
            c_df["ead_eq_med_flat"] = np.median(eq_mat_s, axis=1)
            c_df["ead_rf_share_flat"] = np.where(
                (c_df["ead_rf_med_flat"] + c_df["ead_eq_med_flat"]) > 0,
                c_df["ead_rf_med_flat"] / (c_df["ead_rf_med_flat"] + c_df["ead_eq_med_flat"]),
                np.nan,
            )

    c_df = c_df.merge(
        cov[["iso3", "gdp_usd", "gdp_pc_ppp", "population", "gov_effectiveness"]],
        on="iso3",
        how="left",
    ).merge(
        comp[["iso3", "grip_km_1_4", "ratio"]].rename(columns={"ratio": "grip_completeness_ratio"}),
        on="iso3",
        how="left",
    )

    for sname in COST_SCHEDULES:
        c_df[f"ead_pct_gdp_{sname}"] = np.where(
            c_df["gdp_usd"] > 0, c_df[f"ead_med_{sname}"] / c_df["gdp_usd"] * 100.0, np.nan
        )
        c_df[f"ead_per_km_{sname}"] = np.where(
            c_df["network_km"] > 0, c_df[f"ead_med_{sname}"] / c_df["network_km"], np.nan
        )
        c_df[f"ead_pc_{sname}"] = np.where(
            c_df["population"] > 0, c_df[f"ead_med_{sname}"] / c_df["population"], np.nan
        )

    c_df["eael_per_10000km_grip_adj"] = np.where(
        c_df["grip_km_1_4"] > 0,
        c_df["eael_comb_w50_km"] / c_df["grip_km_1_4"] * 10000.0,
        np.nan,
    )
    c_df["ead_pct_gdp_flat_grip_adj"] = np.where(
        (c_df["grip_completeness_ratio"] > 0) & c_df["ead_pct_gdp_flat"].notna(),
        c_df["ead_pct_gdp_flat"] / c_df["grip_completeness_ratio"],
        np.nan,
    )
    c_df["eq_share_of_rate"] = np.where(
        c_df["combined_val_km"] > 0, c_df["eq_val_km"] / c_df["combined_val_km"], np.nan
    )

    c_df.to_csv(OUT_DIR / "country_damage.csv", index=False)
    print(f"Saved country_damage.csv ({len(c_df)} rows)")

    cs_rows = []
    for sname, mult in sched_mults.items():
        s_mat = ead_tot_s_flat * mult[:, None]
        i_mat = ead_tot_i_flat * mult[:, None]
        g_s = s_mat.sum(axis=0)
        g_i = i_mat.sum(axis=0)
        g_rf = (ead_rf_s * mult[:, None]).sum(axis=0)
        g_eq = (ead_eq_s * mult[:, None]).sum(axis=0)
        cs_rows.append({
            "schedule": sname,
            "scope": "GLOBAL",
            "n_countries": int(n_c),
            "ead_med_usd": float(np.median(g_s)),
            "ead_mean_usd": float(np.mean(g_s)),
            "ead_p05_shared_usd": float(np.percentile(g_s, 5)),
            "ead_p95_shared_usd": float(np.percentile(g_s, 95)),
            "ead_p05_indep_usd": float(np.percentile(g_i, 5)),
            "ead_p95_indep_usd": float(np.percentile(g_i, 95)),
            "ead_rf_med_usd": float(np.median(g_rf)),
            "ead_eq_med_usd": float(np.median(g_eq)),
            "rf_share_pct": float(np.median(g_rf / g_s) * 100.0),
            "eq_share_pct": float(np.median(g_eq / g_s) * 100.0),
            "median_country_ead_pct_gdp": float(c_df[f"ead_pct_gdp_{sname}"].median()),
            "global_ead_pct_gdp": float(np.median(g_s) / c_df["gdp_usd"].sum() * 100.0),
        })
        for ig in WB_INCOME_GROUPS + ["Unclassified"]:
            idx = np.where(c_df["income_group"].values == ig)[0]
            if len(idx) == 0:
                continue
            ig_s = s_mat[idx].sum(axis=0)
            ig_i = i_mat[idx].sum(axis=0)
            ig_rf = (ead_rf_s[idx] * mult[idx, None]).sum(axis=0)
            ig_eq = (ead_eq_s[idx] * mult[idx, None]).sum(axis=0)
            sub_gdp = c_df.iloc[idx]["gdp_usd"].sum()
            cs_rows.append({
                "schedule": sname,
                "scope": ig,
                "n_countries": int(len(idx)),
                "ead_med_usd": float(np.median(ig_s)),
                "ead_mean_usd": float(np.mean(ig_s)),
                "ead_p05_shared_usd": float(np.percentile(ig_s, 5)),
                "ead_p95_shared_usd": float(np.percentile(ig_s, 95)),
                "ead_p05_indep_usd": float(np.percentile(ig_i, 5)),
                "ead_p95_indep_usd": float(np.percentile(ig_i, 95)),
                "ead_rf_med_usd": float(np.median(ig_rf)),
                "ead_eq_med_usd": float(np.median(ig_eq)),
                "rf_share_pct": float(np.median(ig_rf / ig_s) * 100.0) if np.all(ig_s > 0) else np.nan,
                "eq_share_pct": float(np.median(ig_eq / ig_s) * 100.0) if np.all(ig_s > 0) else np.nan,
                "median_country_ead_pct_gdp": float(c_df.iloc[idx][f"ead_pct_gdp_{sname}"].median()),
                "global_ead_pct_gdp": float(np.median(ig_s) / sub_gdp * 100.0) if sub_gdp > 0 else np.nan,
            })
    cs_df = pd.DataFrame(cs_rows)
    cs_df.to_csv(OUT_DIR / "cost_schedules.csv", index=False)

    test_metrics = [
        "eael_per_10000km",
        "mean_rf_freq",
        "mean_eq_freq",
        "ead_pct_gdp_flat",
        "ead_pct_gdp_rocks_income_graded",
        "ead_pct_gdp_spread_2x",
        "eael_per_10000km_grip_adj",
        "ead_pct_gdp_flat_grip_adj",
    ]
    it_rows = [kruskal_dunn_holm(c_df, m) for m in test_metrics]
    it_df = pd.DataFrame(it_rows)
    it_df.to_csv(OUT_DIR / "income_tests.csv", index=False)

    def safe_log(s: pd.Series) -> np.ndarray:
        arr = s.to_numpy(dtype=np.float64)
        out = np.full_like(arr, np.nan, dtype=np.float64)
        mask = np.isfinite(arr) & (arr > 0)
        out[mask] = np.log(arr[mask])
        return out

    reg_df = c_df.copy()
    reg_df["log_ead_pct_gdp_flat"] = safe_log(reg_df["ead_pct_gdp_flat"])
    reg_df["log_ead_pct_gdp_rocks"] = safe_log(reg_df["ead_pct_gdp_rocks_income_graded"])
    reg_df["log_ead_pct_gdp_spread2x"] = safe_log(reg_df["ead_pct_gdp_spread_2x"])
    reg_df["log_ead_flat"] = safe_log(reg_df["ead_med_flat"])
    reg_df["log_ead_rocks"] = safe_log(reg_df["ead_med_rocks_income_graded"])
    reg_df["log_gdp_pc_ppp"] = safe_log(reg_df["gdp_pc_ppp"])
    reg_df["log_ls_intensity"] = safe_log(reg_df["eael_per_10000km"])
    reg_df["log_network_km"] = safe_log(reg_df["network_km"])
    reg_df["log_grip_ratio"] = safe_log(reg_df["grip_completeness_ratio"])

    x_full = ["log_gdp_pc_ppp", "log_ls_intensity", "log_network_km", "gov_effectiveness", "eq_share_of_rate", "log_grip_ratio"]
    x_nogrip = ["log_gdp_pc_ppp", "log_ls_intensity", "log_network_km", "gov_effectiveness", "eq_share_of_rate"]

    reg_rows: List[dict] = []
    for mname, ycol, xcols in [
        ("burden_flat_full", "log_ead_pct_gdp_flat", x_full),
        ("burden_rocks_full", "log_ead_pct_gdp_rocks", x_full),
        ("burden_spread2x_full", "log_ead_pct_gdp_spread2x", x_full),
        ("burden_flat_nogrip", "log_ead_pct_gdp_flat", x_nogrip),
        ("burden_rocks_nogrip", "log_ead_pct_gdp_rocks", x_nogrip),
        ("ead_flat_full", "log_ead_flat", x_full),
        ("ead_rocks_full", "log_ead_rocks", x_full),
    ]:
        reg_rows.extend(run_hc3_regression(reg_df, mname, ycol, xcols))
    reg_out = pd.DataFrame(reg_rows)
    reg_out.to_csv(OUT_DIR / "burden_regression.csv", index=False)

    ne = gpd.read_file(NE_SHP)
    ne_sub = ne[ne["ADM0_A3"].isin(set(isos))].drop_duplicates("ADM0_A3")[["ADM0_A3", "NAME", "geometry"]].copy()
    centroids_ee = ne_sub.to_crs("EPSG:8857").geometry.centroid
    centroids_wgs = gpd.GeoSeries(centroids_ee, crs="EPSG:8857").to_crs("EPSG:4326")
    ne_sub["lon"] = centroids_wgs.x.values
    ne_sub["lat"] = centroids_wgs.y.values

    lisa_df = c_df[["iso3", "income_group", "network_km", "eael_per_10000km", "ead_pct_gdp_flat", "rf_share_of_rate"]].merge(
        ne_sub[["ADM0_A3", "NAME", "lon", "lat"]].rename(columns={"ADM0_A3": "iso3", "NAME": "name"}),
        on="iso3",
        how="inner",
    ).sort_values("iso3").reset_index(drop=True)
    assert len(lisa_df) == 214, f"Expected 214 countries matched to Natural Earth, got {len(lisa_df)}"

    coords = np.column_stack([lisa_df["lon"].values, lisa_df["lat"].values])
    w_all = libpysal.weights.KNN.from_array(coords, k=8, radius=6371.0)
    w_all.transform = "r"

    lisa_df["log1p_eael_per_10000km"] = np.log1p(lisa_df["eael_per_10000km"].values)

    np.random.seed(SEED)
    mi_int_raw = esda.Moran(lisa_df["eael_per_10000km"].values, w_all, permutations=999)
    np.random.seed(SEED)
    mi_int_log = esda.Moran(lisa_df["log1p_eael_per_10000km"].values, w_all, permutations=999)
    lm_int = esda.Moran_Local(lisa_df["log1p_eael_per_10000km"].values, w_all, permutations=999, seed=SEED)

    quad_map = {1: "HH", 2: "LH", 3: "LL", 4: "HL"}
    lisa_df["moran_I_local_intensity"] = lm_int.Is
    lisa_df["p_sim_intensity"] = lm_int.p_sim
    lisa_df["q_intensity"] = lm_int.q
    lisa_df["lisa_cluster_intensity"] = [
        quad_map[int(q)] if p < 0.05 else "NS" for q, p in zip(lm_int.q, lm_int.p_sim)
    ]

    b_mask = lisa_df["ead_pct_gdp_flat"].notna().values
    b_sub = lisa_df.loc[b_mask].copy()
    b_coords = np.column_stack([b_sub["lon"].values, b_sub["lat"].values])
    w_b = libpysal.weights.KNN.from_array(b_coords, k=8, radius=6371.0)
    w_b.transform = "r"
    y_burden = np.log1p(b_sub["ead_pct_gdp_flat"].values * 1000.0)
    np.random.seed(SEED)
    mi_burden = esda.Moran(y_burden, w_b, permutations=999)
    lm_burden = esda.Moran_Local(y_burden, w_b, permutations=999, seed=SEED)

    lisa_df["moran_I_local_burden"] = np.nan
    lisa_df["p_sim_burden"] = np.nan
    lisa_df["q_burden"] = np.nan
    lisa_df["lisa_cluster_burden"] = "NA"
    lisa_df.loc[b_mask, "moran_I_local_burden"] = lm_burden.Is
    lisa_df.loc[b_mask, "p_sim_burden"] = lm_burden.p_sim
    lisa_df.loc[b_mask, "q_burden"] = lm_burden.q
    lisa_df.loc[b_mask, "lisa_cluster_burden"] = [
        quad_map[int(q)] if p < 0.05 else "NS" for q, p in zip(lm_burden.q, lm_burden.p_sim)
    ]

    r_mask = lisa_df["rf_share_of_rate"].notna().values
    r_coords = np.column_stack([lisa_df.loc[r_mask, "lon"].values, lisa_df.loc[r_mask, "lat"].values])
    w_r = libpysal.weights.KNN.from_array(r_coords, k=8, radius=6371.0)
    w_r.transform = "r"
    np.random.seed(SEED)
    mi_rf_share = esda.Moran(lisa_df.loc[r_mask, "rf_share_of_rate"].values, w_r, permutations=999)

    lisa_df.to_csv(OUT_DIR / "lisa_countries.csv", index=False)

    class_ead_summary = {}
    for j, cls in enumerate(ROAD_CLASSES):
        c_draws = class_ead_s_flat[j]
        share_draws = c_draws / global_mc_shared * 100.0
        class_ead_summary[cls] = {
            "ead_med_usd": round(float(np.median(c_draws)), 2),
            "ead_p05_usd": round(float(np.percentile(c_draws, 5)), 2),
            "ead_p95_usd": round(float(np.percentile(c_draws, 95)), 2),
            "share_of_global_ead_med_pct": round(float(np.median(share_draws)), 2),
        }

    summary = {
        "n_mc": N_MC,
        "seed": SEED,
        "n_nirandjan_road_curves": int(len(curves_df)),
        "w_eff_triangular_km": {"low": W_EFF_LOW, "mode": W_EFF_MODE, "high": W_EFF_HIGH, "mean": round((W_EFF_LOW + W_EFF_MODE + W_EFF_HIGH) / 3.0, 5)},
        "nirandjan_class_damage_factors": class_dr_summary,
        "global_eael_mc": {
            "total_med_km_yr": round(float(np.median(eael_tot_s.sum(axis=0))), 2),
            "total_p05_km_yr": round(float(np.percentile(eael_tot_s.sum(axis=0), 5)), 2),
            "total_p95_km_yr": round(float(np.percentile(eael_tot_s.sum(axis=0), 95)), 2),
            "rf_med_km_yr": round(float(np.median(eael_rf_s.sum(axis=0))), 2),
            "eq_med_km_yr": round(float(np.median(eael_eq_s.sum(axis=0))), 2),
        },
        "global_ead_flat_mc": {
            "median_usd": round(float(np.median(global_mc_shared)), 2),
            "mean_usd": round(float(np.mean(global_mc_shared)), 2),
            "p05_shared_usd": round(float(np.percentile(global_mc_shared, 5)), 2),
            "p95_shared_usd": round(float(np.percentile(global_mc_shared, 95)), 2),
            "p05_indep_usd": round(float(np.percentile(global_mc_indep, 5)), 2),
            "p95_indep_usd": round(float(np.percentile(global_mc_indep, 95)), 2),
            "shared_to_indep_iq90_ratio": round(
                float((np.percentile(global_mc_shared, 95) - np.percentile(global_mc_shared, 5)) /
                      (np.percentile(global_mc_indep, 95) - np.percentile(global_mc_indep, 5))),
                3,
            ),
            "mc_mean_cv": round(mc_cv_mean, 5),
            "rf_med_usd": round(float(np.median(global_mc_rf_shared)), 2),
            "eq_med_usd": round(float(np.median(global_mc_eq_shared)), 2),
            "rf_share_med_pct": round(float(np.median(global_mc_rf_shared / global_mc_shared) * 100.0), 2),
            "eq_share_med_pct": round(float(np.median(global_mc_eq_shared / global_mc_shared) * 100.0), 2),
            "rf_mean_only_med_usd": round(float(np.median(ead_s_rf_mean_only)), 2),
            "rf_med_only_med_usd": round(float(np.median(ead_s_rf_med_only)), 2),
        },
        "global_ead_by_cost_schedule": cs_df[cs_df["scope"] == "GLOBAL"].set_index("schedule")[
            ["ead_med_usd", "ead_p05_shared_usd", "ead_p95_shared_usd", "ead_p05_indep_usd", "ead_p95_indep_usd", "rf_share_pct", "eq_share_pct"]
        ].round(2).to_dict(orient="index"),
        "road_class_ead_flat": class_ead_summary,
        "deterministic_w_eff_sensitivity": det_sens,
        "variance_decomposition_global_pct": {
            "unit_cost": round(float(vd_df.loc[0, "norm_share_unit_cost_pct"]), 2),
            "damage_ratio": round(float(vd_df.loc[0, "norm_share_damage_ratio_pct"]), 2),
            "w_eff": round(float(vd_df.loc[0, "norm_share_w_eff_pct"]), 2),
            "rf_freq_model": round(float(vd_df.loc[0, "norm_share_rf_freq_model_pct"]), 2),
            "raw_sum_first_order_pct": round(float(vd_df.loc[0, "sum_first_order_pct"]), 2),
        },
        "variance_decomposition_country_median_pct": {
            "unit_cost": round(float(vd_df.loc[1, "norm_share_unit_cost_pct"]), 2),
            "damage_ratio": round(float(vd_df.loc[1, "norm_share_damage_ratio_pct"]), 2),
            "w_eff": round(float(vd_df.loc[1, "norm_share_w_eff_pct"]), 2),
            "rf_freq_model": round(float(vd_df.loc[1, "norm_share_rf_freq_model_pct"]), 2),
            "raw_sum_first_order_pct": round(float(vd_df.loc[1, "sum_first_order_pct"]), 2),
        },
        "lorenz_gini": {
            "countries_combined_val_km": lorenz_summary(c_df["combined_val_km"].values),
            "countries_rf_mean_val_km": lorenz_summary(c_df["rf_mean_val_km"].values),
            "countries_eq_val_km": lorenz_summary(c_df["eq_val_km"].values),
            "countries_ead_flat": lorenz_summary(c_df["ead_med_flat"].values),
            "countries_ead_rocks": lorenz_summary(c_df["ead_med_rocks_income_graded"].values),
            "countries_th_material_km": lorenz_summary(c_df["th_material_km"].values),
            "tiles_combined_val_km": lorenz_summary(tiles["combined_val_km"].values),
            "tiles_rf_mean_val_km": lorenz_summary(tiles["rf_mean_val_km"].values),
            "tiles_eq_val_km": lorenz_summary(tiles["eq_val_km"].values),
            "tiles_th_mat_km": lorenz_summary(tiles["th_mat_km"].values),
        },
        "spatial_clustering_k8_999perm": {
            "intensity_raw_moran_I": round(float(mi_int_raw.I), 4),
            "intensity_raw_p_sim": round(float(mi_int_raw.p_sim), 4),
            "intensity_log1p_moran_I": round(float(mi_int_log.I), 4),
            "intensity_log1p_p_sim": round(float(mi_int_log.p_sim), 4),
            "intensity_log1p_z_sim": round(float(mi_int_log.z_sim), 3),
            "intensity_lisa_counts": lisa_df["lisa_cluster_intensity"].value_counts().to_dict(),
            "intensity_HH_iso3": sorted(lisa_df.loc[lisa_df["lisa_cluster_intensity"] == "HH", "iso3"].tolist()),
            "burden_log1p_moran_I": round(float(mi_burden.I), 4),
            "burden_log1p_p_sim": round(float(mi_burden.p_sim), 4),
            "burden_log1p_z_sim": round(float(mi_burden.z_sim), 3),
            "burden_lisa_counts": lisa_df["lisa_cluster_burden"].value_counts().to_dict(),
            "burden_HH_iso3": sorted(lisa_df.loc[lisa_df["lisa_cluster_burden"] == "HH", "iso3"].tolist()),
            "rf_share_moran_I": round(float(mi_rf_share.I), 4),
            "rf_share_p_sim": round(float(mi_rf_share.p_sim), 4),
        },
        "top15_countries_by_ead_flat": c_df.nlargest(15, "ead_med_flat")[
            ["iso3", "income_group", "ead_med_flat", "ead_p05_shared_flat", "ead_p95_shared_flat", "ead_rf_share_flat", "ead_pct_gdp_flat", "trigger_regime"]
        ].round(4).to_dict(orient="records"),
        "top15_countries_by_ead_pct_gdp_flat": c_df.dropna(subset=["ead_pct_gdp_flat"]).nlargest(15, "ead_pct_gdp_flat")[
            ["iso3", "income_group", "ead_med_flat", "ead_pct_gdp_flat", "ead_pct_gdp_rocks_income_graded", "eael_per_10000km", "trigger_regime"]
        ].round(5).to_dict(orient="records"),
    }

    with open(OUT_DIR / "damage_mc_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\nSaved Phase 3b outputs to:", OUT_DIR)
    for fn in [
        "nirandjan_landslide_curves.csv",
        "country_damage.csv",
        "damage_mc_summary.json",
        "global_mc_shared.npy",
        "global_mc_indep.npy",
        "variance_decomposition.csv",
        "cost_schedules.csv",
        "income_tests.csv",
        "burden_regression.csv",
        "lisa_countries.csv",
    ]:
        p = OUT_DIR / fn
        if fn.endswith(".csv"):
            n = len(pd.read_csv(p))
            print(f"  {fn}: {n} rows ({p.stat().st_size:,} bytes)")
        elif fn.endswith(".npy"):
            arr = np.load(p)
            print(f"  {fn}: shape={arr.shape}, dtype={arr.dtype} ({p.stat().st_size:,} bytes)")
        else:
            print(f"  {fn}: ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
