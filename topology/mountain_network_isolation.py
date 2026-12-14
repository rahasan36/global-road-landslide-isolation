"""Landslide isolation concentrates on single-access mountain roads

Author: Rakibul Ahasan
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import time
import zipfile
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[1]
SEED = 20261202
MIN_NODES = 50
MIN_CENTERS = 2
MAX_CENTERS = 10**9
ROUTE_SOURCES = 150
MAX_EDGES = 3_500_000
MAX_ATTACH_KM = 25.0
MAX_ATTACH_DEG = MAX_ATTACH_KM / 111.32
LARGE_CENTER_POP = 500_000.0
MC_DRAWS = 100

W_EFF_KM = 0.050
W_EFF_SENS = {"low_25m": 0.025, "base_50m": 0.050, "high_100m": 0.100}

MULT_10YR = 5.0
MULT_50YR = 15.0

CLEARANCE_DAYS = {
    "High income": 3.0,
    "Upper middle income": 6.0,
    "Lower middle income": 12.0,
    "Low income": 21.0,
}
DEFAULT_CLEARANCE_DAYS = 10.0
CLEARANCE_LOW_MULT = 0.50
CLEARANCE_HIGH_MULT = 1.75

UCDB_TO_NE = {"SSD": "SDS", "XKO": "KOS", "PSE": "PSX", "ESH": "SAH"}
CLASS_TO_MH7 = {
    "motorway": "road_motorway",
    "trunk": "road_trunk",
    "primary": "road_primary",
    "secondary": "road_secondary",
    "tertiary": "road_tertiary",
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_income_groups(code_zip: Path, results_zip: Path) -> tuple[dict[str, str], pd.DataFrame]:
    ig: dict[str, str] = {}
    with zipfile.ZipFile(code_zip) as zc:
        cov = pd.read_csv(
            zc.open("global-road-flood-coexposure/data/external/country_covariates.csv")
        )
        for row in cov.itertuples(index=False):
            if isinstance(row.income_group, str) and row.income_group.strip():
                ig[str(row.iso3).strip()] = row.income_group.strip()
        raw_ig = yaml.safe_load(
            zc.open("global-road-flood-coexposure/config/income_groups.yaml").read()
        )
        if isinstance(raw_ig, dict):
            for k, v in raw_ig.items():
                if isinstance(v, str) and v in CLEARANCE_DAYS:
                    ig[str(k)] = v
                elif isinstance(v, dict):
                    for kk, vv in v.items():
                        if isinstance(vv, str) and vv in CLEARANCE_DAYS:
                            ig[str(kk)] = vv
                elif isinstance(v, list) and k in CLEARANCE_DAYS:
                    for iso in v:
                        ig[str(iso)] = k

    with zipfile.ZipFile(results_zip) as zr:
        rq = pd.read_csv(zr.open("data/processed/_rq/country_rq.csv"))
        for row in rq[["iso3", "income_group"]].dropna().itertuples(index=False):
            if str(row.iso3) not in ig and str(row.income_group) in CLEARANCE_DAYS:
                ig[str(row.iso3)] = str(row.income_group)
    return ig, cov


def load_urban_centers(results_zip: Path) -> pd.DataFrame:
    with zipfile.ZipFile(results_zip) as zr:
        uc = pd.read_csv(zr.open("data/processed/_lcu/U1_urban_centers.csv"))
    uc = uc[["uc_id", "name", "iso3", "p15", "x", "y"]].copy()
    uc["iso3"] = uc["iso3"].astype(str).replace(UCDB_TO_NE)
    uc["p15"] = pd.to_numeric(uc["p15"], errors="coerce").fillna(0.0)
    uc["x"] = pd.to_numeric(uc["x"], errors="coerce")
    uc["y"] = pd.to_numeric(uc["y"], errors="coerce")
    uc = uc[np.isfinite(uc["x"]) & np.isfinite(uc["y"]) & (uc["p15"] > 0)].reset_index(drop=True)
    log(f"Loaded {len(uc):,} urban centers across {uc['iso3'].nunique()} countries")
    return uc


def load_tile_boxes(tile_geojson: Path) -> tuple[np.ndarray, np.ndarray]:
    with open(tile_geojson, "r", encoding="utf-8") as f:
        gj = json.load(f)
    tids = []
    boxes = []
    for feat in gj["features"]:
        tid = int(feat["properties"]["id"])
        coords = np.asarray(feat["geometry"]["coordinates"][0], dtype=np.float64)
        tids.append(tid)
        boxes.append([coords[:, 0].min(), coords[:, 1].min(), coords[:, 0].max(), coords[:, 1].max()])
    return np.asarray(tids, dtype=np.int32), np.asarray(boxes, dtype=np.float64)


def map_midpoints_to_tiles(
    mx: np.ndarray,
    my: np.ndarray,
    tids: np.ndarray,
    boxes: np.ndarray,
) -> np.ndarray:
    cx = 0.5 * (boxes[:, 0] + boxes[:, 2])
    cy = 0.5 * (boxes[:, 1] + boxes[:, 3])
    tree = cKDTree(np.column_stack([cx, cy]))
    _, idx = tree.query(np.column_stack([mx, my]), k=4)
    out = np.full(len(mx), -1, dtype=np.int32)
    eps = 1e-3
    for k in range(4):
        need = out < 0
        if not need.any():
            break
        cand = idx[need, k]
        inside = (
            (mx[need] >= boxes[cand, 0] - eps)
            & (mx[need] <= boxes[cand, 2] + eps)
            & (my[need] >= boxes[cand, 1] - eps)
            & (my[need] <= boxes[cand, 3] + eps)
        )
        hit = np.nonzero(need)[0][inside]
        out[hit] = tids[cand[inside]]
    still = out < 0
    if still.any():
        out[still] = tids[idx[still, 0]]
    return out


def load_landslide_rates(mh7_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    b7_files = sorted(mh7_dir.glob("b7_*.parquet"))
    if not b7_files:
        raise FileNotFoundError(f"No b7_*.parquet files found in {mh7_dir}")

    parts = []
    for f in b7_files:
        tid = int(f.stem.split("_")[1])
        df = pd.read_parquet(f)
        df = df[(df["hazard"] == "landslide") & (df["layer"].isin(["rf_mean", "rf_median", "eq"]))].copy()
        if len(df):
            df["tile_id"] = np.int32(tid)
            parts.append(df)
    ls = pd.concat(parts, ignore_index=True)

    tot_all = ls.groupby(["tile_id", "iso3", "cls", "layer"], as_index=False)["km"].sum()
    tot_all = tot_all.rename(columns={"km": "tot_km"})

    pos = ls[ls["band"] > 0].groupby(["tile_id", "iso3", "cls", "layer"], as_index=False).agg(
        cov_km=("km", "sum"),
        val_km=("val_km", "sum"),
    )
    m = tot_all.merge(pos, on=["tile_id", "iso3", "cls", "layer"], how="left")
    m["cov_km"] = m["cov_km"].fillna(0.0)
    m["val_km"] = m["val_km"].fillna(0.0)
    m["rate"] = np.where(m["tot_km"] > 0, m["val_km"] / m["tot_km"], 0.0)

    piv = m.pivot_table(
        index=["tile_id", "iso3", "cls"],
        columns="layer",
        values="rate",
        fill_value=0.0,
    ).reset_index()
    for col in ("rf_mean", "rf_median", "eq"):
        if col not in piv.columns:
            piv[col] = 0.0
    km_cell = m.groupby(["tile_id", "iso3", "cls"], as_index=False)["tot_km"].max()
    tile_rates = piv.merge(km_cell, on=["tile_id", "iso3", "cls"], how="left")
    tile_rates = tile_rates.rename(
        columns={
            "rf_mean": "lambda_rf_mean",
            "rf_median": "lambda_rf_med",
            "eq": "lambda_eq",
            "tot_km": "cell_km",
        }
    )

    cty = m.groupby(["iso3", "cls", "layer"], as_index=False).agg(
        tot_km=("tot_km", "sum"), val_km=("val_km", "sum")
    )
    cty["rate"] = np.where(cty["tot_km"] > 0, cty["val_km"] / cty["tot_km"], 0.0)
    cty_piv = cty.pivot_table(
        index=["iso3", "cls"], columns="layer", values="rate", fill_value=0.0
    ).reset_index()
    cty_piv = cty_piv.rename(
        columns={
            "rf_mean": "cty_rf_mean",
            "rf_median": "cty_rf_med",
            "eq": "cty_eq",
        }
    )

    cty_all = m.groupby(["iso3", "layer"], as_index=False).agg(
        tot_km=("tot_km", "sum"), val_km=("val_km", "sum")
    )
    cty_all["rate"] = np.where(cty_all["tot_km"] > 0, cty_all["val_km"] / cty_all["tot_km"], 0.0)
    cty_all_piv = cty_all.pivot_table(
        index=["iso3"], columns="layer", values="rate", fill_value=0.0
    ).reset_index()
    cty_all_piv = cty_all_piv.rename(
        columns={
            "rf_mean": "iso_rf_mean",
            "rf_median": "iso_rf_med",
            "eq": "iso_eq",
        }
    )

    log(
        f"Loaded landslide rates from {len(b7_files)} tiles: "
        f"{len(tile_rates):,} tile x iso x cls cells, {cty_all_piv['iso3'].nunique()} countries"
    )
    return tile_rates, cty_piv, cty_all_piv


def load_strategic_edges(
    net_dir: Path,
    tile_geojson: Path,
    tile_rates: pd.DataFrame,
    cty_rates: pd.DataFrame,
    iso_rates: pd.DataFrame,
) -> pd.DataFrame:
    files = sorted(net_dir.glob("net_*.parquet"))
    if not files:
        raise FileNotFoundError(f"No net_*.parquet files found in {net_dir}")
    cols = ["seg", "u", "v", "cls", "iso3", "length_km", "ux", "uy", "vx", "vy"]
    dfs = [pd.read_parquet(f, columns=cols) for f in files]
    df = pd.concat(dfs, ignore_index=True)
    del dfs
    n_raw = len(df)

    df.sort_values(["seg", "length_km"], ascending=[True, False], inplace=True, kind="mergesort")
    agg = df.groupby("seg", as_index=False, sort=False).agg(
        u=("u", "first"),
        v=("v", "first"),
        cls=("cls", "first"),
        iso3=("iso3", "first"),
        ux=("ux", "first"),
        uy=("uy", "first"),
        vx=("vx", "first"),
        vy=("vy", "first"),
        length_km=("length_km", "sum"),
    )
    del df
    gc.collect()

    agg["iso3"] = agg["iso3"].fillna("").astype(str)
    agg["mh7_cls"] = agg["cls"].map(CLASS_TO_MH7).fillna("road_primary")
    for col in ("ux", "uy", "vx", "vy", "length_km"):
        agg[col] = agg[col].astype(np.float32)

    mx = 0.5 * (agg["ux"].to_numpy(np.float64) + agg["vx"].to_numpy(np.float64))
    my = 0.5 * (agg["uy"].to_numpy(np.float64) + agg["vy"].to_numpy(np.float64))
    tids, boxes = load_tile_boxes(tile_geojson)
    agg["tile_id"] = map_midpoints_to_tiles(mx, my, tids, boxes)
    agg["mx"] = mx.astype(np.float32)
    agg["my"] = my.astype(np.float32)

    agg = agg.merge(
        tile_rates,
        left_on=["tile_id", "iso3", "mh7_cls"],
        right_on=["tile_id", "iso3", "cls"],
        how="left",
        suffixes=("", "_drop"),
    )
    if "cls_drop" in agg.columns:
        agg.drop(columns=["cls_drop"], inplace=True)
    agg = agg.merge(
        cty_rates,
        left_on=["iso3", "mh7_cls"],
        right_on=["iso3", "cls"],
        how="left",
        suffixes=("", "_drop"),
    )
    if "cls_drop" in agg.columns:
        agg.drop(columns=["cls_drop"], inplace=True)
    agg = agg.merge(iso_rates, on="iso3", how="left")

    use_tile = agg["cell_km"].fillna(0.0).to_numpy() >= 1.0
    for base, c_col, i_col in [
        ("lambda_rf_mean", "cty_rf_mean", "iso_rf_mean"),
        ("lambda_rf_med", "cty_rf_med", "iso_rf_med"),
        ("lambda_eq", "cty_eq", "iso_eq"),
    ]:
        t_val = agg[base].to_numpy(np.float64)
        c_val = agg[c_col].to_numpy(np.float64)
        i_val = agg[i_col].to_numpy(np.float64)
        val = np.where(use_tile & np.isfinite(t_val), t_val, np.where(np.isfinite(c_val), c_val, np.where(np.isfinite(i_val), i_val, 0.0)))
        agg[base] = np.clip(val, 0.0, None).astype(np.float32)

    agg.drop(
        columns=["mh7_cls", "cell_km", "cty_rf_mean", "cty_rf_med", "cty_eq", "iso_rf_mean", "iso_rf_med", "iso_eq"],
        inplace=True,
    )
    log(
        f"Loaded {len(files)} net tiles: {n_raw:,} rows -> {len(agg):,} unique segments, "
        f"{agg['length_km'].sum():,.0f} km, {agg['iso3'].nunique()} ISOs"
    )
    return agg


CLS_CODE = {"motorway": 0, "trunk": 1, "primary": 2}
CODE_CLS = {0: "motorway", 1: "trunk", 2: "primary"}


def contract_graph(
    u: np.ndarray,
    v: np.ndarray,
    w: np.ndarray,
    rf_rk: np.ndarray,
    rfm_rk: np.ndarray,
    eq_rk: np.ndarray,
    mx: np.ndarray,
    my: np.ndarray,
    cls_code: np.ndarray,
    n_nodes: int,
    keep_mask: np.ndarray,
):
    deg = np.bincount(u, minlength=n_nodes) + np.bincount(v, minlength=n_nodes)
    keep = keep_mask | (deg != 2)

    all_u = np.concatenate([u, v])
    ends = np.concatenate([v, u])
    eids = np.concatenate([np.arange(len(u), dtype=np.int64), np.arange(len(u), dtype=np.int64)])
    order = np.argsort(all_u, kind="stable")
    starts = np.searchsorted(all_u[order], np.arange(n_nodes + 1))
    nbr = ends[order]
    nbr_e = eids[order]

    new_u, new_v = [], []
    new_w, new_rf, new_rfm, new_eq = [], [], [], []
    new_lon, new_lat, new_cls = [], [], []

    seen = np.zeros(len(u), dtype=bool)
    kept_nodes = np.nonzero(keep)[0]

    for s in kept_nodes:
        for p in range(starts[s], starts[s + 1]):
            e = nbr_e[p]
            if seen[e]:
                continue
            seen[e] = True
            cur = nbr[p]
            we = w[e]
            tot_w = we
            tot_rf = rf_rk[e]
            tot_rfm = rfm_rk[e]
            tot_eq = eq_rk[e]
            tot_wx = mx[e] * we
            tot_wy = my[e] * we
            c_len0 = we if cls_code[e] == 0 else 0.0
            c_len1 = we if cls_code[e] == 1 else 0.0
            c_len2 = we if cls_code[e] == 2 else 0.0
            prev_e = e
            while not keep[cur]:
                nxt_e = -1
                nxt_n = -1
                for q in range(starts[cur], starts[cur + 1]):
                    qe = nbr_e[q]
                    if qe != prev_e and not seen[qe]:
                        nxt_e = qe
                        nxt_n = nbr[q]
                        break
                if nxt_e < 0:
                    break
                seen[nxt_e] = True
                wn = w[nxt_e]
                tot_w += wn
                tot_rf += rf_rk[nxt_e]
                tot_rfm += rfm_rk[nxt_e]
                tot_eq += eq_rk[nxt_e]
                tot_wx += mx[nxt_e] * wn
                tot_wy += my[nxt_e] * wn
                cc = cls_code[nxt_e]
                if cc == 0:
                    c_len0 += wn
                elif cc == 1:
                    c_len1 += wn
                else:
                    c_len2 += wn
                prev_e = nxt_e
                cur = nxt_n
            new_u.append(s)
            new_v.append(cur)
            new_w.append(tot_w)
            new_rf.append(tot_rf)
            new_rfm.append(tot_rfm)
            new_eq.append(tot_eq)
            if tot_w > 0:
                new_lon.append(tot_wx / tot_w)
                new_lat.append(tot_wy / tot_w)
            else:
                new_lon.append(mx[e])
                new_lat.append(my[e])
            if c_len0 >= c_len1 and c_len0 >= c_len2:
                new_cls.append(0)
            elif c_len1 >= c_len2:
                new_cls.append(1)
            else:
                new_cls.append(2)

    remap = -np.ones(n_nodes, dtype=np.int64)
    remap[kept_nodes] = np.arange(len(kept_nodes), dtype=np.int64)
    nu = remap[np.asarray(new_u, dtype=np.int64)]
    nv = remap[np.asarray(new_v, dtype=np.int64)]
    ok = (nu >= 0) & (nv >= 0) & (nu != nv)

    return (
        nu[ok],
        nv[ok],
        np.asarray(new_w, dtype=np.float64)[ok],
        np.asarray(new_rf, dtype=np.float64)[ok],
        np.asarray(new_rfm, dtype=np.float64)[ok],
        np.asarray(new_eq, dtype=np.float64)[ok],
        np.asarray(new_lon, dtype=np.float64)[ok],
        np.asarray(new_lat, dtype=np.float64)[ok],
        np.asarray(new_cls, dtype=np.int8)[ok],
        len(kept_nodes),
        remap,
    )


def find_bridges_and_impact_multigraph(
    cu: np.ndarray,
    cv: np.ndarray,
    cn: int,
    node_pop: np.ndarray,
    node_big: np.ndarray,
    node_hub: np.ndarray,
):
    m = len(cu)
    all_u = np.concatenate([cu, cv])
    ends = np.concatenate([cv, cu])
    eids = np.concatenate([np.arange(m, dtype=np.int64), np.arange(m, dtype=np.int64)])
    order = np.argsort(all_u, kind="stable")
    starts = np.searchsorted(all_u[order], np.arange(cn + 1))
    nbr = ends[order]
    nbr_e = eids[order]

    disc = np.full(cn, -1, dtype=np.int64)
    low = np.zeros(cn, dtype=np.int64)
    parent_edge = np.full(cn, -1, dtype=np.int64)
    comp_id = np.full(cn, -1, dtype=np.int64)
    sub_pop = node_pop.astype(np.float64).copy()
    sub_big = node_big.astype(np.int64).copy()
    sub_hub = node_hub.astype(np.int64).copy()

    is_bridge = np.zeros(m, dtype=bool)
    bridge_child = np.full(m, -1, dtype=np.int64)

    timer = 0
    cid = 0
    comp_pops: list[float] = []
    comp_bigs: list[int] = []
    comp_hubs: list[int] = []

    for root in range(cn):
        if disc[root] != -1:
            continue
        disc[root] = low[root] = timer
        timer += 1
        comp_id[root] = cid
        stack = [(root, int(starts[root]))]
        while stack:
            u, pos = stack[-1]
            end_pos = int(starts[u + 1])
            if pos < end_pos:
                stack[-1] = (u, pos + 1)
                v = int(nbr[pos])
                e = int(nbr_e[pos])
                if e == parent_edge[u]:
                    continue
                if disc[v] == -1:
                    disc[v] = low[v] = timer
                    timer += 1
                    parent_edge[v] = e
                    comp_id[v] = cid
                    stack.append((v, int(starts[v])))
                else:
                    if disc[v] < low[u]:
                        low[u] = disc[v]
            else:
                stack.pop()
                pe = int(parent_edge[u])
                if pe != -1:
                    p = int(cu[pe]) if int(cv[pe]) == u else int(cv[pe])
                    if low[u] < low[p]:
                        low[p] = low[u]
                    if low[u] > disc[p]:
                        is_bridge[pe] = True
                        bridge_child[pe] = u
                    sub_pop[p] += sub_pop[u]
                    sub_big[p] += sub_big[u]
                    sub_hub[p] += sub_hub[u]
        comp_pops.append(float(sub_pop[root]))
        comp_bigs.append(int(sub_big[root]))
        comp_hubs.append(int(sub_hub[root]))
        cid += 1

    iso_pop_500k = np.zeros(m, dtype=np.float64)
    iso_pop_hub = np.zeros(m, dtype=np.float64)
    pair_sev = np.zeros(m, dtype=np.float64)

    b_idx = np.nonzero(is_bridge)[0]
    for e in b_idx:
        ch = int(bridge_child[e])
        c = int(comp_id[ch])
        c_pop = comp_pops[c]
        c_big = comp_bigs[c]
        c_hub = comp_hubs[c]
        sp = float(sub_pop[ch])
        op = c_pop - sp
        pair_sev[e] = 2.0 * sp * op

        if c_big > 0:
            sb = int(sub_big[ch])
            if sb == 0:
                iso_pop_500k[e] = sp
            elif sb == c_big:
                iso_pop_500k[e] = op

        if c_hub > 0:
            sh = int(sub_hub[ch])
            if sh == 0:
                iso_pop_hub[e] = sp
            elif sh == c_hub:
                iso_pop_hub[e] = op

    return is_bridge, iso_pop_500k, iso_pop_hub, pair_sev


def build_simple_min_csr(cu: np.ndarray, cv: np.ndarray, cw: np.ndarray, cn: int):
    a = np.minimum(cu, cv).astype(np.int64)
    b = np.maximum(cu, cv).astype(np.int64)
    cn64 = np.int64(cn)
    pair_key = a * cn64 + b
    ord_idx = np.lexsort((cw, pair_key))
    pk_s = pair_key[ord_idx]
    keep_first = np.empty(len(pk_s), dtype=bool)
    keep_first[0] = True
    if len(pk_s) > 1:
        keep_first[1:] = pk_s[1:] != pk_s[:-1]
    best_e = ord_idx[keep_first]

    su = a[best_e]
    sv = b[best_e]
    sw = cw[best_e]

    G = coo_matrix(
        (np.concatenate([sw, sw]), (np.concatenate([su, sv]), np.concatenate([sv, su]))),
        shape=(cn, cn),
    ).tocsr()

    okey = np.concatenate([su * cn64 + sv, sv * cn64 + su])
    oeid = np.concatenate([best_e, best_e])
    osrt = np.argsort(okey, kind="stable")
    return G, okey[osrt], oeid[osrt]


def analyze_country(
    sub: pd.DataFrame,
    centers: pd.DataFrame,
    iso: str,
    income_group: str,
) -> tuple[dict, pd.DataFrame]:
    nodes = pd.Index(pd.unique(pd.concat([sub["u"], sub["v"]], ignore_index=True)))
    n = len(nodes)
    if n < MIN_NODES:
        return {}, pd.DataFrame()

    cen = centers[centers["iso3"] == iso]
    if len(cen) < MIN_CENTERS:
        return {}, pd.DataFrame()
    cen = cen.nlargest(min(MAX_CENTERS, len(cen)), "p15").copy()

    nid = pd.Series(np.arange(n, dtype=np.int64), index=nodes)
    u = nid.loc[sub["u"]].to_numpy()
    v = nid.loc[sub["v"]].to_numpy()
    w = sub["length_km"].to_numpy(np.float64)
    l_rf = sub["lambda_rf_mean"].to_numpy(np.float64)
    l_rfm = sub["lambda_rf_med"].to_numpy(np.float64)
    l_eq = sub["lambda_eq"].to_numpy(np.float64)
    rf_rk = l_rf * w
    rfm_rk = l_rfm * w
    eq_rk = l_eq * w
    mx = sub["mx"].to_numpy(np.float64)
    my = sub["my"].to_numpy(np.float64)
    cls_code = sub["cls"].map(CLS_CODE).fillna(2).to_numpy(np.int8)

    npos1 = sub.groupby("u")[["ux", "uy"]].first().reindex(nodes)
    npos2 = sub.groupby("v")[["vx", "vy"]].first().reindex(nodes)
    nx_ = npos1["ux"].fillna(npos2["vx"]).to_numpy(np.float64)
    ny_ = npos1["uy"].fillna(npos2["vy"]).to_numpy(np.float64)
    good = np.isfinite(nx_) & np.isfinite(ny_)
    if good.sum() < MIN_NODES:
        return {}, pd.DataFrame()

    gi = np.nonzero(good)[0]
    lat0 = np.radians(float(np.nanmedian(ny_[good])))
    kx = max(float(np.cos(lat0)), 0.1)
    tree = cKDTree(np.column_stack([nx_[gi] * kx, ny_[gi]]))
    cx = cen["x"].to_numpy(np.float64)
    cy = cen["y"].to_numpy(np.float64)
    dist_deg, j = tree.query(np.column_stack([cx * kx, cy]), k=1)
    near = dist_deg <= MAX_ATTACH_DEG
    cen = cen[near].reset_index(drop=True)
    cnode = gi[j[near]]
    if len(cen) < MIN_CENTERS:
        return {}, pd.DataFrame()

    pop = cen["p15"].to_numpy(np.float64)

    keep = np.zeros(n, dtype=bool)
    keep[cnode] = True
    (
        cu,
        cv,
        cw,
        crf_rk,
        crfm_rk,
        ceq_rk,
        clon,
        clat,
        ccls,
        cn,
        remap,
    ) = contract_graph(u, v, w, rf_rk, rfm_rk, eq_rk, mx, my, cls_code, n, keep)
    if cn < 10 or len(cu) == 0:
        return {}, pd.DataFrame()

    cnode_c = remap[cnode]
    ok = cnode_c >= 0
    cnode_c = cnode_c[ok]
    pop_c = pop[ok]
    cen = cen[ok].reset_index(drop=True)
    if len(cnode_c) < MIN_CENTERS:
        return {}, pd.DataFrame()

    big_mask = pop_c >= LARGE_CENTER_POP
    hub_idx = int(np.argmax(pop_c))
    hub_mask = np.zeros(len(pop_c), dtype=bool)
    hub_mask[hub_idx] = True

    node_pop = np.zeros(cn, dtype=np.float64)
    node_big = np.zeros(cn, dtype=np.int64)
    node_hub = np.zeros(cn, dtype=np.int64)
    np.add.at(node_pop, cnode_c, pop_c)
    np.add.at(node_big, cnode_c, big_mask.astype(np.int64))
    np.add.at(node_hub, cnode_c, hub_mask.astype(np.int64))

    is_bridge, iso_500k_single, iso_hub_single, pair_sev_single = (
        find_bridges_and_impact_multigraph(cu, cv, cn, node_pop, node_big, node_hub)
    )

    cdual_rk = crf_rk + ceq_rk
    cdual_rate = np.divide(cdual_rk, cw, out=np.zeros_like(cw), where=cw > 0)
    crf_rate = np.divide(crf_rk, cw, out=np.zeros_like(cw), where=cw > 0)
    ceq_rate = np.divide(ceq_rk, cw, out=np.zeros_like(cw), where=cw > 0)

    p_rf = 1.0 - np.exp(-crf_rk * W_EFF_KM)
    p_eq = 1.0 - np.exp(-ceq_rk * W_EFF_KM)
    p_dual = 1.0 - np.exp(-cdual_rk * W_EFF_KM)
    p_10yr = 1.0 - np.exp(-cdual_rk * W_EFF_KM * MULT_10YR)
    p_50yr = 1.0 - np.exp(-cdual_rk * W_EFF_KM * MULT_50YR)

    G_intact, okey_s, oeid_s = build_simple_min_csr(cu, cv, cw, cn)
    u_cnode, inv_idx = np.unique(cnode_c, return_inverse=True)
    u_pop = np.bincount(inv_idx, weights=pop_c)
    load = np.zeros(len(cu), dtype=np.float64)
    cn64 = np.int64(cn)

    n_u = len(u_cnode)
    d0_mat = np.full((n_u, n_u), np.inf, dtype=np.float64)

    route_sources = np.argsort(u_pop, kind="stable")[::-1][:ROUTE_SOURCES]
    for s_idx in route_sources:
        src = int(u_cnode[s_idx])
        dist, pred = dijkstra(G_intact, directed=False, indices=src, return_predecessors=True)
        d_sub = dist[u_cnode]
        d0_mat[s_idx, :] = d_sub

        reach = np.isfinite(d_sub)
        dem = u_pop[s_idx] * u_pop
        dem[s_idx] = 0.0
        dem = np.where(reach, dem, 0.0)
        if dem.sum() <= 0:
            continue

        in_tree = np.zeros(cn, dtype=bool)
        in_tree[src] = True
        tree_nodes = []
        for t_idx in np.nonzero(dem > 0)[0]:
            cur = int(u_cnode[t_idx])
            while cur >= 0 and not in_tree[cur]:
                in_tree[cur] = True
                tree_nodes.append(cur)
                cur = int(pred[cur])
        if not tree_nodes:
            continue

        demand_node = np.zeros(cn, dtype=np.float64)
        demand_node[u_cnode] = dem
        tn = np.asarray(tree_nodes, dtype=np.int64)
        order = tn[np.argsort(dist[tn])[::-1]]
        acc = demand_node
        for node in order:
            p = int(pred[node])
            if p < 0:
                continue
            a = acc[node]
            if a == 0.0:
                continue
            acc[p] += a
            k = np.int64(p) * cn64 + np.int64(node)
            lo = int(np.searchsorted(okey_s, k))
            if lo < len(okey_s) and okey_s[lo] == k:
                load[oeid_s[lo]] += a

    load_km = load * cw
    tot_load_km = float(load_km.sum())
    load_share = load_km / tot_load_km if tot_load_km > 0 else np.zeros_like(load_km)

    tot_km = float(cw.sum())
    bridge_km = float(cw[is_bridge].sum())
    non_bridge_km = tot_km - bridge_km
    bridge_len_share = bridge_km / tot_km if tot_km > 0 else 0.0
    bridge_load_share = float(load_km[is_bridge].sum()) / tot_load_km if tot_load_km > 0 else np.nan

    bridge_hazard_rate = (
        float(cdual_rk[is_bridge].sum()) / bridge_km if bridge_km > 0 else np.nan
    )
    non_bridge_hazard_rate = (
        float(cdual_rk[~is_bridge].sum()) / non_bridge_km if non_bridge_km > 0 else np.nan
    )
    bridge_hazard_ratio = (
        bridge_hazard_rate / non_bridge_hazard_rate
        if (np.isfinite(bridge_hazard_rate) and np.isfinite(non_bridge_hazard_rate) and non_bridge_hazard_rate > 0)
        else np.nan
    )
    bridge_rf_rate = float(crf_rk[is_bridge].sum()) / bridge_km if bridge_km > 0 else np.nan
    non_bridge_rf_rate = float(crf_rk[~is_bridge].sum()) / non_bridge_km if non_bridge_km > 0 else np.nan
    bridge_eq_rate = float(ceq_rk[is_bridge].sum()) / bridge_km if bridge_km > 0 else np.nan
    non_bridge_eq_rate = float(ceq_rk[~is_bridge].sum()) / non_bridge_km if non_bridge_km > 0 else np.nan

    active_mask = cdual_rk > 0.0
    static_mask = ~active_mask
    if static_mask.any():
        G_stat = coo_matrix(
            (
                np.ones(2 * int(static_mask.sum()), dtype=np.int8),
                (
                    np.concatenate([cu[static_mask], cv[static_mask]]),
                    np.concatenate([cv[static_mask], cu[static_mask]]),
                ),
            ),
            shape=(cn, cn),
        ).tocsr()
        n_super, super_id = connected_components(G_stat, directed=False)
    else:
        n_super = cn
        super_id = np.arange(cn, dtype=np.int32)

    act_idx = np.nonzero(active_mask)[0]
    su_act = super_id[cu[act_idx]]
    sv_act = super_id[cv[act_idx]]
    keep_act = su_act != sv_act
    act_idx = act_idx[keep_act]
    su_act = su_act[keep_act]
    sv_act = sv_act[keep_act]

    c_super = super_id[cnode_c]
    w_pop = pop_c / max(float(pop_c.sum()), 1.0)
    all_pair_w = 1.0 - float((w_pop ** 2).sum())

    def eval_components(comp_labels: np.ndarray):
        lab = comp_labels[c_super]
        if big_mask.any():
            big_comps = np.unique(lab[big_mask])
            iso500 = ~np.isin(lab, big_comps)
        else:
            iso500 = np.zeros(len(pop_c), dtype=bool)
        hub_comp = lab[hub_idx]
        iso_hub = lab != hub_comp
        uniq, cnts = np.unique(lab, return_counts=True)
        single_comps = uniq[cnts == 1]
        iso_single = np.isin(lab, single_comps)
        tot_conn = 0.0
        for c_val in uniq:
            m_c = lab == c_val
            sw = float(w_pop[m_c].sum())
            tot_conn += sw * sw - float((w_pop[m_c] ** 2).sum())
        pair_conn = tot_conn / all_pair_w if all_pair_w > 0 else np.nan
        return iso500, iso_hub, iso_single, pair_conn

    def run_cc_from_alive(alive_bool: np.ndarray):
        if len(act_idx) == 0 or not alive_bool.any():
            return np.arange(n_super, dtype=np.int32)
        au = su_act[alive_bool]
        av = sv_act[alive_bool]
        Gm = coo_matrix(
            (
                np.ones(2 * len(au), dtype=np.int8),
                (np.concatenate([au, av]), np.concatenate([av, au])),
            ),
            shape=(n_super, n_super),
        ).tocsr()
        _, comp = connected_components(Gm, directed=False)
        return comp

    comp0 = run_cc_from_alive(np.ones(len(act_idx), dtype=bool))
    iso500_0, isohub_0, isosingle_0, pair_conn_0 = eval_components(comp0)

    def run_mc_scenario(probs_full: np.ndarray, rng: np.random.Generator, n_draws: int):
        p_a = probs_full[act_idx]
        m_a = len(p_a)
        if m_a == 0 or p_a.max() <= 0.0:
            z = np.zeros(n_draws, dtype=np.float64)
            return z, z, z, z

        fail_lists = [np.nonzero(rng.random(m_a) < p_a)[0] for _ in range(n_draws)]
        non_empty = [fl for fl in fail_lists if len(fl) > 0]
        if not non_empty:
            z = np.zeros(n_draws, dtype=np.float64)
            return z, z, z, z

        ever_fail = np.unique(np.concatenate(non_empty))
        ever_mask = np.zeros(m_a, dtype=bool)
        ever_mask[ever_fail] = True
        perm_mask = ~ever_mask

        if perm_mask.any():
            pu = su_act[perm_mask]
            pv = sv_act[perm_mask]
            G_perm = coo_matrix(
                (
                    np.ones(2 * len(pu), dtype=np.int8),
                    (np.concatenate([pu, pv]), np.concatenate([pv, pu])),
                ),
                shape=(n_super, n_super),
            ).tocsr()
            n_sc, sc_id = connected_components(G_perm, directed=False)
        else:
            n_sc = n_super
            sc_id = np.arange(n_super, dtype=np.int32)

        ef_u = sc_id[su_act[ever_fail]]
        ef_v = sc_id[sv_act[ever_fail]]
        c_sc = sc_id[c_super]
        ef_pos = np.full(m_a, -1, dtype=np.int32)
        ef_pos[ever_fail] = np.arange(len(ever_fail), dtype=np.int32)

        def eval_sc_components(comp_labels: np.ndarray):
            lab = comp_labels[c_sc]
            if big_mask.any():
                big_comps = np.unique(lab[big_mask])
                iso500 = ~np.isin(lab, big_comps)
            else:
                iso500 = np.zeros(len(pop_c), dtype=bool)
            iso_hub = lab != lab[hub_idx]
            uniq, cnts = np.unique(lab, return_counts=True)
            single_comps = uniq[cnts == 1]
            iso_single = np.isin(lab, single_comps)
            tot_conn = 0.0
            for c_val in uniq:
                m_c = lab == c_val
                sw = float(w_pop[m_c].sum())
                tot_conn += sw * sw - float((w_pop[m_c] ** 2).sum())
            pair_conn = tot_conn / all_pair_w if all_pair_w > 0 else np.nan
            return iso500, iso_hub, iso_single, pair_conn

        iso500_arr = np.zeros(n_draws, dtype=np.float64)
        isohub_arr = np.zeros(n_draws, dtype=np.float64)
        isosingle_arr = np.zeros(n_draws, dtype=np.float64)
        disc_arr = np.zeros(n_draws, dtype=np.float64)
        n_ef = len(ever_fail)

        for d, fl in enumerate(fail_lists):
            if len(fl) == 0:
                continue
            alive_ef = np.ones(n_ef, dtype=bool)
            alive_ef[ef_pos[fl]] = False
            au = ef_u[alive_ef]
            av = ef_v[alive_ef]
            keep_nz = au != av
            au, av = au[keep_nz], av[keep_nz]
            if len(au) == 0:
                comp = np.arange(n_sc, dtype=np.int32)
            else:
                Gm = coo_matrix(
                    (
                        np.ones(2 * len(au), dtype=np.int8),
                        (np.concatenate([au, av]), np.concatenate([av, au])),
                    ),
                    shape=(n_sc, n_sc),
                ).tocsr()
                _, comp = connected_components(Gm, directed=False)
            i500, ihub, isng, pconn = eval_sc_components(comp)
            iso500_arr[d] = float(pop_c[i500 & ~iso500_0].sum())
            isohub_arr[d] = float(pop_c[ihub & ~isohub_0].sum())
            isosingle_arr[d] = float(pop_c[isng & ~isosingle_0].sum())
            if np.isfinite(pair_conn_0) and pair_conn_0 > 0 and np.isfinite(pconn):
                disc_arr[d] = max(0.0, (pair_conn_0 - pconn) / pair_conn_0)
        return iso500_arr, isohub_arr, isosingle_arr, disc_arr

    iso_seed = SEED + (zlib.crc32(iso.encode("ascii")) % 1_000_000)
    rng = np.random.default_rng(iso_seed)

    mc_res = {}
    for sname, probs in [
        ("rf", p_rf),
        ("eq", p_eq),
        ("dual", p_dual),
        ("10yr", p_10yr),
        ("50yr", p_50yr),
    ]:
        i500, ihub, isng, disc = run_mc_scenario(probs, rng, MC_DRAWS)
        mc_res[sname] = {
            "iso500_mean": float(i500.mean()),
            "iso500_p05": float(np.percentile(i500, 5)),
            "iso500_p95": float(np.percentile(i500, 95)),
            "isohub_mean": float(ihub.mean()),
            "isosingle_mean": float(isng.mean()),
            "disc_pair_share_mean": float(disc.mean()),
        }

    p_dual_25 = 1.0 - np.exp(-cdual_rk * W_EFF_SENS["low_25m"])
    p_dual_100 = 1.0 - np.exp(-cdual_rk * W_EFF_SENS["high_100m"])
    i500_25, ihub_25, _, _ = run_mc_scenario(p_dual_25, rng, 50)
    i500_100, ihub_100, _, _ = run_mc_scenario(p_dual_100, rng, 50)

    thresh_res = {}
    pos_rates = cdual_rate[cdual_rate > 0]
    for pct in (5, 10, 20):
        if len(pos_rates) > 0:
            thr = float(np.percentile(pos_rates, 100 - pct))
            cut_full = cdual_rate >= thr
            alive_act = ~cut_full[act_idx]
            comp_t = run_cc_from_alive(alive_act)
            i500, ihub, _, pconn = eval_components(comp_t)
            disc_t = max(0.0, (pair_conn_0 - pconn) / pair_conn_0) if (np.isfinite(pair_conn_0) and pair_conn_0 > 0) else 0.0
            thresh_res[pct] = {
                "iso500": float(pop_c[i500 & ~iso500_0].sum()),
                "isohub": float(pop_c[ihub & ~isohub_0].sum()),
                "disc_share": disc_t,
                "cut_km": float(cw[cut_full].sum()),
            }
        else:
            thresh_res[pct] = {"iso500": 0.0, "isohub": 0.0, "disc_share": 0.0, "cut_km": 0.0}

    det_sources = route_sources[: (50 if cn > 50_000 else n_u)]

    def compute_detour(cut_edges_bool: np.ndarray):
        alive_e = ~cut_edges_bool
        if not alive_e.any() or not cut_edges_bool.any():
            return 1.0, np.nan, np.nan, 0.0
        Gd, _, _ = build_simple_min_csr(cu[alive_e], cv[alive_e], cw[alive_e], cn)
        ratios_all = []
        ratios_aff = []
        for s_idx in det_sources:
            src = int(u_cnode[s_idx])
            d1 = dijkstra(Gd, directed=False, indices=src)[u_cnode]
            d0 = d0_mat[s_idx, :]
            both = np.isfinite(d0) & (d0 > 0) & np.isfinite(d1) & (d1 > 0)
            if both.any():
                r = d1[both] / d0[both]
                ratios_all.append(r)
                aff = r > 1.0001
                if aff.any():
                    ratios_aff.append(r[aff])
        med_all = float(np.median(np.concatenate(ratios_all))) if ratios_all else np.nan
        if ratios_aff:
            ra = np.concatenate(ratios_aff)
            med_aff = float(np.median(ra))
            p90_aff = float(np.percentile(ra, 90))
            frac_aff = float(len(ra)) / max(float(sum(len(x) for x in ratios_all)), 1.0)
        else:
            med_aff, p90_aff, frac_aff = np.nan, np.nan, 0.0
        return med_all, med_aff, p90_aff, frac_aff

    if len(pos_rates) > 0:
        thr10 = float(np.percentile(pos_rates, 90))
        cut_top10 = cdual_rate >= thr10
        det_all_top10, det_aff_top10, det_p90_top10, det_frac_top10 = compute_detour(cut_top10)
    else:
        det_all_top10, det_aff_top10, det_p90_top10, det_frac_top10 = 1.0, np.nan, np.nan, 0.0

    cut_syn10 = p_10yr >= 0.05
    if cut_syn10.any():
        det_all_syn10, det_aff_syn10, det_p90_syn10, _ = compute_detour(cut_syn10)
    else:
        det_all_syn10, det_aff_syn10, det_p90_syn10 = 1.0, np.nan, np.nan

    clr_days = CLEARANCE_DAYS.get(income_group, DEFAULT_CLEARANCE_DAYS)
    exp_pd_500k_dual = mc_res["dual"]["iso500_mean"] * clr_days
    exp_pd_500k_rf = mc_res["rf"]["iso500_mean"] * clr_days
    exp_pd_500k_eq = mc_res["eq"]["iso500_mean"] * clr_days
    exp_pd_hub_dual = mc_res["dual"]["isohub_mean"] * clr_days
    exp_pd_500k_10yr = mc_res["10yr"]["iso500_mean"] * clr_days
    exp_pd_500k_50yr = mc_res["50yr"]["iso500_mean"] * clr_days

    cand_mask = (cdual_rk > 0.0) & (is_bridge | (load_share > 1e-4) | (p_dual >= 0.005))
    cand_idx = np.nonzero(cand_mask)[0]
    if len(cand_idx) > 0:
        link_pd_500k = p_dual[cand_idx] * iso_500k_single[cand_idx] * clr_days
        link_pd_hub = p_dual[cand_idx] * iso_hub_single[cand_idx] * clr_days
        cand_df = pd.DataFrame(
            {
                "iso3": iso,
                "income_group": income_group,
                "cls": [CODE_CLS[int(c)] for c in ccls[cand_idx]],
                "lon": np.round(clon[cand_idx], 4),
                "lat": np.round(clat[cand_idx], 4),
                "length_km": np.round(cw[cand_idx], 4),
                "is_bridge": is_bridge[cand_idx],
                "rf_rate": crf_rate[cand_idx],
                "eq_rate": ceq_rate[cand_idx],
                "dual_rate": cdual_rate[cand_idx],
                "rf_rate_km": crf_rk[cand_idx],
                "eq_rate_km": ceq_rk[cand_idx],
                "p_cut_rf": p_rf[cand_idx],
                "p_cut_eq": p_eq[cand_idx],
                "p_cut_dual": p_dual[cand_idx],
                "load_share": load_share[cand_idx],
                "isolated_pop_if_cut": iso_500k_single[cand_idx],
                "isolated_pop_hub_if_cut": iso_hub_single[cand_idx],
                "pair_severance_if_cut": pair_sev_single[cand_idx],
                "clearance_days": clr_days,
                "expected_annual_isolated_person_days": link_pd_500k,
                "expected_annual_hub_person_days": link_pd_hub,
            }
        )
    else:
        cand_df = pd.DataFrame()

    mean_dual_rate = float(cdual_rk.sum()) / tot_km if tot_km > 0 else 0.0
    mean_rf_rate = float(crf_rk.sum()) / tot_km if tot_km > 0 else 0.0
    mean_eq_rate = float(ceq_rk.sum()) / tot_km if tot_km > 0 else 0.0
    active_km = float(cw[active_mask].sum())

    row = {
        "iso3": iso,
        "income_group": income_group,
        "clearance_days": clr_days,
        "n_nodes_contracted": int(cn),
        "n_links_contracted": int(len(cu)),
        "n_bridges": int(is_bridge.sum()),
        "n_centers": int(len(cen)),
        "n_large_centers_500k": int(big_mask.sum()),
        "pop_centers_total": float(pop_c.sum()),
        "network_km": tot_km,
        "active_landslide_km": active_km,
        "active_landslide_share": active_km / tot_km if tot_km > 0 else 0.0,
        "mean_rf_rate": mean_rf_rate,
        "mean_eq_rate": mean_eq_rate,
        "mean_dual_rate": mean_dual_rate,
        "bridge_km": bridge_km,
        "bridge_len_share": bridge_len_share,
        "bridge_load_share": bridge_load_share,
        "bridge_hazard_rate": bridge_hazard_rate,
        "non_bridge_hazard_rate": non_bridge_hazard_rate,
        "bridge_hazard_ratio": bridge_hazard_ratio,
        "bridge_rf_rate": bridge_rf_rate,
        "non_bridge_rf_rate": non_bridge_rf_rate,
        "bridge_eq_rate": bridge_eq_rate,
        "non_bridge_eq_rate": non_bridge_eq_rate,
        "intact_pair_conn": pair_conn_0,
        "intact_iso_pop_500k": float(pop_c[iso500_0].sum()),
        "exp_iso_pop_500k_rf": mc_res["rf"]["iso500_mean"],
        "exp_iso_pop_500k_eq": mc_res["eq"]["iso500_mean"],
        "exp_iso_pop_500k_dual": mc_res["dual"]["iso500_mean"],
        "exp_iso_pop_500k_dual_p05": mc_res["dual"]["iso500_p05"],
        "exp_iso_pop_500k_dual_p95": mc_res["dual"]["iso500_p95"],
        "exp_iso_pop_hub_dual": mc_res["dual"]["isohub_mean"],
        "exp_iso_pop_hub_rf": mc_res["rf"]["isohub_mean"],
        "exp_iso_pop_hub_eq": mc_res["eq"]["isohub_mean"],
        "exp_iso_pop_50k_singleton_dual": mc_res["dual"]["isosingle_mean"],
        "exp_disc_pair_share_rf": mc_res["rf"]["disc_pair_share_mean"],
        "exp_disc_pair_share_eq": mc_res["eq"]["disc_pair_share_mean"],
        "exp_disc_pair_share_dual": mc_res["dual"]["disc_pair_share_mean"],
        "exp_iso_pop_500k_w25m": float(i500_25.mean()),
        "exp_iso_pop_500k_w100m": float(i500_100.mean()),
        "exp_iso_pop_hub_w25m": float(ihub_25.mean()),
        "exp_iso_pop_hub_w100m": float(ihub_100.mean()),
        "exp_iso_pop_500k_10yr": mc_res["10yr"]["iso500_mean"],
        "exp_iso_pop_500k_50yr": mc_res["50yr"]["iso500_mean"],
        "exp_iso_pop_hub_10yr": mc_res["10yr"]["isohub_mean"],
        "exp_iso_pop_hub_50yr": mc_res["50yr"]["isohub_mean"],
        "exp_disc_pair_share_10yr": mc_res["10yr"]["disc_pair_share_mean"],
        "exp_disc_pair_share_50yr": mc_res["50yr"]["disc_pair_share_mean"],
        "thresh_top5_iso500k": thresh_res[5]["iso500"],
        "thresh_top10_iso500k": thresh_res[10]["iso500"],
        "thresh_top20_iso500k": thresh_res[20]["iso500"],
        "thresh_top10_isohub": thresh_res[10]["isohub"],
        "thresh_top10_disc_share": thresh_res[10]["disc_share"],
        "median_detour_top10pct": det_all_top10,
        "median_detour_affected_top10pct": det_aff_top10,
        "p90_detour_affected_top10pct": det_p90_top10,
        "frac_pairs_detoured_top10pct": det_frac_top10,
        "median_detour_syn10yr": det_all_syn10,
        "median_detour_affected_syn10yr": det_aff_syn10,
        "p90_detour_affected_syn10yr": det_p90_syn10,
        "exp_iso_person_days_500k_rf": exp_pd_500k_rf,
        "exp_iso_person_days_500k_eq": exp_pd_500k_eq,
        "exp_iso_person_days_500k_dual": exp_pd_500k_dual,
        "exp_iso_person_days_500k_dual_low": exp_pd_500k_dual * CLEARANCE_LOW_MULT,
        "exp_iso_person_days_500k_dual_high": exp_pd_500k_dual * CLEARANCE_HIGH_MULT,
        "exp_iso_person_days_hub_dual": exp_pd_hub_dual,
        "exp_iso_person_days_500k_10yr": exp_pd_500k_10yr,
        "exp_iso_person_days_500k_50yr": exp_pd_500k_50yr,
        "bridge_single_cut_pd_500k": float((p_dual[is_bridge] * iso_500k_single[is_bridge] * clr_days).sum()),
        "bridge_single_cut_pd_hub": float((p_dual[is_bridge] * iso_hub_single[is_bridge] * clr_days).sum()),
    }
    return row, cand_df


def main() -> int:
    ap = argparse.ArgumentParser(description="Global strategic road topological fragility & landslide isolation")
    ap.add_argument("--net-dir", type=Path, default=REPO / "data" / "interim" / "net")
    ap.add_argument("--tile-geojson", type=Path, default=REPO / "data" / "ancillary" / "tile_extents.geojson")
    ap.add_argument("--mh7-dir", type=Path, default=REPO / "data" / "interim" / "mh7")
    ap.add_argument("--results-zip", type=Path, default=REPO / "data" / "raw" / "flood_coexposure" / "grfc_processed_results.zip")
    ap.add_argument("--code-zip", type=Path, default=REPO / "data" / "raw" / "flood_coexposure" / "grfc_code.zip")
    ap.add_argument("--out-dir", type=Path, default=REPO / "data" / "processed" / "_topology")
    ap.add_argument("--isos", type=str, default=None, help="Optional comma-separated ISO3 subset")
    args = ap.parse_args()

    t_start = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    ig_map, _ = load_income_groups(args.code_zip, args.results_zip)
    centers = load_urban_centers(args.results_zip)
    tile_rates, cty_rates, iso_rates = load_landslide_rates(args.mh7_dir)
    edges = load_strategic_edges(args.net_dir, args.tile_geojson, tile_rates, cty_rates, iso_rates)

    isos = edges.groupby("iso3")["length_km"].sum().sort_values(ascending=False).index.tolist()
    if args.isos:
        want = {x.strip().upper() for x in args.isos.split(",") if x.strip()}
        isos = [i for i in isos if i in want]

    iso_groups = edges.groupby("iso3", sort=False).indices

    rows = []
    cand_parts = []
    skipped = []

    for iso in isos:
        if not iso or iso not in iso_groups:
            continue
        idx = iso_groups[iso]
        if len(idx) < MIN_NODES:
            continue
        if len(idx) > MAX_EDGES:
            skipped.append((iso, len(idx)))
            log(f"{iso} SKIPPED: {len(idx):,} edges exceeds MAX_EDGES")
            continue
        sub = edges.iloc[idx]
        ig = ig_map.get(iso, "Unclassified")
        t0 = time.time()
        try:
            row, cand = analyze_country(sub, centers, iso, ig)
            if row:
                rows.append(row)
                if len(cand):
                    cand_parts.append(cand)
                log(
                    f"{iso:3s} ({ig[:12]:12s}) n={row['n_nodes_contracted']:6,d} "
                    f"c={row['n_centers']:3d} brg={100*row['bridge_len_share']:4.1f}% "
                    f"hr={row['bridge_hazard_ratio'] if np.isfinite(row['bridge_hazard_ratio']) else 0:4.2f}x "
                    f"iso500={row['exp_iso_pop_500k_dual']:9,.0f} "
                    f"pd={row['exp_iso_person_days_500k_dual']:10,.0f} "
                    f"({time.time()-t0:.1f}s)"
                )
        except Exception as exc:
            log(f"{iso} FAILED {type(exc).__name__}: {exc}")
        finally:
            if len(idx) > 200_000:
                gc.collect()

    df_cty = pd.DataFrame(rows).sort_values("exp_iso_person_days_500k_dual", ascending=False).reset_index(drop=True)
    df_cty.to_csv(args.out_dir / "country_topology_isolation.csv", index=False)

    if cand_parts:
        df_cand = pd.concat(cand_parts, ignore_index=True)
    else:
        df_cand = pd.DataFrame()
    df_cand.to_parquet(args.out_dir / "adaptation_candidates.parquet", index=False)

    if len(df_cand):
        bridges_only = df_cand[df_cand["is_bridge"]].copy()
        bridges_only["rank_score"] = (
            bridges_only["expected_annual_isolated_person_days"]
            + 0.01 * bridges_only["expected_annual_hub_person_days"]
        )
        top1000 = (
            bridges_only.sort_values(
                ["expected_annual_isolated_person_days", "expected_annual_hub_person_days", "p_cut_dual"],
                ascending=[False, False, False],
            )
            .head(1000)
            .drop(columns=["rank_score"])
            .reset_index(drop=True)
        )
        top1000.insert(0, "global_rank", np.arange(1, len(top1000) + 1))
    else:
        top1000 = pd.DataFrame()
    top1000.to_csv(args.out_dir / "global_bottleneck_links.csv", index=False)
    top1000.head(250).to_csv(args.out_dir / "global_bottleneck_links_top250.csv", index=False)

    with zipfile.ZipFile(args.results_zip) as zr:
        n1 = pd.read_csv(zr.open("data/processed/_net/N1_connectivity_country.csv"))
    ref_dir = args.out_dir.parent / "_validation"
    ref_dir.mkdir(parents=True, exist_ok=True)
    n1.loc[n1["median_detour_ratio"].notna(), ["iso3", "median_detour_ratio"]].to_csv(
        ref_dir / "flood_detour_ref.csv", index=False
    )
    merged_fl = df_cty.merge(
        n1[["iso3", "pop_newly_isolated", "median_detour_ratio", "pairs_severed_pct", "cut_share_pct"]],
        on="iso3",
        how="inner",
        suffixes=("_ls", "_fl"),
    )

    tot_brg_km = float(df_cty["bridge_km"].sum())
    tot_net_km = float(df_cty["network_km"].sum())
    tot_non_brg_km = tot_net_km - tot_brg_km
    glob_brg_rk = float((df_cty["bridge_hazard_rate"].fillna(0) * df_cty["bridge_km"]).sum())
    glob_non_brg_rk = float(
        (df_cty["non_bridge_hazard_rate"].fillna(0) * (df_cty["network_km"] - df_cty["bridge_km"])).sum()
    )
    glob_brg_rate = glob_brg_rk / tot_brg_km if tot_brg_km > 0 else np.nan
    glob_non_brg_rate = glob_non_brg_rk / tot_non_brg_km if tot_non_brg_km > 0 else np.nan
    glob_brg_hazard_ratio = glob_brg_rate / glob_non_brg_rate if glob_non_brg_rate > 0 else np.nan

    q75_rate = float(df_cty["mean_dual_rate"].quantile(0.75))
    q25_rate = float(df_cty["mean_dual_rate"].quantile(0.25))
    mtn_hi = df_cty[df_cty["mean_dual_rate"] >= q75_rate]
    low_ls = df_cty[df_cty["mean_dual_rate"] <= q25_rate]

    by_ig = {}
    for grp, g in df_cty.groupby("income_group"):
        by_ig[str(grp)] = {
            "n_countries": int(len(g)),
            "network_km": float(g["network_km"].sum()),
            "bridge_len_share_pct": 100.0 * float(g["bridge_km"].sum()) / max(float(g["network_km"].sum()), 1e-9),
            "exp_iso_pop_500k_dual": float(g["exp_iso_pop_500k_dual"].sum()),
            "exp_iso_pop_hub_dual": float(g["exp_iso_pop_hub_dual"].sum()),
            "exp_iso_person_days_500k_dual": float(g["exp_iso_person_days_500k_dual"].sum()),
            "exp_iso_person_days_hub_dual": float(g["exp_iso_person_days_hub_dual"].sum()),
            "exp_iso_pop_500k_10yr": float(g["exp_iso_pop_500k_10yr"].sum()),
            "exp_iso_pop_500k_50yr": float(g["exp_iso_pop_500k_50yr"].sum()),
        }

    from scipy.stats import spearmanr

    rho_fl_ls, p_fl_ls = spearmanr(
        merged_fl["pop_newly_isolated"], merged_fl["exp_iso_pop_500k_dual"]
    )
    rho_fl_ls_50yr, p_fl_ls_50yr = spearmanr(
        merged_fl["pop_newly_isolated"], merged_fl["exp_iso_pop_500k_50yr"]
    )

    summary = {
        "seed": SEED,
        "mc_draws": MC_DRAWS,
        "w_eff_km": W_EFF_KM,
        "n_countries_routed": int(len(df_cty)),
        "n_countries_skipped": int(len(skipped)),
        "total_routed_network_km": tot_net_km,
        "total_bridge_km": tot_brg_km,
        "global_bridge_len_share_pct": 100.0 * tot_brg_km / max(tot_net_km, 1e-9),
        "median_country_bridge_len_share_pct": 100.0 * float(df_cty["bridge_len_share"].median()),
        "median_country_bridge_load_share_pct": 100.0 * float(df_cty["bridge_load_share"].dropna().median()),
        "mean_country_bridge_load_share_pct": 100.0 * float(df_cty["bridge_load_share"].dropna().mean()),
        "global_bridge_hazard_rate": glob_brg_rate,
        "global_non_bridge_hazard_rate": glob_non_brg_rate,
        "global_bridge_hazard_ratio": glob_brg_hazard_ratio,
        "median_country_bridge_hazard_ratio": float(df_cty["bridge_hazard_ratio"].dropna().median()),
        "pct_countries_bridge_hazard_gt_1": 100.0
        * float((df_cty["bridge_hazard_ratio"].dropna() > 1.0).mean()),
        "global_exp_iso_pop_500k_rf": float(df_cty["exp_iso_pop_500k_rf"].sum()),
        "global_exp_iso_pop_500k_eq": float(df_cty["exp_iso_pop_500k_eq"].sum()),
        "global_exp_iso_pop_500k_dual": float(df_cty["exp_iso_pop_500k_dual"].sum()),
        "global_exp_iso_pop_500k_w25m": float(df_cty["exp_iso_pop_500k_w25m"].sum()),
        "global_exp_iso_pop_500k_w100m": float(df_cty["exp_iso_pop_500k_w100m"].sum()),
        "global_exp_iso_pop_hub_dual": float(df_cty["exp_iso_pop_hub_dual"].sum()),
        "global_exp_iso_pop_hub_rf": float(df_cty["exp_iso_pop_hub_rf"].sum()),
        "global_exp_iso_pop_hub_eq": float(df_cty["exp_iso_pop_hub_eq"].sum()),
        "global_exp_iso_pop_50k_singleton_dual": float(df_cty["exp_iso_pop_50k_singleton_dual"].sum()),
        "global_exp_iso_pop_500k_10yr": float(df_cty["exp_iso_pop_500k_10yr"].sum()),
        "global_exp_iso_pop_500k_50yr": float(df_cty["exp_iso_pop_500k_50yr"].sum()),
        "global_exp_iso_pop_hub_10yr": float(df_cty["exp_iso_pop_hub_10yr"].sum()),
        "global_exp_iso_pop_hub_50yr": float(df_cty["exp_iso_pop_hub_50yr"].sum()),
        "global_thresh_top5_iso500k": float(df_cty["thresh_top5_iso500k"].sum()),
        "global_thresh_top10_iso500k": float(df_cty["thresh_top10_iso500k"].sum()),
        "global_thresh_top20_iso500k": float(df_cty["thresh_top20_iso500k"].sum()),
        "global_exp_iso_person_days_500k_rf": float(df_cty["exp_iso_person_days_500k_rf"].sum()),
        "global_exp_iso_person_days_500k_eq": float(df_cty["exp_iso_person_days_500k_eq"].sum()),
        "global_exp_iso_person_days_500k_dual": float(df_cty["exp_iso_person_days_500k_dual"].sum()),
        "global_exp_iso_person_days_500k_dual_low": float(df_cty["exp_iso_person_days_500k_dual_low"].sum()),
        "global_exp_iso_person_days_500k_dual_high": float(df_cty["exp_iso_person_days_500k_dual_high"].sum()),
        "global_exp_iso_person_days_hub_dual": float(df_cty["exp_iso_person_days_hub_dual"].sum()),
        "global_exp_iso_person_days_500k_10yr": float(df_cty["exp_iso_person_days_500k_10yr"].sum()),
        "global_exp_iso_person_days_500k_50yr": float(df_cty["exp_iso_person_days_500k_50yr"].sum()),
        "detour_contrast": {
            "all_routed_median_detour_top10pct": float(df_cty["median_detour_top10pct"].dropna().median()),
            "all_routed_median_detour_affected_top10pct": float(
                df_cty["median_detour_affected_top10pct"].dropna().median()
            ),
            "high_landslide_q75_n": int(len(mtn_hi)),
            "high_landslide_q75_bridge_len_share_pct": 100.0 * float(mtn_hi["bridge_len_share"].median()),
            "high_landslide_q75_median_detour_affected_top10pct": float(
                mtn_hi["median_detour_affected_top10pct"].dropna().median()
            ),
            "high_landslide_q75_p90_detour_affected_top10pct": float(
                mtn_hi["p90_detour_affected_top10pct"].dropna().median()
            ),
            "low_landslide_q25_n": int(len(low_ls)),
            "low_landslide_q25_bridge_len_share_pct": 100.0 * float(low_ls["bridge_len_share"].median()),
            "low_landslide_q25_median_detour_affected_top10pct": float(
                low_ls["median_detour_affected_top10pct"].dropna().median()
            ),
        },
        "flood_vs_landslide_contrast": {
            "n_common_countries": int(len(merged_fl)),
            "flood_rp100_pop_newly_isolated_sum": float(merged_fl["pop_newly_isolated"].sum()),
            "flood_rp100_median_detour_ratio": float(merged_fl["median_detour_ratio"].dropna().median()),
            "flood_rp100_median_pairs_severed_pct": float(merged_fl["pairs_severed_pct"].dropna().median()),
            "landslide_50yr_pop_newly_isolated_sum": float(merged_fl["exp_iso_pop_500k_50yr"].sum()),
            "landslide_top10pct_median_detour_affected": float(
                merged_fl["median_detour_affected_top10pct"].dropna().median()
            ),
            "spearman_rho_flood_vs_ls_annual_iso": float(rho_fl_ls) if np.isfinite(rho_fl_ls) else None,
            "spearman_p_flood_vs_ls_annual_iso": float(p_fl_ls) if np.isfinite(p_fl_ls) else None,
            "spearman_rho_flood_vs_ls_50yr_iso": float(rho_fl_ls_50yr) if np.isfinite(rho_fl_ls_50yr) else None,
            "spearman_p_flood_vs_ls_50yr_iso": float(p_fl_ls_50yr) if np.isfinite(p_fl_ls_50yr) else None,
        },
        "by_income_group": by_ig,
        "top_10_countries_by_person_days": df_cty.head(10)[
            [
                "iso3",
                "income_group",
                "bridge_len_share",
                "bridge_hazard_ratio",
                "exp_iso_pop_500k_dual",
                "exp_iso_person_days_500k_dual",
                "exp_iso_pop_500k_50yr",
            ]
        ].to_dict(orient="records"),
        "n_candidate_links": int(len(df_cand)),
        "n_bottleneck_links_exported": int(len(top1000)),
        "runtime_sec": round(time.time() - t_start, 2),
    }

    with open(args.out_dir / "topology_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    log(
        f"DONE Phase 2 in {summary['runtime_sec']:.1f}s: {summary['n_countries_routed']} countries, "
        f"bridge_len={summary['global_bridge_len_share_pct']:.2f}%, "
        f"bridge_hazard_ratio={summary['global_bridge_hazard_ratio']:.3f}x, "
        f"annual_iso500k={summary['global_exp_iso_pop_500k_dual']:,.0f}, "
        f"annual_pd={summary['global_exp_iso_person_days_500k_dual']:,.0f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
