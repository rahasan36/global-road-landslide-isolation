"""Global landslide hazard on roads and the isolation of mountain cities

Closure experiments for one country on three nested road networks, with the
same origins in every network: strategic roads (G0), plus secondary and
tertiary roads (G1), plus residential and unclassified roads (G2).

Author: Rakibul Ahasan
"""
import json
import sys
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import shapely
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent.parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "pilot" / "scripts"))
from run_pilot_experiments import Graph, contract, paths_sites, self_test, xy  # noqa: E402

COUNTRIES = ROOT / "data" / "figures" / "naturalearth" / "ne_10m_admin_0_countries.shp"
W = 0.070
ATTACH_KM = 25.0
THRESHOLDS = (500000, 250000, 1000000)
SHARED_KM = 5.0
BORDER_DEG = 0.03
SCORE_SHARE = 0.999
MAX_SITES = 1500
MAX_G2_EDGES = 10_000_000
MAX_SECONDS = 6 * 3600.0
COLUMNS = ["u", "v", "cls", "tier", "length_km", "minutes", "rf_mean", "rf_med", "eq", "restricted", "lon", "lat", "ulon", "ulat", "vlon", "vlat"]


def load(polygon, max_tier):
    frames = []
    for folder in sorted((HERE / "edges").glob("tx*_ty*")):
        ix, iy = (int(x[2:]) for x in folder.name.split("_"))
        box = shapely.box(ix * 10.0, iy * 10.0, ix * 10.0 + 10.0, iy * 10.0 + 10.0)
        if not polygon.intersects(box):
            continue
        t = ds.dataset(folder, format="parquet").to_table(columns=COLUMNS, filter=ds.field("tier") <= max_tier).to_pandas()
        if len(t):
            frames.append(t[shapely.contains_xy(polygon, t["lon"].to_numpy(float), t["lat"].to_numpy(float))])
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=COLUMNS)


def main(iso3, rainfall="rf_mean"):
    self_test()
    t0 = time.time()
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    world = gpd.read_file(COUNTRIES)
    code = "ADM0_A3" if "ADM0_A3" in world.columns else "ISO_A3"
    shape = world.loc[world[code] == iso3, "geometry"].to_numpy()
    centers = pd.read_csv(ROOT / "data" / "ancillary" / "U1_urban_centers.csv")
    centers = centers[(centers["iso3"] == iso3) & (centers["p15"] >= 50000)].copy()
    summary = {"iso3": iso3, "rainfall_layer": rainfall, "centers": int(len(centers))}
    if not len(shape) or len(centers) < 2:
        summary["status"] = "fewer than two urban centers or no boundary"
        json.dump(summary, open(out / f"summary_{iso3}.json", "w"), indent=1)
        return
    polygon = shapely.buffer(shapely.union_all(shape), BORDER_DEG)
    shapely.prepare(polygon)
    edges = load(polygon, 1)
    if len(edges) < 50 or not (edges["tier"] == 0).any():
        summary["status"] = "no strategic network"
        json.dump(summary, open(out / f"summary_{iso3}.json", "w"), indent=1)
        return
    counts = sum(f.count_rows(filter=ds.field("tier") == 2) for folder in sorted((HERE / "edges").glob("tx*_ty*"))
                 for f in [ds.dataset(folder, format="parquet")]
                 if polygon.intersects(shapely.box(*(lambda a, b: (a * 10.0, b * 10.0, a * 10.0 + 10.0, b * 10.0 + 10.0))(*(int(x[2:]) for x in folder.name.split("_"))))))
    with_local = counts <= MAX_G2_EDGES
    if with_local:
        edges = load(polygon, 2)
    summary["local_roads_included"] = bool(with_local)
    ids, inverse = np.unique(np.concatenate([edges["u"].to_numpy(), edges["v"].to_numpy()]), return_inverse=True)
    m = len(edges)
    edges["u"], edges["v"] = inverse[:m], inverse[m:]
    n = len(ids)
    nlon = np.zeros(n, dtype=np.float32); nlat = np.zeros(n, dtype=np.float32)
    nlon[edges["u"]] = edges["ulon"]; nlat[edges["u"]] = edges["ulat"]
    nlon[edges["v"]] = edges["vlon"]; nlat[edges["v"]] = edges["vlat"]
    edges = edges.drop(columns=["ulon", "ulat", "vlon", "vlat"])
    edges["rate_km"] = (edges[rainfall].astype(float) + edges["eq"].astype(float)) * edges["length_km"].astype(float) if rainfall != "rf_both" \
        else (0.5 * (edges["rf_mean"].astype(float) + edges["rf_med"].astype(float)) + edges["eq"].astype(float)) * edges["length_km"].astype(float)
    edges["minutes"] = edges["minutes"].astype(float)
    lat0 = float(np.mean(nlat))
    strategic_nodes = np.unique(np.concatenate([edges.loc[edges.tier == 0, "u"], edges.loc[edges.tier == 0, "v"]]))
    tree = cKDTree(xy(nlon[strategic_nodes].astype(float), nlat[strategic_nodes].astype(float), lat0))
    dist, j = tree.query(xy(centers["x"].to_numpy(), centers["y"].to_numpy(), lat0))
    centers["node"] = strategic_nodes[j]
    attached = centers[dist <= ATTACH_KM].reset_index(drop=True)
    graphs = {"G0": Graph(edges[edges.tier == 0], n), "G1": Graph(edges[edges.tier <= 1], n)}
    if with_local:
        graphs["G2"] = Graph(edges[(edges.tier <= 2) & ~edges.restricted], n)
    del edges
    g0 = graphs["G0"]
    terminal = np.zeros(n, dtype=bool); terminal[attached["node"].to_numpy()] = True
    site = contract(g0, terminal)
    g0.e["site"] = site
    sites = g0.e.groupby("site").agg(rate_km=("rate_km", "sum"), length_km=("length_km", "sum"), cls=("cls", "first")).reset_index()
    hazardous = g0.e[g0.e["rate_km"] > 0]
    where = hazardous.assign(wx=hazardous["lon"].astype(float) * hazardous["rate_km"], wy=hazardous["lat"].astype(float) * hazardous["rate_km"]).groupby("site")[["wx", "wy", "rate_km"]].sum()
    sites["lon"] = sites["site"].map(where["wx"] / where["rate_km"]); sites["lat"] = sites["site"].map(where["wy"] / where["rate_km"])
    sites["p"] = 1.0 - np.exp(-sites["rate_km"] * W)
    sites = sites.set_index("site", drop=False)
    key_order = np.argsort(g0.key)
    g0_key_sorted, g0_site_sorted = g0.key[key_order], site[key_order]
    summary.update({"centers_attached": int(len(attached)), "nodes": int(n), "km": {k: float(v.e["length_km"].sum()) for k, v in graphs.items()}})
    results, haz_tree = [], {}
    for threshold in THRESHOLDS:
        hubs = attached.loc[attached["p15"] >= threshold, "node"].to_numpy()
        origins = attached[attached["p15"] < threshold].reset_index(drop=True)
        if not len(hubs) or not len(origins):
            summary[f"anchor_{threshold}"] = "no eligible destination"
            continue
        onodes, opop = origins["node"].to_numpy(), origins["p15"].to_numpy(float)
        prior, prior_iso, served0 = None, {}, None
        for name in [g for g in (("G0", "G1", "G2") if threshold == 500000 else ("G0", "G1")) if g in graphs]:
            if time.time() - t0 > MAX_SECONDS:
                summary[f"anchor_{threshold}_{name}"] = "time limit reached"
                continue
            g = graphs[name]
            t_base, pred, _ = g.times(hubs, predecessors=True)
            served = np.isfinite(t_base[onodes])
            if name == "G0":
                served0 = served.copy()
            newly = served & ~served0
            pairs = paths_sites(pred, onodes[served], g, g0_key_sorted, g0_site_sorted)
            served_idx = np.nonzero(served)[0]
            on_path = pd.DataFrame({"origin": served_idx[pairs[:, 0]], "site": pairs[:, 1]}) if len(pairs) else pd.DataFrame({"origin": [], "site": []})
            cand = on_path.groupby("site")["origin"].apply(list)
            cand = cand[cand.index.isin(sites.index[sites["p"] > 1e-6])]
            if prior is not None and len(cand):
                has_new = cand.apply(lambda olist: bool(newly[np.array(olist)].any()))
                cand = cand[cand.index.isin(prior) | has_new]
            score = pd.Series({s: sites.at[s, "p"] * opop[o].sum() for s, o in cand.items()}, dtype=float).sort_values(ascending=False)
            dropped_share = 0.0
            if len(score):
                keep = int(np.searchsorted(np.cumsum(score.to_numpy()) / score.sum(), SCORE_SHARE) + 1)
                keep = min(keep, MAX_SITES)
                dropped_share = float(score.iloc[keep:].sum() / score.sum())
                cand = cand.loc[score.index[:keep]]
            edge_site = g.edge_index(g0.key)
            keep_next = []
            for s, olist in cand.items():
                removed = edge_site[(site == s) & (edge_site >= 0)]
                t_s = g.times(hubs, removed)
                o = np.array(olist)
                d = t_s[onodes[o]] - t_base[onodes[o]]
                iso = np.isinf(t_s[onodes[o]])
                m0 = served0[o]
                row = {"iso3": iso3, "anchor": threshold, "network": name, "site": int(s), "p": float(sites.at[s, "p"]),
                       "isolated_pop": float(opop[o][iso].sum()), "isolated_pop_matched": float(opop[o][iso & m0].sum()),
                       "delay_30_pop_matched": float(opop[o][~iso & (d > 30) & m0].sum()),
                       "delay_60_pop_matched": float(opop[o][~iso & (d > 60) & m0].sum()),
                       "delay_120_pop_matched": float(opop[o][~iso & (d > 120) & m0].sum()),
                       "added_person_minutes_matched": float((opop[o][~iso & m0] * d[~iso & m0]).sum())}
                if name != "G0" and threshold == 500000 and prior_iso.get(s, 0.0) > 0:
                    if name not in haz_tree:
                        hz = g.e[g.e["rate_km"] > 0]
                        haz_tree[name] = (cKDTree(xy(hz["lon"].to_numpy(float), hz["lat"].to_numpy(float), lat0)), hz.index.to_numpy())
                    tree_h, idx_h = haz_tree[name]
                    pts = hazardous.loc[hazardous["site"] == s, ["lon", "lat"]].to_numpy(float)
                    near = tree_h.query_ball_point(xy(pts[:, 0], pts[:, 1], lat0), r=SHARED_KM)
                    extra = idx_h[np.unique(np.concatenate([np.array(x, dtype=np.int64) for x in near]))] if len(near) else np.array([], dtype=np.int64)
                    t_e = g.times(hubs, np.union1d(removed, extra))
                    row["isolated_pop_matched_shared_5km"] = float(opop[o][np.isinf(t_e[onodes[o]]) & m0].sum())
                results.append(row)
                if row["isolated_pop"] > 0 or row["delay_30_pop_matched"] > 0:
                    keep_next.append(s)
            if name == "G0":
                prior_iso = {r["site"]: r["isolated_pop"] for r in results if r["anchor"] == threshold and r["network"] == "G0"}
            prior = set(keep_next)
            summary[f"anchor_{threshold}_{name}"] = {"hubs": int(len(hubs)), "origins": int(len(origins)), "origin_pop": float(opop.sum()),
                                                      "served_pop": float(opop[served].sum()), "newly_served_pop": float(opop[newly].sum()),
                                                      "sites_tested": int(len(cand)), "score_share_not_tested": dropped_share, "seconds": round(time.time() - t0)}
    res = pd.DataFrame(results)
    if len(res):
        res = res.merge(sites[["site", "lon", "lat", "length_km", "cls", "rate_km"]].reset_index(drop=True), on="site", how="left")
    res.to_csv(out / f"sites_{iso3}.csv", index=False)
    summary["status"] = "done"
    summary["seconds"] = round(time.time() - t0)
    json.dump(summary, open(out / f"summary_{iso3}.json", "w"), indent=1)
    print(iso3, "done", summary["seconds"], "s", "sites", len(res), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], *(sys.argv[2:3]))
