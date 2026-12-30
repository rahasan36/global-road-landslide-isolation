"""Global landslide hazard on roads and the isolation of mountain cities

Author: Rakibul Ahasan
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent.parent
ROOT = HERE.parents[1]
W = 0.070
CLEARANCE_DAYS = 3.0
ATTACH_KM = 25.0
THRESHOLDS = (500000, 250000, 1000000)
SHARED_RADII_KM = (2.0, 5.0, 10.0)
BOXES = {"IDN_sulawesi": (118.7, -6.0, 125.3, 2.0)}
MAX_SITES = 1500


def xy(lon, lat, lat0):
    return np.column_stack([lon * 111.32 * np.cos(np.radians(lat0)), lat * 110.57])


class Graph:
    def __init__(self, edges, n):
        e = edges.sort_values("minutes").copy()
        e["a"] = np.minimum(e["u"], e["v"]); e["b"] = np.maximum(e["u"], e["v"])
        e = e.drop_duplicates(["a", "b"]).reset_index(drop=True)
        self.e, self.n, self.m = e, n, len(e)
        rows = np.concatenate([e["a"], e["b"]]); cols = np.concatenate([e["b"], e["a"]])
        ids = csr_matrix((np.arange(1, 2 * self.m + 1), (rows, cols)), shape=(n, n))
        self.pos = np.empty(2 * self.m, dtype=np.int64)
        self.pos[ids.data - 1] = np.arange(2 * self.m)
        w = np.concatenate([e["minutes"], e["minutes"]]).astype(float)
        self.csr = csr_matrix((w[ids.data - 1], ids.indices, ids.indptr), shape=(n, n))
        self.base = self.csr.data.copy()
        self.key = e["a"].to_numpy(np.int64) * n + e["b"].to_numpy(np.int64)
        self.order = np.argsort(self.key)

    def edge_index(self, keys):
        i = np.searchsorted(self.key[self.order], keys)
        i = np.clip(i, 0, self.m - 1)
        found = self.key[self.order][i] == keys
        return np.where(found, self.order[i], -1)

    def times(self, hubs, removed=None, predecessors=False):
        if removed is not None and len(removed):
            self.csr.data[self.pos[removed]] = np.inf
            self.csr.data[self.pos[removed + self.m]] = np.inf
        out = dijkstra(self.csr, directed=True, indices=hubs, min_only=True, return_predecessors=predecessors)
        if removed is not None and len(removed):
            self.csr.data[:] = self.base
        return out


def self_test():
    e = pd.DataFrame({"u": [0, 0, 1, 2], "v": [1, 2, 3, 3], "minutes": [10.0, 20.0, 10.0, 20.0]})
    g = Graph(e, 4)
    hub = np.array([0])
    base = g.times(hub)
    assert base[3] == 20.0
    one = g.times(hub, np.array([g.edge_index(np.array([0 * 4 + 1]))[0]]))
    assert one[3] == 40.0 and one[3] >= base[3]
    both = g.times(hub, g.edge_index(np.array([0 * 4 + 1, 0 * 4 + 2])))
    assert np.isinf(both[3])
    assert np.array_equal(g.times(hub), base)


def contract(g0, terminal):
    deg = np.bincount(np.concatenate([g0.e["a"], g0.e["b"]]), minlength=g0.n)
    node = np.concatenate([g0.e["a"], g0.e["b"]]); edge = np.concatenate([np.arange(g0.m), np.arange(g0.m)])
    through = (deg[node] == 2) & ~terminal[node]
    node, edge = node[through], edge[through]
    o = np.argsort(node, kind="stable")
    node, edge = node[o], edge[o]
    first = edge[0::2]; second = edge[1::2]
    adj = coo_matrix((np.ones(len(first)), (first, second)), shape=(g0.m, g0.m))
    return connected_components(adj, directed=False)[1]


def paths_sites(pred, origin_nodes, g, g0_key_sorted, g0_site_sorted):
    cur = origin_nodes.copy()
    who = np.arange(len(origin_nodes))
    pairs = []
    while len(cur):
        nxt = pred[cur]
        ok = nxt >= 0
        cur, who, nxt = cur[ok], who[ok], nxt[ok]
        if not len(cur):
            break
        keys = np.minimum(cur, nxt).astype(np.int64) * g.n + np.maximum(cur, nxt)
        i = np.clip(np.searchsorted(g0_key_sorted, keys), 0, len(g0_key_sorted) - 1)
        hit = g0_key_sorted[i] == keys
        if hit.any():
            pairs.append(np.column_stack([who[hit], g0_site_sorted[i[hit]]]))
        cur = nxt
    if not pairs:
        return np.empty((0, 2), dtype=np.int64)
    return np.unique(np.vstack(pairs), axis=0)


def main(region):
    self_test()
    t0 = time.time()
    iso3 = region.split("_")[0]
    edges = pd.read_parquet(HERE / "network" / region / "edges.parquet")
    nodes = pd.read_parquet(HERE / "network" / region / "nodes.parquet")
    n = len(nodes)
    lat0 = float(nodes["lat"].mean())
    centers = pd.read_csv(ROOT / "data" / "ancillary" / "U1_urban_centers.csv")
    centers = centers[(centers["iso3"] == iso3) & (centers["p15"] >= 50000)].copy()
    if region in BOXES:
        x0, y0, x1, y1 = BOXES[region]
        centers = centers[(centers["x"] > x0) & (centers["x"] < x1) & (centers["y"] > y0) & (centers["y"] < y1)]
    strategic_nodes = np.unique(np.concatenate([edges.loc[edges.tier == 0, "u"], edges.loc[edges.tier == 0, "v"]]))
    tree = cKDTree(xy(nodes["lon"].to_numpy()[strategic_nodes], nodes["lat"].to_numpy()[strategic_nodes], lat0))
    dist, j = tree.query(xy(centers["x"].to_numpy(), centers["y"].to_numpy(), lat0))
    centers["node"] = strategic_nodes[j]
    centers["snap_km"] = dist
    attached = centers[centers["snap_km"] <= ATTACH_KM].reset_index(drop=True)

    graphs = {
        "G0": Graph(edges[edges.tier == 0], n),
        "G1": Graph(edges[edges.tier <= 1], n),
        "G2": Graph(edges[(edges.tier <= 2) & ~edges.restricted], n),
    }
    g0 = graphs["G0"]
    terminal = np.zeros(n, dtype=bool); terminal[attached["node"].to_numpy()] = True
    site = contract(g0, terminal)
    g0.e["site"] = site
    sites = g0.e.groupby("site").agg(rate_km=("rate_km", "sum"), length_km=("length_km", "sum"), cls=("cls", "first")).reset_index()
    hazardous = g0.e[g0.e["rate_km"] > 0]
    where = hazardous.assign(wx=hazardous["lon"] * hazardous["rate_km"], wy=hazardous["lat"] * hazardous["rate_km"]).groupby("site")[["wx", "wy", "rate_km"]].sum()
    sites["lon"] = sites["site"].map(where["wx"] / where["rate_km"]); sites["lat"] = sites["site"].map(where["wy"] / where["rate_km"])
    sites["p"] = 1.0 - np.exp(-sites["rate_km"] * W)
    key_order = np.argsort(g0.key)
    g0_key_sorted, g0_site_sorted = g0.key[key_order], site[key_order]
    site_edges = {g: None for g in graphs}

    results, summary = [], {"region": region, "centers_attached": int(len(attached)), "centers_not_attached": int(len(centers) - len(attached)),
                            "km": {k: float(v.e["length_km"].sum()) for k, v in graphs.items()}}
    haz_tree = {}
    for threshold in THRESHOLDS:
        hubs = attached.loc[attached["p15"] >= threshold, "node"].to_numpy()
        origins = attached[(attached["p15"] < threshold)].reset_index(drop=True)
        if not len(hubs) or not len(origins):
            summary[f"anchor_{threshold}"] = "no eligible destination"
            continue
        onodes, opop = origins["node"].to_numpy(), origins["p15"].to_numpy(float)
        prior = None
        for name in (("G0", "G1", "G2") if threshold == 500000 else ("G0", "G1")):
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
            cand = cand[cand.index.isin(sites.loc[sites["p"] > 1e-6, "site"])]
            if prior is not None:
                has_new = cand.apply(lambda olist: bool(newly[np.array(olist)].any()))
                cand = cand[cand.index.isin(prior) | has_new]
            score = pd.Series({s: sites.loc[s, "p"] * opop[o].sum() for s, o in cand.items()}).sort_values(ascending=False)
            cand = cand.loc[score.index[:MAX_SITES]]
            edge_site = g.edge_index(g0.key)
            keep_next = []
            for s, olist in cand.items():
                removed = edge_site[(site == s) & (edge_site >= 0)]
                t_s = g.times(hubs, removed)
                o = np.array(olist)
                d = t_s[onodes[o]] - t_base[onodes[o]]
                iso = np.isinf(t_s[onodes[o]])
                row = {"region": region, "anchor": threshold, "network": name, "site": int(s), "p": float(sites.loc[s, "p"]),
                       "isolated_pop": float(opop[o][iso].sum()), "isolated_pop_matched": float(opop[o][iso & served0[o]].sum()),
                       "delay_60_pop_matched": float(opop[o][~iso & (d > 60) & served0[o]].sum()),
                       "delay_120_pop_matched": float(opop[o][~iso & (d > 120) & served0[o]].sum()), "delay_30_pop": float(opop[o][~iso & (d > 30)].sum()),
                       "delay_60_pop": float(opop[o][~iso & (d > 60)].sum()), "delay_120_pop": float(opop[o][~iso & (d > 120)].sum()),
                       "doubled_time_pop": float(opop[o][~iso & (t_s[onodes[o]] >= 2 * t_base[onodes[o]])].sum()),
                       "added_person_minutes": float((opop[o][~iso] * d[~iso]).sum())}
                if name != "G0" and threshold == 500000 and prior_iso.get(s, 0.0) > 0:
                    if name not in haz_tree:
                        hz = g.e[g.e["rate_km"] > 0]
                        haz_tree[name] = (cKDTree(xy(hz["lon"].to_numpy(), hz["lat"].to_numpy(), lat0)), hz.index.to_numpy())
                    tree_h, idx_h = haz_tree[name]
                    pts = hazardous.loc[hazardous["site"] == s, ["lon", "lat"]].to_numpy()
                    for radius in SHARED_RADII_KM:
                        near = tree_h.query_ball_point(xy(pts[:, 0], pts[:, 1], lat0), r=radius)
                        extra = idx_h[np.unique(np.concatenate([np.array(x, dtype=np.int64) for x in near]))] if len(near) else np.array([], dtype=np.int64)
                        t_e = g.times(hubs, np.union1d(removed, extra))
                        all_iso = np.isinf(t_e[onodes]) & served & np.isfinite(t_base[onodes])
                        row[f"isolated_pop_shared_{int(radius)}km"] = float(opop[o][np.isinf(t_e[onodes[o]])].sum())
                        row[f"isolated_pop_matched_shared_{int(radius)}km"] = float(opop[o][np.isinf(t_e[onodes[o]]) & served0[o]].sum())
                        row[f"isolated_pop_all_origins_shared_{int(radius)}km"] = float(opop[all_iso].sum())
                results.append(row)
                if row["isolated_pop"] > 0 or row["delay_30_pop"] > 0:
                    keep_next.append(s)
            if name == "G0":
                prior_iso = {r["site"]: r["isolated_pop"] for r in results if r["anchor"] == threshold and r["network"] == "G0"}
            prior = set(keep_next)
            summary[f"anchor_{threshold}_{name}"] = {"hubs": int(len(hubs)), "origins": int(len(origins)), "origin_pop": float(opop.sum()),
                                                      "served_pop": float(opop[served].sum()), "newly_served_pop": float(opop[newly].sum()), "sites_tested": int(len(cand)), "seconds": round(time.time() - t0)}
            print(region, threshold, name, summary[f"anchor_{threshold}_{name}"], flush=True)
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    res = pd.DataFrame(results)
    res = res.merge(sites[["site", "lon", "lat", "length_km", "cls", "rate_km"]], on="site", how="left")
    res.to_csv(out / f"pilot_sites_{region}.csv", index=False)
    json.dump(summary, open(out / f"pilot_summary_{region}.json", "w"), indent=1)
    res["annual_person_days"] = res["p"] * res["isolated_pop"] * CLEARANCE_DAYS
    res["annual_person_days_matched"] = res["p"] * res["isolated_pop_matched"] * CLEARANCE_DAYS
    print(res.groupby(["anchor", "network"])[["annual_person_days", "annual_person_days_matched"]].sum().round(0).to_string(), flush=True)
    print("done", region, round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
