"""Global landslide hazard on roads and the isolation of settled population

Reproduces the isolation of urban centers on the network of five road classes
with the bridge search: closures of single strategic edges, urban centers of at
least 50,000 inhabitants as origins and the central anchor rule. The totals are
compared with the closures by stretch of the frozen release.

Usage: reproduce_city_totals.py PROJECT_FOLDER OUT_FOLDER WORKERS [ISO3 ...]

Author: Rakibul Ahasan
"""
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT, OUT = Path(sys.argv[1]), Path(sys.argv[2])
sys.path[:0] = [str(Path(__file__).resolve().parent), str(PROJECT / "network" / "global" / "scripts"), str(PROJECT / "network" / "pilot" / "scripts")]
W, DAYS = 0.070, 3.0


def country(iso3):
    import geopandas as gpd
    import shapely
    from scipy.spatial import cKDTree
    import run_country as rc
    from run_pilot_experiments import Graph, xy
    from bridge_isolation import isolation_by_edge
    t0 = time.time()
    world = gpd.read_file(rc.COUNTRIES)
    code = "ADM0_A3" if "ADM0_A3" in world.columns else "ISO_A3"
    shape = world.loc[world[code] == iso3, "geometry"].to_numpy()
    centers_all = pd.read_csv(PROJECT / "data" / "ancillary" / "U1_urban_centers.csv")
    other = pd.read_csv(PROJECT / "network" / "population_check" / "center_population_check.csv").set_index("uc_id")["worldpop_footprint_plus_5km"]
    rows = []
    if not len(shape):
        return rows
    polygon = shapely.buffer(shapely.union_all(shape), rc.BORDER_DEG)
    shapely.prepare(polygon)
    edges = rc.load(polygon, 1)
    if len(edges) < 50 or not (edges["tier"] == 0).any():
        return rows
    ids, inverse = np.unique(np.concatenate([edges["u"].to_numpy(), edges["v"].to_numpy()]), return_inverse=True)
    m, n = len(edges), len(ids)
    edges["u"], edges["v"] = inverse[:m], inverse[m:]
    nlon = np.zeros(n); nlat = np.zeros(n)
    nlon[edges["u"]] = edges["ulon"]; nlat[edges["u"]] = edges["ulat"]; nlon[edges["v"]] = edges["vlon"]; nlat[edges["v"]] = edges["vlat"]
    edges["rate_km"] = (edges["rf_mean"].astype(float) + edges["eq"].astype(float)) * edges["length_km"].astype(float)
    edges["minutes"] = edges["minutes"].astype(float)
    lat0 = float(np.mean(nlat))
    strategic = np.unique(np.concatenate([edges.loc[edges.tier == 0, "u"], edges.loc[edges.tier == 0, "v"]]))
    tree = cKDTree(xy(nlon[strategic], nlat[strategic], lat0))
    g0, g1 = Graph(edges[edges.tier == 0], n), Graph(edges[edges.tier <= 1], n)
    in1 = g1.edge_index(g0.key)
    assert (in1 >= 0).all()
    rate, length = g0.e["rate_km"].to_numpy(float), g0.e["length_km"].to_numpy(float)
    a1, b1 = g1.e["a"].to_numpy(np.int64), g1.e["b"].to_numpy(np.int64)
    a0, b0 = g0.e["a"].to_numpy(np.int64), g0.e["b"].to_numpy(np.int64)
    for basis in ("tabulated", "lower"):
        centers = centers_all.copy()
        if basis == "lower":
            centers["p15"] = np.minimum(centers["p15"], centers["uc_id"].map(other).fillna(centers["p15"]))
        centers = centers[(centers["iso3"] == iso3) & (centers["p15"] >= 50000)].copy()
        if len(centers) < 2:
            continue
        dist, j = tree.query(xy(centers["x"].to_numpy(), centers["y"].to_numpy(), lat0))
        centers["node"] = strategic[j]
        attached = centers[dist <= rc.ATTACH_KM].reset_index(drop=True)
        size = attached["p15"].to_numpy(float)
        hub = size >= 500000
        if not hub.any() and len(size):
            hub[np.argmax(size)] = True
        hubs = attached.loc[hub, "node"].to_numpy()
        origins = attached[~hub]
        if not len(hubs) or not len(origins):
            continue
        weights = np.zeros((n, 1))
        np.add.at(weights[:, 0], origins["node"].to_numpy(), origins["p15"].to_numpy(float))
        behind0, served0 = isolation_by_edge(n, a0, b0, hubs, weights)
        weights[~served0] = 0.0
        behind1, _ = isolation_by_edge(n, a1, b1, hubs, weights)
        for name, behind in (("strategic", behind0[:, 0]), ("five_classes", behind1[in1, 0])):
            hit = (behind > 0) & (rate > 0)
            rows.append({"iso3": iso3, "basis": basis, "network": name, "person_days": float((rate * W * behind * DAYS)[hit].sum()),
                         "isolating_edges": int(hit.sum()), "isolating_km": float(length[hit].sum()), "served_origin_population": float(weights.sum()),
                         "edges": len(a1), "seconds": round(time.time() - t0, 1)})
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    names = sys.argv[4:] or sorted(p.stem[8:] for p in (PROJECT / "network" / "global" / "results").glob("summary_*.json"))
    done = OUT / "city_totals_by_bridge_search.csv"
    have = set(pd.read_csv(done)["iso3"]) if done.exists() else set()
    names = [x for x in names if x not in have]
    with Pool(int(sys.argv[3]), maxtasksperchild=1) as pool:
        for rows in pool.imap_unordered(country, names):
            if rows:
                pd.DataFrame(rows).to_csv(done, mode="a", header=not done.exists(), index=False)
                print(rows[0]["iso3"], [(r["basis"], r["network"], round(r["person_days"])) for r in rows], rows[-1]["seconds"], flush=True)
    print("finished", flush=True)


if __name__ == "__main__":
    main()
