"""Global landslide hazard on roads and the isolation of settled population

Isolation of all settled population by single road closures, country by
country, on four versions of the road map: motorway, trunk and primary roads
(major), those with secondary and tertiary roads (five), all mapped roads
(all) and all mapped roads that are not tagged as unpaved (paved).

Origins are the populated cells of each population grid. A cell joins the
nearest node of the map in use, and cells farther than 5 km from every mapped
road are counted apart. Destinations are settlements of at least 5,000, 25,000,
50,000 and 500,000 inhabitants, delineated at two density thresholds. A node
inside a settlement is a destination, and a settlement without a node of the
map inside it is joined at the node nearest its centroid. Where a country has
no settlement of a given size, its largest settlement is the destination.

Every edge of the map is closed alone. Expected closures a year on an edge are
its landslide frequency times a capture width of 70 m, and each closure lasts
three days. For major-road edges that isolate residents on the major-road map,
the fastest route between the two ends on all mapped roads is recorded.

Two further uses share the same steps. With --edges, the road network is read
from a folder that holds one edge table per country, which runs another road
map such as GRIP4. With --thin, a random share of the secondary, tertiary and
local edges is removed from the map of all roads, several times over, to see
what roads missing from the map do to the result. With --grids, only the named
population grids are read, and with --detours=0 the detour search is left out,
which serves a run that adds one population grid to a finished run. With
--maps, only the named road maps are run. The map all_roads_major_entry keeps
the residents, their entry nodes and the destinations of the major-road map
and lets them travel on all mapped roads, so that the effect of other routes
is read apart from the effect of a different entry point.

With --check, the residents behind a set of stretches are counted again by
removing each stretch and following the network that is left, and the
attachment of a sample of population cells is repeated against every node.

Usage: run_all_population.py PROJECT_FOLDER SETTLEMENT_FOLDER OUT_FOLDER WORKERS [ISO3 ...] [--edges=FOLDER] [--thin=0.1,0.2,0.3,0.5] [--seeds=3] [--check=200] [--grids=NAME,NAME] [--detours=0] [--maps=NAME,NAME]

Author: Rakibul Ahasan
"""
import json
import sys
import time
import traceback
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

ARGS = [x for x in sys.argv[1:] if not x.startswith("--")]
OPTIONS = dict(x[2:].split("=", 1) for x in sys.argv[1:] if x.startswith("--"))
PROJECT, SETTLEMENTS, OUT = Path(ARGS[0]), Path(ARGS[1]), Path(ARGS[2])
sys.path.insert(0, str(Path(__file__).resolve().parent))
EDGES = PROJECT / "network" / "global" / "edges"
COUNTRIES = PROJECT / "data" / "figures" / "naturalearth" / "ne_10m_admin_0_countries.shp"
GRIDS = {"landscan_2026": PROJECT / "data" / "population" / "landscan_global_2026" / "landscan-global-2026.tif",
         "landscan_2020": PROJECT / "data" / "population" / "landscan_global_2020" / "landscan-global-2020.tif",
         "worldpop_2020": PROJECT / "network" / "population_check" / "worldpop_1km_2020",
         "ghs_pop_2020": PROJECT / "data" / "population" / "ghs_pop_2020" / "GHS_POP_E2020_GLOBE_R2023A_4326_30ss_V1_0.tif"}
PRIMARY = "landscan_2026"
if "grids" in OPTIONS:
    GRIDS = {name: GRIDS[name] for name in OPTIONS["grids"].split(",")}
DETOURS = OPTIONS.get("detours", "1") != "0"
W, DAYS = 0.070, 3.0
BORDER_DEG = 0.03
ATTACH_KM = 5.0
SETTLEMENT_KM = {"major": 25.0, "five": 25.0, "all": 5.0, "paved": 5.0}
LEVELS = (5000, 25000, 50000, 500000)
DENSITIES = ("density_1500", "density_300")
MAPS = ("major", "five", "all", "paved")
THIN = {f"thin_{round(100 * float(share))}_{k}": (float(share), k) for share in OPTIONS.get("thin", "").split(",") if share for k in range(int(OPTIONS.get("seeds", 3)))}
if THIN:
    DENSITIES, MAPS = ("density_1500",), ("all",) + tuple(THIN)
CONTROLLED = "all_roads_major_entry"
if "maps" in OPTIONS:
    MAPS = tuple(OPTIONS["maps"].split(","))
CHECK = int(OPTIONS.get("check", 0))
CHECK_LEVEL = 50000
EARTH_KM = 6371.0088
BIN_DEG = 0.002
DETOUR_LIMIT_MIN = 720.0
DETOUR_SECONDS = 1800.0
MIDPOINT_KM = 1.0
PARALLEL = ["a", "b", "tier", "length_km"]
KEEP_PERSON_DAYS = 0.1
COLUMNS = ["u", "v", "cls", "tier", "length_km", "minutes", "rf_mean", "eq", "unpaved", "restricted", "lon", "lat", "ulon", "ulat", "vlon", "vlat"]
LARGEST = {"USA", "CHN", "IND", "BRA", "RUS", "DEU", "FRA", "IDN", "CAN", "JPN", "MEX", "GBR", "ITA"}
LARGE = {"USA", "CHN", "IND", "BRA", "RUS", "CAN", "AUS", "MEX", "IDN", "ARG", "DEU", "FRA", "JPN", "GBR", "ITA", "ESP", "POL", "TUR", "IRN", "ZAF",
         "COL", "PER", "THA", "VNM", "NGA", "PAK", "UKR", "KAZ", "DZA", "SAU", "COD", "ETH", "TZA", "PHL", "MYS", "SWE", "NOR", "FIN", "CHL", "VEN"}


def xyz(lon, lat):
    lon, lat = np.radians(np.asarray(lon, float)), np.radians(np.asarray(lat, float))
    return np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)]) * EARTH_KM


def chord(km):
    return 2.0 * EARTH_KM * np.sin(km / (2.0 * EARTH_KM))


def load_edges(polygon, iso3):
    import pyarrow.dataset as ds
    import shapely
    from pandas.api.types import union_categoricals
    frames, classes = [], []
    if "edges" in OPTIONS:
        sources = [f for f in [Path(OPTIONS["edges"]) / f"{iso3}.parquet"] if f.exists()]
    else:
        sources = []
        for folder in sorted(EDGES.glob("tx*_ty*")):
            ix, iy = (int(x[2:]) for x in folder.name.split("_"))
            if polygon.intersects(shapely.box(ix * 10.0, iy * 10.0, ix * 10.0 + 10.0, iy * 10.0 + 10.0)):
                sources.append(folder)
    for source in sources:
        t = ds.dataset(source, format="parquet").to_table(columns=COLUMNS).to_pandas()
        if not len(t):
            continue
        t = t[shapely.contains_xy(polygon, t["lon"].to_numpy(float), t["lat"].to_numpy(float))]
        t = t[~(t["restricted"].to_numpy(bool) & (t["tier"].to_numpy() == 2))]
        if not len(t):
            continue
        classes.append(t["cls"].astype(str).astype("category"))
        frames.append(pd.DataFrame({
            "u": t["u"].to_numpy(np.int64), "v": t["v"].to_numpy(np.int64), "tier": t["tier"].to_numpy(np.int8),
            "length_km": t["length_km"].to_numpy(np.float32), "minutes": t["minutes"].to_numpy(np.float32),
            "rate_km": ((t["rf_mean"].to_numpy(float) + t["eq"].to_numpy(float)) * t["length_km"].to_numpy(float)).astype(np.float32),
            "unpaved": t["unpaved"].to_numpy(bool), "lon": t["lon"].to_numpy(np.float32), "lat": t["lat"].to_numpy(np.float32),
            "ulon": t["ulon"].to_numpy(np.float32), "ulat": t["ulat"].to_numpy(np.float32), "vlon": t["vlon"].to_numpy(np.float32), "vlat": t["vlat"].to_numpy(np.float32)}))
        del t
    if not frames:
        return pd.DataFrame(columns=COLUMNS)
    e = pd.concat(frames, ignore_index=True)
    e["cls"] = union_categoricals(classes)
    return e


def window_of(src, bounds):
    from rasterio.windows import Window
    left, bottom, right, top = bounds
    t = src.transform
    c0 = max(0, int(np.floor((left - t.c) / t.a)))
    c1 = min(src.width, int(np.ceil((right - t.c) / t.a)))
    r0 = max(0, int(np.floor((top - t.f) / t.e)))
    r1 = min(src.height, int(np.ceil((bottom - t.f) / t.e)))
    if c1 <= c0 or r1 <= r0:
        return None
    return Window(c0, r0, c1 - c0, r1 - r0)


def population_cells(path, buffered, plain, others):
    """Centers and residents of the populated cells of one country: inside it, or within the border strip and inside no other country."""
    import rasterio
    from rasterio.features import geometry_mask
    with rasterio.open(path) as src:
        win = window_of(src, buffered.bounds)
        if win is None:
            return np.zeros(0), np.zeros(0), np.zeros(0)
        data = src.read(1, window=win)
        transform = src.window_transform(win)
    inside = geometry_mask([buffered], data.shape, transform, invert=True)
    core = geometry_mask([plain], data.shape, transform, invert=True)
    taken = geometry_mask(others, data.shape, transform, invert=True) if len(others) else np.zeros(data.shape, bool)
    rows, cols = np.nonzero((data > 0) & inside & (core | ~taken))
    lon = transform.c + transform.a * (cols + 0.5)
    lat = transform.f + transform.e * (rows + 0.5)
    return lon, lat, data[rows, cols].astype(float)


def sample(path, bounds, lon, lat, dtype):
    import rasterio
    out = np.zeros(len(lon), dtype)
    with rasterio.open(path) as src:
        win = window_of(src, bounds)
        if win is None:
            return out
        data = src.read(1, window=win)
        transform = src.window_transform(win)
    cols = np.floor((lon - transform.c) / transform.a).astype(np.int64)
    rows = np.floor((lat - transform.f) / transform.e).astype(np.int64)
    ok = (cols >= 0) & (cols < data.shape[1]) & (rows >= 0) & (rows < data.shape[0])
    out[ok] = data[rows[ok], cols[ok]]
    return out


def country(iso3):
    target = OUT / "countries"
    done = target / f"{iso3}_done.json"
    if done.exists():
        return iso3, "done before"
    try:
        note = run(iso3, target)
    except Exception:
        (target / f"{iso3}_error.txt").write_text(traceback.format_exc())
        return iso3, "error"
    done.write_text(json.dumps(note, indent=1))
    return iso3, note.get("status", "ok") + f" {note.get('seconds', 0)} s"


def run(iso3, target):
    import geopandas as gpd
    import shapely
    from scipy.spatial import cKDTree
    import bridge_isolation as bi
    t0 = time.time()
    world = gpd.read_file(COUNTRIES)
    mine = (world["ADM0_A3"] == iso3).to_numpy()
    plain = shapely.union_all(world.loc[mine, "geometry"].to_numpy())
    buffered = shapely.buffer(plain, BORDER_DEG)
    shapely.prepare(buffered)
    box = shapely.box(*buffered.bounds)
    others = [g for g in world.loc[~mine, "geometry"].to_numpy() if g is not None and g.intersects(box)]
    note = {"iso3": iso3}
    e = load_edges(buffered, iso3)
    if len(e) < 50:
        note["status"] = "no network"
        return note
    ids, inverse = np.unique(np.concatenate([e["u"].to_numpy(), e["v"].to_numpy()]), return_inverse=True)
    n, m0 = len(ids), len(e)
    ui, vi = inverse[:m0], inverse[m0:]
    nlon = np.zeros(n, np.float32)
    nlat = np.zeros(n, np.float32)
    nlon[ui] = e["ulon"].to_numpy()
    nlat[ui] = e["ulat"].to_numpy()
    nlon[vi] = e["vlon"].to_numpy()
    nlat[vi] = e["vlat"].to_numpy()
    del inverse
    e = e.drop(columns=["u", "v", "ulon", "ulat", "vlon", "vlat"])
    e["a"] = np.minimum(ui, vi).astype(np.int32)
    e["b"] = np.maximum(ui, vi).astype(np.int32)
    del ui, vi
    e = e[e["a"] != e["b"]]
    loaded = len(e)
    e = e.sort_values(["tier", "minutes"], kind="stable").drop_duplicates(PARALLEL).reset_index(drop=True)
    m = len(e)
    a, b = e["a"].to_numpy(np.int32), e["b"].to_numpy(np.int32)
    tier = e["tier"].to_numpy(np.int8)
    minutes, length = e["minutes"].to_numpy(np.float32), e["length_km"].to_numpy(np.float32)
    lam = e["rate_km"].to_numpy(np.float64) * W
    unpaved = e["unpaved"].to_numpy(bool)
    elon, elat = e["lon"].to_numpy(np.float32), e["lat"].to_numpy(np.float32)
    cls_code, cls_name = e["cls"].cat.codes.to_numpy(), np.asarray(e["cls"].cat.categories)
    pairs = int((~e.duplicated(["a", "b"])).sum())
    del e
    allowed = {"major": tier == 0, "five": tier <= 1, "all": np.ones(m, bool), "paved": ~unpaved}
    allowed[CONTROLLED] = allowed["all"]
    for name, (share, k) in THIN.items():
        allowed[name] = (tier == 0) | (np.random.default_rng([k, round(1000 * share), zlib.crc32(iso3.encode())]).random(m) >= share)
    indptr, nbr, eid = bi.adjacency(n, a, b)
    degree = np.diff(indptr)
    note.update(nodes=int(n), edges=int(m), edges_dropped_as_repeats=int(loaded - m), edges_sharing_both_ends_with_another=int(m - pairs),
                km=float(length.sum(dtype=np.float64)), km_by_tier=[float(length[tier == k].sum(dtype=np.float64)) for k in range(3)],
                km_unpaved=float(length[unpaved].sum(dtype=np.float64)), closures_per_year_by_tier=[float(lam[tier == k].sum()) for k in range(3)])

    cells = {}
    for name, path in GRIDS.items():
        if path.is_dir():
            path = path / f"{iso3.lower()}.tif"
        if path.exists():
            cells[name] = population_cells(path, buffered, plain, others)
    if PRIMARY not in cells or not len(cells[PRIMARY][0]):
        note["status"] = "no residents"
        return note
    grids = list(cells)
    bounds = buffered.bounds
    setpop = {d: sample(SETTLEMENTS / f"settlement_population_{d}.tif", bounds, nlon.astype(float), nlat.astype(float), np.float32) for d in DENSITIES}
    setid = {d: sample(SETTLEMENTS / f"settlement_id_{d}.tif", bounds, nlon.astype(float), nlat.astype(float), np.int32) for d in DENSITIES}
    tables = {}
    for d in DENSITIES:
        s = pd.read_csv(SETTLEMENTS / f"settlements_{d}.csv")
        s = s[(s["lon"] >= bounds[0]) & (s["lon"] <= bounds[2]) & (s["lat"] >= bounds[1]) & (s["lat"] <= bounds[3])]
        tables[d] = s[shapely.contains_xy(buffered, s["lon"].to_numpy(), s["lat"].to_numpy())].reset_index(drop=True)

    def node_tree(mask):
        nodes = np.flatnonzero(np.bincount(np.concatenate([a[mask], b[mask]]), minlength=n) > 0)
        order = nodes[np.argsort(-degree[nodes], kind="stable")]
        key = np.round(nlon[order] / BIN_DEG).astype(np.int64) * 1000000 + np.round(nlat[order] / BIN_DEG).astype(np.int64)
        _, first = np.unique(key, return_index=True)
        keep = order[first]
        middle = np.flatnonzero(mask & (length > MIDPOINT_KM))
        points = np.vstack([xyz(nlon[keep], nlat[keep]), xyz(elon[middle], elat[middle])])
        return cKDTree(points), np.concatenate([keep, a[middle]]), nodes

    tree_all, keep_all, _ = node_tree(allowed["all"])
    universe, accounting = {}, []
    for g in grids:
        lon, lat, pop = cells[g]
        p3 = xyz(lon, lat)
        dist, _ = tree_all.query(p3, distance_upper_bound=chord(ATTACH_KM))
        near = np.isfinite(dist)
        universe[g] = (p3[near], pop[near])
        accounting.append({"iso3": iso3, "grid": g, "residents": float(pop.sum()), "residents_within_5km_of_a_mapped_road": float(pop[near].sum()), "cells": int(len(pop))})
    if CHECK:
        lon, lat, pop = cells[PRIMARY]
        pick = np.random.default_rng(7).choice(len(pop), min(10 * CHECK, len(pop)), replace=False)
        p3 = xyz(lon[pick], lat[pick])
        used, _ = tree_all.query(p3)
        exact, _ = cKDTree(xyz(nlon, nlat)).query(p3)
        km = lambda c: 2.0 * EARTH_KM * np.arcsin(np.clip(c / (2.0 * EARTH_KM), 0.0, 1.0))
        pd.DataFrame({"iso3": iso3, "residents": pop[pick], "km_to_attachment_point": km(used), "km_to_nearest_node": km(exact),
                      "within_5_km_as_run": km(used) <= ATTACH_KM, "within_5_km_of_nearest_node": km(exact) <= ATTACH_KM}).to_csv(target / f"{iso3}_attachment_check.csv", index=False)
    del cells
    pd.DataFrame(accounting).to_csv(target / f"{iso3}_population.csv", index=False)

    cell_index = (np.floor(nlat.astype(float)).astype(np.int64) + 90) * 360 + np.floor(nlon.astype(float)).astype(np.int64) + 180
    totals, edge_frames, cell_frames, candidates = [], [], [], {}
    for name in MAPS:
        base = "major" if name == CONTROLLED else name
        tree, keep, nodes = (tree_all, keep_all, None) if base == "all" else node_tree(allowed[base])
        if not len(keep):
            continue
        on_map = np.zeros(n, bool)
        on_map[nodes if nodes is not None else np.flatnonzero(degree > 0)] = True
        weights = np.zeros((n, len(grids)))
        for k, g in enumerate(grids):
            p3, pop = universe[g]
            if len(pop):
                _, j = tree.query(p3)
                weights[:, k] = np.bincount(keep[j], weights=pop, minlength=n)
        for d in DENSITIES:
            table = tables[d]
            for level in LEVELS:
                rule = "size"
                chosen = table[table["population"] >= level]
                inside = on_map & (setpop[d] >= level)
                if not len(chosen) and not inside.any():
                    rule = "largest settlement"
                    here = np.where(on_map, setpop[d], 0.0)
                    if len(table):
                        chosen = table.nlargest(1, "population")
                        inside = on_map & np.isin(setid[d], chosen["settlement"].to_numpy()) & (setpop[d] > 0)
                    elif here.max() > 0:
                        inside = on_map & (setid[d] == setid[d][int(np.argmax(here))])
                    else:
                        continue
                destinations = [np.flatnonzero(inside)]
                found = np.unique(setid[d][inside])
                missing = chosen[~chosen["settlement"].isin(found)]
                if len(missing):
                    dist, j = tree.query(xyz(missing["lon"].to_numpy(), missing["lat"].to_numpy()), distance_upper_bound=chord(SETTLEMENT_KM.get(base, ATTACH_KM)))
                    destinations.append(keep[j[np.isfinite(dist)]])
                destinations = np.unique(np.concatenate(destinations))
                if not len(destinations):
                    continue
                s = bi.Search(n, indptr, nbr, eid, allowed[name], destinations)
                cum = s.along(lam, tier, 3)
                every = cum.sum(axis=1)
                served = s.served
                if name == CONTROLLED:
                    served = served & bi.Search(n, indptr, nbr, eid, allowed["major"], destinations).served
                w_served = np.where(served[:, None], weights, 0.0)
                for k, g in enumerate(grids):
                    w = w_served[:, k]
                    totals.append({"iso3": iso3, "map": name, "density": d, "level": level, "destination_rule": rule, "grid": g, "destination_nodes": int(len(destinations)),
                                   "settlements": int(len(found)) + int(len(missing)), "residents_attached": float(weights[:, k].sum()), "residents_with_a_route": float(w.sum()),
                                   "person_days_major_closures": DAYS * float(w @ cum[:, 0]), "person_days_secondary_tertiary_closures": DAYS * float(w @ cum[:, 1]),
                                   "person_days_local_closures": DAYS * float(w @ cum[:, 2]), "residents_isolated_once_a_year": float(w @ (1.0 - np.exp(-every))),
                                   "residents_isolated_once_a_year_major_closures": float(w @ (1.0 - np.exp(-cum[:, 0])))})
                k0 = grids.index(PRIMARY)
                w = w_served[:, k0]
                frame = pd.DataFrame({"cell": cell_index, "residents": w, "person_days": DAYS * w * every, "person_days_major_closures": DAYS * w * cum[:, 0]})
                frame = frame[frame["residents"] > 0].groupby("cell", as_index=False).sum()
                cell_frames.append(frame.assign(iso3=iso3, map=name, density=d, level=level))
                del cum, every, frame
                behind = s.behind(w_served)
                edges = s.edges
                person_days = DAYS * lam[edges] * behind[:, k0]
                hit = person_days >= KEEP_PERSON_DAYS
                if CHECK and name == "all" and d == DENSITIES[0] and level == CHECK_LEVEL:
                    from scipy.sparse import coo_matrix
                    from scipy.sparse.csgraph import connected_components
                    order = np.argsort(-person_days, kind="stable")
                    pick = np.unique(np.r_[order[:CHECK], np.random.default_rng(7).choice(len(edges), min(CHECK, len(edges)), replace=False)])
                    rows = []
                    for i in pick:
                        keep_edge = allowed[name].copy()
                        keep_edge[edges[i]] = False
                        _, label = connected_components(coo_matrix((np.ones(int(keep_edge.sum()), np.int8), (a[keep_edge], b[keep_edge])), shape=(n, n)), directed=False)
                        cut = served & ~np.isin(label, np.unique(label[destinations]))
                        rows.append({"iso3": iso3, "edge": int(edges[i]), "closures_per_year": lam[edges[i]], "residents_behind_by_bridge_search": behind[i, k0],
                                     "residents_behind_by_removal": float(weights[cut, k0].sum())})
                    pd.DataFrame(rows).to_csv(target / f"{iso3}_direct_check.csv", index=False)
                out = pd.DataFrame({"iso3": iso3, "map": name, "density": d, "level": level, "edge": edges[hit], "node_a": ids[a[edges[hit]]], "node_b": ids[b[edges[hit]]],
                                    "tier": tier[edges[hit]], "cls": cls_name[cls_code[edges[hit]]], "lon": elon[edges[hit]], "lat": elat[edges[hit]],
                                    "length_km": length[edges[hit]], "minutes": minutes[edges[hit]], "unpaved": unpaved[edges[hit]], "closures_per_year": lam[edges[hit]]})
                for k, g in enumerate(grids):
                    out[f"residents_behind_{g}"] = behind[hit, k]
                edge_frames.append(out)
                if name == "major" and d == DENSITIES[0]:
                    for edge, value in zip(edges[hit], person_days[hit]):
                        candidates[int(edge)] = max(candidates.get(int(edge), 0.0), float(value))
                del behind, s, w_served
        del weights, tree

    pd.DataFrame(totals).to_csv(target / f"{iso3}_totals.csv", index=False)
    if edge_frames:
        pd.concat(edge_frames, ignore_index=True).to_parquet(target / f"{iso3}_edges.parquet", index=False)
    if cell_frames:
        pd.concat(cell_frames, ignore_index=True).to_csv(target / f"{iso3}_cells.csv", index=False)

    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    _, component = connected_components(coo_matrix((np.ones(m, np.int8), (a, b)), shape=(n, n)), directed=False)
    _, one_each = np.unique(component, return_index=True)
    part_km = np.bincount(component[a], weights=length)
    note["km_outside_largest_connected_part"], note["connected_parts"] = float(part_km.sum() - part_km.max()), int(len(part_km))
    del component
    s = bi.Search(n, indptr, nbr, eid, allowed["all"], one_each)
    plain_bridge = np.zeros(m, bool)
    plain_bridge[s.edges] = True
    del s
    edge_cell = (np.floor(elat.astype(float)).astype(np.int64) + 90) * 360 + np.floor(elon.astype(float)).astype(np.int64) + 180
    roads = pd.DataFrame({"cell": edge_cell, "tier": tier, "km": length.astype(float), "km_no_alternative": np.where(plain_bridge, length, 0.0).astype(float),
                          "km_unpaved": np.where(unpaved, length, 0.0).astype(float), "closures_per_year": lam,
                          "km_with_hazard": np.where(lam > 0, length, 0.0).astype(float)}).groupby(["cell", "tier"], as_index=False).sum()
    roads.assign(iso3=iso3).to_csv(target / f"{iso3}_roads_by_cell.csv", index=False)
    note["km_no_alternative_by_tier"] = [float(length[plain_bridge & (tier == k)].sum(dtype=np.float64)) for k in range(3)]

    if candidates and DETOURS:
        chosen = sorted(candidates, key=candidates.get, reverse=True)
        dist, stamp = np.zeros(n), np.zeros(n, np.int32)
        back_node, back_edge = np.zeros(n, np.int32), np.zeros(n, np.int32)
        rate = lam.astype(np.float32)
        rows, started, searched = [], time.time(), 0
        for edge in chosen:
            row = {"iso3": iso3, "edge": edge, "node_a": ids[a[edge]], "node_b": ids[b[edge]], "lon": elon[edge], "lat": elat[edge], "length_km": length[edge],
                   "minutes": minutes[edge], "unpaved": bool(unpaved[edge]), "closures_per_year": lam[edge], "person_days_major_map_largest": candidates[edge],
                   "no_alternative_on_all_roads": bool(plain_bridge[edge])}
            if not plain_bridge[edge]:
                if time.time() - started > DETOUR_SECONDS:
                    break
                searched += 1
                t, km, rough, hazard = bi.detour(indptr, nbr, eid, allowed["all"], minutes, length, unpaved, rate, int(a[edge]), int(b[edge]), edge,
                                                 DETOUR_LIMIT_MIN, dist, stamp, searched, back_node, back_edge)
                row.update(detour_minutes=t, detour_km=km, detour_unpaved_km=rough, detour_closures_per_year=hazard)
            rows.append(row)
        pd.DataFrame(rows).to_csv(target / f"{iso3}_detours.csv", index=False)
        note["detour_candidates"], note["detours_recorded"], note["detours_searched"] = len(candidates), len(rows), searched
    note["status"] = "ok"
    note["seconds"] = round(time.time() - t0, 1)
    return note


def launch(names, workers):
    import subprocess
    waiting, running = list(names), {}
    while waiting or running:
        while waiting and len(running) < workers:
            iso3 = waiting.pop(0)
            running[iso3] = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), str(PROJECT), str(SETTLEMENTS), str(OUT), "one", iso3] + [f"--{k}={v}" for k, v in OPTIONS.items()])
        for iso3, process in list(running.items()):
            if process.poll() is not None:
                del running[iso3]
                if process.returncode != 0:
                    print(time.strftime("%H:%M:%S"), iso3, "stopped with code", process.returncode, flush=True)
        time.sleep(1.0)


def main():
    import geopandas as gpd
    target = OUT / "countries"
    target.mkdir(parents=True, exist_ok=True)
    if ARGS[3] == "one":
        print(time.strftime("%H:%M:%S"), *country(ARGS[4]), flush=True)
        return
    names = ARGS[4:] or sorted(set(gpd.read_file(COUNTRIES)["ADM0_A3"]))
    workers = int(ARGS[3])
    launch([x for x in names if x not in LARGE], workers)
    launch([x for x in names if x in LARGE and x not in LARGEST], min(workers, 2))
    launch([x for x in names if x in LARGEST], 1)
    launch([x for x in names if not (target / f"{x}_done.json").exists() and not (target / f"{x}_error.txt").exists()], 1)
    print("finished", flush=True)


if __name__ == "__main__":
    main()
