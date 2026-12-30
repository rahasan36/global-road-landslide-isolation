"""Global landslide hazard on roads and the isolation of settled population

Builds a road network from the GRIP4 vector lines of one country at a time.
Lines that share a vertex with the end of another line are joined there. A
loose end, which shares its position with no other vertex, is joined to the
nearest vertex of another line within 50 m. The pieces become edges
with length, travel time and landslide frequency, in the same table layout as
the main road network, one file per country.

GRIP4 road types 1 and 2 (highways and primary roads) are the major class,
types 3 and 4 (secondary and tertiary roads) the second class, and type 5 and
unspecified types the local class. Roads recorded as closed or under
construction are left out. The surface field is not used.

Usage: build_grip4_edges.py PROJECT_FOLDER GRIP4_GEODATABASE OUT_FOLDER [ISO3 ...]

Author: Rakibul Ahasan
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyogrio
import shapely
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

PROJECT, GDB, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sys.path.insert(0, str(PROJECT / "network" / "global" / "scripts"))
from build_edges import HAZARD, LAYERS, haversine_km, sample  # noqa: E402

COUNTRIES = PROJECT / "data" / "figures" / "naturalearth" / "ne_10m_admin_0_countries.shp"
JOIN_KM = 0.050
EARTH_KM = 6371.0088
TIER = np.array([2, 0, 0, 1, 1, 2], dtype=np.int8)
SPEED = np.array([25.0, 90.0, 60.0, 50.0, 40.0, 25.0])
NAME = np.array(["unspecified", "highway", "primary", "secondary", "tertiary", "local"], dtype=object)
FRACTIONS = (0.25, 0.5, 0.75)
NEIGHBORS = 8


def xyz(lon, lat):
    lon, lat = np.radians(lon), np.radians(lat)
    return np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)]) * EARTH_KM


def build(iso3, code):
    t0 = time.time()
    layer = pyogrio.list_layers(GDB)[0][0]
    roads = pyogrio.read_dataframe(GDB, layer=layer, columns=["GP_RTP", "GP_REX", "GP_RSE", "GP_RCY"], where=f"GP_RCY = {int(code)}")
    note = {"iso3": iso3, "lines_read": int(len(roads))}
    roads = roads[~roads["GP_REX"].isin([3, 4]) & roads.geometry.notna()]
    if not len(roads):
        return note
    lines, parent = shapely.get_parts(roads.geometry.to_numpy(), return_index=True)
    kind = np.clip(roads["GP_RTP"].to_numpy(np.int64)[parent], 0, 5)
    surface = roads["GP_RSE"].to_numpy(np.int64)[parent]
    coords, line = shapely.get_coordinates(lines, return_index=True)
    first = np.r_[True, line[1:] != line[:-1]]
    last = np.r_[first[1:], True]
    key = np.round(coords[:, 0] * 1e6).astype(np.int64) * 1_000_000_000 + np.round(coords[:, 1] * 1e6).astype(np.int64)
    ends = first | last
    _, same_place, times = np.unique(key, return_inverse=True, return_counts=True)
    loose = np.flatnonzero(ends & (times[same_place] == 1))
    reach = 2.0 * EARTH_KM * np.sin(JOIN_KM / (2.0 * EARTH_KM))
    dist, near = cKDTree(xyz(coords[:, 0], coords[:, 1])).query(xyz(coords[loose, 0], coords[loose, 1]), k=NEIGHBORS, distance_upper_bound=reach)
    target = np.full(len(loose), -1, np.int64)
    for k in range(NEIGHBORS):
        fits = np.isfinite(dist[:, k]) & (target < 0)
        candidate = np.where(fits, near[:, k], 0)
        fits &= line[candidate] != line[loose]
        target[fits] = candidate[fits]
    joined = target >= 0
    is_node = ends | np.isin(key, key[ends])
    is_node[target[joined]] = True
    at = np.flatnonzero(is_node)
    places, exact = np.unique(key[at], return_inverse=True)
    a, b = np.searchsorted(places, key[loose[joined]]), np.searchsorted(places, key[target[joined]])
    _, node = connected_components(coo_matrix((np.ones(len(a), np.int8), (a, b)), shape=(len(places), len(places))), directed=False)
    node = node[exact]
    same = line[at[1:]] == line[at[:-1]]
    start, stop = at[:-1][same], at[1:][same]
    u, v = node[:-1][same].astype(np.int64), node[1:][same].astype(np.int64)
    step = haversine_km(coords[:-1, 0], coords[:-1, 1], coords[1:, 0], coords[1:, 1])
    step[line[1:] != line[:-1]] = 0.0
    along = np.r_[0.0, np.cumsum(step)]
    length = along[stop] - along[start]
    ok = (length > 0) & (u != v)
    start, stop, u, v, length = start[ok], stop[ok], u[ok], v[ok], length[ok]
    pairs = a

    def point(fraction):
        d = along[start] + fraction * length
        j = np.clip(np.searchsorted(along, d, side="right") - 1, start, stop - 1)
        t = np.where(step[j] > 0, (d - along[j]) / np.maximum(step[j], 1e-12), 0.0)
        return coords[j, 0] + t * (coords[j + 1, 0] - coords[j, 0]), coords[j, 1] + t * (coords[j + 1, 1] - coords[j, 1])

    xy = {f: point(f) for f in FRACTIONS}
    rates = {name: sum(sample(HAZARD / file, *xy[f]) for f in FRACTIONS) / len(FRACTIONS) for name, file in LAYERS.items()}
    k = kind[line[start]]
    unpaved = np.zeros(len(u), bool)
    speed = SPEED[k]
    edges = pd.DataFrame({
        "u": u, "v": v, "cls": pd.Categorical(NAME[k], categories=list(NAME)), "tier": TIER[k],
        "length_km": length.astype(np.float32), "minutes": (60.0 * length / speed).astype(np.float32),
        "rf_mean": rates["rf_mean"], "rf_med": rates["rf_med"], "eq": rates["eq"], "unpaved": unpaved, "restricted": np.zeros(len(u), bool),
        "lon": xy[0.5][0].astype(np.float32), "lat": xy[0.5][1].astype(np.float32),
        "ulon": coords[start, 0].astype(np.float32), "ulat": coords[start, 1].astype(np.float32),
        "vlon": coords[stop, 0].astype(np.float32), "vlat": coords[stop, 1].astype(np.float32)})
    edges.to_parquet(OUT / f"{iso3}.parquet", index=False)
    nodes = int(node.max()) + 1
    _, part = connected_components(coo_matrix((np.ones(len(u), np.int8), (u, v)), shape=(nodes, nodes)), directed=False)
    km = np.bincount(part[u], weights=length)
    note.update(lines_used=int(len(lines)), loose_ends=int(len(loose)), loose_ends_joined_within_50_m=int(len(pairs)), nodes=nodes, edges=int(len(edges)), km=float(length.sum()),
                km_by_tier=[float(length[TIER[k] == i].sum()) for i in range(3)], km_surface_recorded=float(length[surface[line[start]] > 0].sum()),
                km_with_hazard=float(length[(rates["rf_mean"] + rates["eq"]) > 0].sum()),
                km_outside_largest_connected_part=float(km.sum() - km.max()), connected_parts=int(len(km)), seconds=round(time.time() - t0, 1))
    return note


def main():
    import geopandas as gpd
    OUT.mkdir(parents=True, exist_ok=True)
    world = gpd.read_file(COUNTRIES, columns=["ADM0_A3", "ISO_N3", "ISO_N3_EH"], ignore_geometry=True)
    codes = {r.ADM0_A3: (r.ISO_N3 if str(r.ISO_N3).lstrip("-").isdigit() and int(r.ISO_N3) > 0 else r.ISO_N3_EH) for r in world.itertuples()}
    names = sys.argv[4:]
    if not names:
        layer = pyogrio.list_layers(GDB)[0][0]
        present = set(pd.unique(pyogrio.read_dataframe(GDB, layer=layer, columns=["GP_RCY"], read_geometry=False)["GP_RCY"]).astype(int).tolist())
        names = sorted(k for k, c in codes.items() if str(c).lstrip("-").isdigit() and int(c) in present)
    for iso3 in names:
        done = OUT / f"{iso3}_done.json"
        if done.exists() or not str(codes.get(iso3, "")).lstrip("-").isdigit() or int(codes[iso3]) <= 0:
            continue
        note = build(iso3, codes[iso3])
        done.write_text(json.dumps(note, indent=1))
        print(note, flush=True)


if __name__ == "__main__":
    main()
