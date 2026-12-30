"""Global landslide hazard on roads and the isolation of mountain cities

Road segments of one downloaded file are split at their junctions into edges,
which receive length, travel time and landslide frequency and are written by
10-degree tile.

Author: Rakibul Ahasan
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import rasterio
import shapely
from rasterio.windows import Window

HERE = Path(__file__).resolve().parent.parent
ROOT = HERE.parents[1]
HAZARD = ROOT / "data" / "raw" / "landslide_hazard_arup"
LAYERS = {"rf_mean": "LS_RF_Mean_1980-2018_COG.tif", "rf_med": "LS_RF_Median_1980-2018_COG.tif", "eq": "ls_eq_tiled.tif"}
TIER = {"motorway": 0, "trunk": 0, "primary": 0, "secondary": 1, "tertiary": 1, "residential": 2, "unclassified": 2, "living_street": 2}
SPEED = {"motorway": 90.0, "trunk": 70.0, "primary": 60.0, "secondary": 50.0, "tertiary": 40.0, "residential": 25.0,
         "unclassified": 25.0, "living_street": 25.0}
UNPAVED = ("unpaved", "gravel", "dirt")
FRACTIONS = (0.25, 0.5, 0.75)
BLOCK = 2048


def haversine_km(lon1, lat1, lon2, lat2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 2 * 6371.0088 * np.arcsin(np.sqrt(a))


def sample(path, lon, lat):
    """Raster values at points, read block by block."""
    out = np.zeros(len(lon), dtype=np.float32)
    with rasterio.open(path) as src:
        inv = ~src.transform
        col = np.floor(inv.a * lon + inv.b * lat + inv.c).astype(np.int64)
        row = np.floor(inv.d * lon + inv.e * lat + inv.f).astype(np.int64)
        inside = (col >= 0) & (col < src.width) & (row >= 0) & (row < src.height)
        idx = np.nonzero(inside)[0]
        block = (row[idx] // BLOCK) * 100000 + col[idx] // BLOCK
        order = np.argsort(block, kind="stable")
        idx, block = idx[order], block[order]
        starts = np.r_[0, np.nonzero(np.diff(block))[0] + 1, len(idx)]
        for a, b in zip(starts[:-1], starts[1:]):
            r0, c0 = int(block[a] // 100000) * BLOCK, int(block[a] % 100000) * BLOCK
            h, w = min(BLOCK, src.height - r0), min(BLOCK, src.width - c0)
            data = src.read(1, window=Window(c0, r0, w, h))
            v = data[row[idx[a:b]] - r0, col[idx[a:b]] - c0].astype(np.float32)
            if src.nodata is not None:
                v[v == src.nodata] = 0.0
            v[~np.isfinite(v)] = 0.0
            out[idx[a:b]] = np.clip(v, 0.0, None)
    return out


def main(stem):
    t0 = time.time()
    done = HERE / "edges" / "_done" / f"{stem}.json"
    if done.exists():
        return
    table = pq.read_table(HERE / "overture" / f"{stem}.parquet")
    cls = table["class"].combine_chunks().dictionary_encode()
    names = np.array(cls.dictionary.to_pylist(), dtype=object)
    cls_code = cls.indices.to_numpy(zero_copy_only=False)
    geoms = shapely.from_wkb(table["geometry"].to_numpy(zero_copy_only=False))
    coords, index = shapely.get_coordinates(geoms, return_index=True)
    step = haversine_km(coords[:-1, 0], coords[:-1, 1], coords[1:, 0], coords[1:, 1])
    step[index[1:] != index[:-1]] = 0.0
    seg_km = np.bincount(index[:-1], weights=step, minlength=len(geoms))
    del coords, index, step

    conn = table["connectors"].combine_chunks()
    parent = pc.list_parent_indices(conn).to_numpy()
    flat = pc.list_flatten(conn)
    cid = pd.util.hash_array(flat.field("connector_id").to_numpy(zero_copy_only=False)).view(np.int64)
    at = flat.field("at").to_numpy(zero_copy_only=False).astype(float)
    order = np.lexsort((at, parent))
    parent, cid, at = parent[order], cid[order], at[order]
    pair = np.nonzero(parent[1:] == parent[:-1])[0]
    seg, u, v, a0, a1 = parent[pair], cid[pair], cid[pair + 1], at[pair], at[pair + 1]
    length = (a1 - a0) * seg_km[seg]
    ok = (length > 0) & (u != v)
    seg, u, v, a0, a1, length = seg[ok], u[ok], v[ok], a0[ok], a1[ok], length[ok]

    g = geoms[seg]
    point = {f: shapely.line_interpolate_point(g, a0 + (a1 - a0) * f, normalized=True) for f in (0.0, 1.0) + FRACTIONS}
    xy = {f: (shapely.get_x(p), shapely.get_y(p)) for f, p in point.items()}
    del point, g, geoms
    rates = {}
    for name, file in LAYERS.items():
        rates[name] = sum(sample(HAZARD / file, *xy[f]) for f in FRACTIONS) / len(FRACTIONS)
    surface = np.array(table["surface"].to_pylist(), dtype=object)[seg]
    access = table["access_restrictions"].to_numpy(zero_copy_only=False)[seg]
    edge_cls = names[cls_code[seg]]
    unpaved = np.isin(surface, UNPAVED)
    speed = np.array([SPEED[c] for c in names])[cls_code[seg]] * np.where(unpaved, 0.6, 1.0)
    lon, lat = xy[0.5]
    edges = pd.DataFrame({
        "u": u, "v": v, "cls": pd.Categorical(edge_cls, categories=list(TIER)),
        "tier": np.array([TIER[c] for c in names], dtype=np.int8)[cls_code[seg]],
        "length_km": length.astype(np.float32), "minutes": (60.0 * length / speed).astype(np.float32),
        "rf_mean": rates["rf_mean"], "rf_med": rates["rf_med"], "eq": rates["eq"], "unpaved": unpaved,
        "restricted": np.array([(a is not None and "denied" in a and "when" not in a) for a in access]),
        "lon": lon.astype(np.float32), "lat": lat.astype(np.float32),
        "ulon": xy[0.0][0].astype(np.float32), "ulat": xy[0.0][1].astype(np.float32),
        "vlon": xy[1.0][0].astype(np.float32), "vlat": xy[1.0][1].astype(np.float32)})
    tx = np.floor(lon / 10.0).astype(int)
    ty = np.floor(lat / 10.0).astype(int)
    for (ix, iy), part in edges.groupby([tx, ty]):
        out = HERE / "edges" / f"tx{ix}_ty{iy}"
        out.mkdir(parents=True, exist_ok=True)
        part.to_parquet(out / f"{stem}.parquet", index=False)
    done.parent.mkdir(parents=True, exist_ok=True)
    summary = {"file": stem, "segments": int(table.num_rows), "edges": int(len(edges)),
               "km_by_tier": {int(k): float(x) for k, x in edges.groupby("tier")["length_km"].sum().items()},
               "km_with_hazard": float(edges.loc[(edges["rf_mean"] + edges["eq"]) > 0, "length_km"].sum()), "seconds": round(time.time() - t0)}
    json.dump(summary, open(done, "w"))
    print(summary, flush=True)


if __name__ == "__main__":
    for s in sys.argv[1:]:
        main(s)
