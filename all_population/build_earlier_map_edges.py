"""Global landslide hazard on roads and the isolation of settled population

Builds the road map of an earlier date from the main road network. An edge of
the main network is kept when its midpoint lies on a road of an earlier
OpenStreetMap extract, within one grid cell of about 33 m. The kept edges carry
the length, class and landslide frequency of the main network, so the two maps
differ only in which roads were already mapped. Edges outside the boundary of
the extract are kept, because the extract says nothing about them.

Roads of the extract are ways tagged as a road for vehicles, from motorways to
tracks and service roads. The result is one edge table per country in the
layout of the main network.

Usage: build_earlier_map_edges.py PROJECT_FOLDER EXTRACT_FOLDER BOUNDARY_FILE OUT_FOLDER DATE ISO3=EXTRACT_NAME [...]

Author: Rakibul Ahasan
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import shapely

PROJECT, EXTRACTS, BOUNDARIES, OUT, DATE = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), sys.argv[5]
EDGES = PROJECT / "network" / "global" / "edges"
COUNTRIES = PROJECT / "data" / "figures" / "naturalearth" / "ne_10m_admin_0_countries.shp"
BORDER_DEG = 0.03
CELL_DEG = 0.0003
STEP_DEG = 0.0001
ROADS = {"motorway", "trunk", "primary", "secondary", "tertiary", "unclassified", "residential", "living_street", "motorway_link", "trunk_link", "primary_link",
         "secondary_link", "tertiary_link", "road", "track", "service"}
CHUNK = 200000


def boundary(name):
    """Polygon of one extract from the boundary file, which holds one Osmosis polygon file per extract after a line '### name'."""
    text = BOUNDARIES.read_text().split("### ")
    block = next(b for b in text if b.split("\n", 1)[0].strip() == name)
    lines = block.split("\n")[2:]
    shells, holes, ring, hole = [], [], [], False
    for line in lines:
        s = line.strip()
        if not s:
            continue
        if s == "END":
            if ring:
                (holes if hole else shells).append(shapely.Polygon(ring))
            ring = []
            continue
        parts = s.split()
        if len(parts) == 2 and all(p.replace(".", "").replace("-", "").replace("E", "").replace("e", "").replace("+", "").isdigit() for p in parts):
            ring.append((float(parts[0]), float(parts[1])))
        else:
            hole, ring = s.startswith("!"), []
    area = shapely.union_all(shells)
    return shapely.difference(area, shapely.union_all(holes)) if holes else area


def cells(lon, lat):
    return np.floor(lon / CELL_DEG).astype(np.int64) * 10_000_000 + np.floor(lat / CELL_DEG).astype(np.int64)


def crossed(lon, lat, first):
    """Cells crossed by lines given as vertices, where first marks the first vertex of each line."""
    dx, dy = np.diff(lon), np.diff(lat)
    inside = ~first[1:]
    pieces = np.maximum(1, np.ceil(np.hypot(dx, dy) / STEP_DEG)).astype(np.int64)
    pieces[~inside] = 1
    index = np.repeat(np.arange(len(dx)), pieces)
    offset = np.arange(len(index)) - np.repeat(np.cumsum(pieces) - pieces, pieces)
    t = np.where(inside[index], offset / pieces[index], 0.0)
    return np.unique(np.concatenate([cells(lon[index] + t * dx[index], lat[index] + t * dy[index]), cells(lon, lat)]))


def road_cells(path):
    """Grid cells crossed by the roads of an extract."""
    import osmium
    found, lons, lats, starts, ways = [], [], [], [], 0

    def flush():
        if not lons:
            return
        first = np.zeros(len(lons), bool)
        first[np.asarray(starts)] = True
        found.append(crossed(np.asarray(lons), np.asarray(lats), first))
        lons.clear(), lats.clear(), starts.clear()

    for way in osmium.FileProcessor(str(path)).with_locations().with_filter(osmium.filter.KeyFilter("highway")):
        if not way.is_way() or way.tags.get("highway") not in ROADS:
            continue
        points = [(n.lon, n.lat) for n in way.nodes if n.location.valid()]
        if len(points) < 2:
            continue
        starts.append(len(lons))
        lons.extend(p[0] for p in points)
        lats.extend(p[1] for p in points)
        ways += 1
        if len(lons) > CHUNK * 10:
            flush()
            found[:] = [np.unique(np.concatenate(found))]
    flush()
    return (np.unique(np.concatenate(found)) if found else np.zeros(0, np.int64)), ways


def build(iso3, name):
    import geopandas as gpd
    import pyarrow.dataset as ds
    t0 = time.time()
    world = gpd.read_file(COUNTRIES)
    polygon = shapely.buffer(shapely.union_all(world.loc[world["ADM0_A3"] == iso3, "geometry"].to_numpy()), BORDER_DEG)
    shapely.prepare(polygon)
    extent = boundary(name)
    shapely.prepare(extent)
    occupied, ways = road_cells(EXTRACTS / f"{name}-{DATE}.osm.pbf")
    frames = []
    for folder in sorted(EDGES.glob("tx*_ty*")):
        ix, iy = (int(x[2:]) for x in folder.name.split("_"))
        if not polygon.intersects(shapely.box(ix * 10.0, iy * 10.0, ix * 10.0 + 10.0, iy * 10.0 + 10.0)):
            continue
        t = ds.dataset(folder, format="parquet").to_table().to_pandas()
        if len(t):
            frames.append(t[shapely.contains_xy(polygon, t["lon"].to_numpy(float), t["lat"].to_numpy(float))])
    e = pd.concat(frames, ignore_index=True)
    lon, lat = e["lon"].to_numpy(float), e["lat"].to_numpy(float)
    covered = shapely.contains_xy(extent, lon, lat)
    on_road = np.zeros(len(e), bool)
    for dx in (-CELL_DEG, 0.0, CELL_DEG):
        for dy in (-CELL_DEG, 0.0, CELL_DEG):
            key = cells(lon + dx, lat + dy)
            at = np.clip(np.searchsorted(occupied, key), 0, max(len(occupied) - 1, 0))
            on_road |= occupied[at] == key if len(occupied) else False
    keep = on_road | ~covered
    e[keep].to_parquet(OUT / f"{iso3}.parquet", index=False)
    km, tier = e["length_km"].to_numpy(float), e["tier"].to_numpy()
    open_roads = ~(e["restricted"].to_numpy(bool) & (tier == 2))
    return {"iso3": iso3, "extract": f"{name}-{DATE}", "road_ways_in_extract": int(ways), "grid_cells_with_a_road": int(len(occupied)), "edges_now": int(open_roads.sum()), "edges_kept": int((keep & open_roads).sum()),
            "km_now": float(km[open_roads].sum()), "km_kept": float(km[keep & open_roads].sum()), "km_outside_extract_boundary": float(km[~covered & open_roads].sum()),
            "km_now_by_tier": [float(km[open_roads & (tier == k)].sum()) for k in range(3)], "km_kept_by_tier": [float(km[keep & open_roads & (tier == k)].sum()) for k in range(3)],
            "seconds": round(time.time() - t0, 1)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for item in sys.argv[6:]:
        iso3, name = item.split("=")
        done = OUT / f"{iso3}_done.json"
        if done.exists() or not (EXTRACTS / f"{name}-{DATE}.osm.pbf").exists():
            continue
        note = build(iso3, name)
        done.write_text(json.dumps(note, indent=1))
        print(note, flush=True)


if __name__ == "__main__":
    main()
