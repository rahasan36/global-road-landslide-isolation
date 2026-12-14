"""Landslide isolation concentrates on single-access mountain roads

Author: Rakibul Ahasan
"""
from __future__ import annotations

import argparse
import re
import resource
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import rasterio
from affine import Affine
from rasterio.features import rasterize

REPO = Path(__file__).resolve().parents[1]

RF_NAME = "LS_RF_Mean_1980-2018_COG.tif"
EQ_NAME = "ls_eq_tiled.tif"
TH_NAME = "LS_TH_COG.tif"
BUCKET_URL = "https://overturemaps-us-west-2.s3.amazonaws.com/"
CSV_COLUMNS = [
    "iso3",
    "n_buildings",
    "n_cells_with_buildings",
    "n_rf_nonzero",
    "pct_rf_nonzero",
    "n_eq_nonzero",
    "n_th_medium",
    "n_th_high",
    "pct_th_medium_or_high",
    "mean_rf_frequency",
    "sum_rf_frequency",
    "p95_rf_frequency",
    "overture_release",
    "minutes",
]
START = time.time()


def log(message: str) -> None:
    print(f"[{(time.time() - START) / 60.0:7.2f} min] {message}", flush=True)


def grid_index(lon: np.ndarray, lat: np.ndarray, t: Affine) -> tuple[np.ndarray, np.ndarray]:
    col = np.floor((np.asarray(lon, dtype=np.float64) - t.c) / t.a).astype(np.int64)
    row = np.floor((np.asarray(lat, dtype=np.float64) - t.f) / t.e).astype(np.int64)
    return row, col


def window_for_geometry(geom, t: Affine, height: int, width: int) -> tuple[int, int, int, int]:
    xmin, ymin, xmax, ymax = geom.bounds
    rows, cols = grid_index(np.array([xmin, xmax]), np.array([ymax, ymin]), t)
    r0 = max(int(rows[0]) - 1, 0)
    r1 = min(int(rows[1]) + 2, height)
    c0 = max(int(cols[0]) - 1, 0)
    c1 = min(int(cols[1]) + 2, width)
    return r0, c0, r1 - r0, c1 - c0


def window_transform(t: Affine, r0: int, c0: int) -> Affine:
    return Affine(t.a, 0.0, t.c + c0 * t.a, 0.0, t.e, t.f + r0 * t.e)


def rasterize_mask(geom, t: Affine, r0: int, c0: int, h: int, w: int) -> np.ndarray:
    return rasterize(
        [(geom, 1)],
        out_shape=(h, w),
        transform=window_transform(t, r0, c0),
        fill=0,
        all_touched=False,
        dtype="uint8",
    )


def assign(lon, lat, t: Affine, height: int, width: int, r0: int, c0: int, mask: np.ndarray):
    row, col = grid_index(lon, lat, t)
    inside_raster = (row >= 0) & (row < height) & (col >= 0) & (col < width)
    h, w = mask.shape
    in_window = (row >= r0) & (row < r0 + h) & (col >= c0) & (col < c0 + w)
    in_country = np.zeros(len(row), dtype=bool)
    idx = np.nonzero(in_window)[0]
    in_country[idx] = mask[row[idx] - r0, col[idx] - c0] == 1
    return row, col, inside_raster, in_country


def add_counts(counts: np.ndarray, row: np.ndarray, col: np.ndarray, r0: int, c0: int) -> None:
    h, w = counts.shape
    flat = (row - r0) * w + (col - c0)
    counts += np.bincount(flat, minlength=h * w).astype(counts.dtype).reshape(h, w)


def cells_from_counts(counts: np.ndarray, r0: int, c0: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rr, cc = np.nonzero(counts)
    return rr + r0, cc + c0, counts[rr, cc].astype(np.int64)


def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    order = np.argsort(values, kind="stable")
    cum = np.cumsum(weights[order].astype(np.float64))
    pos = int(np.searchsorted(cum, q * cum[-1], side="left"))
    return float(values[order][min(pos, len(order) - 1)])


def validate(sample_raster, scratch: Path) -> bool:
    from shapely.geometry import Point, Polygon, box

    rng = np.random.default_rng(20261213)
    height, width = 200, 300
    res = 1.0 / 120.0
    t = Affine(res, 0.0, 88.0, 0.0, -res, 27.0)
    truth = (np.arange(height * width, dtype=np.float32)).reshape(height, width)
    n = 500
    krow = rng.integers(0, height, n)
    kcol = rng.integers(0, width, n)
    lon = t.c + (kcol + rng.uniform(0.05, 0.95, n)) * t.a
    lat = t.f + (krow + rng.uniform(0.05, 0.95, n)) * t.e
    row, col = grid_index(lon, lat, t)
    ok_index = bool(np.array_equal(row, krow) and np.array_equal(col, kcol))
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        path = Path(tmp) / "synthetic_grid.tif"
        with rasterio.open(
            path, "w", driver="GTiff", height=height, width=width, count=1, dtype="float32", crs="EPSG:4326", transform=t
        ) as ds:
            ds.write(truth, 1)
        values, inside = sample_raster(path, lon, lat)
    ok_sample = bool(inside.all() and np.array_equal(values.astype(np.int64), krow * width + kcol))
    rect = box(t.c + 100 * t.a, t.f + 120 * t.e, t.c + 200 * t.a, t.f + 50 * t.e)
    r0, c0, h, w = window_for_geometry(rect, t, height, width)
    mask = rasterize_mask(rect, t, r0, c0, h, w)
    _, _, inside_raster, in_country = assign(lon, lat, t, height, width, r0, c0, mask)
    expected = (krow >= 50) & (krow < 120) & (kcol >= 100) & (kcol < 200)
    ok_rect = bool(np.array_equal(in_country, expected) and int(mask.sum()) == 70 * 100 and inside_raster.all())
    tri = Polygon([(88.3137, 26.8713), (90.2291, 26.4177), (89.0719, 25.5533)])
    r0t, c0t, ht, wt = window_for_geometry(tri, t, height, width)
    mask_t = rasterize_mask(tri, t, r0t, c0t, ht, wt)
    centers = np.zeros((ht, wt), dtype=np.uint8)
    for i in range(ht):
        for j in range(wt):
            centers[i, j] = tri.contains(Point(t.c + (c0t + j + 0.5) * t.a, t.f + (r0t + i + 0.5) * t.e))
    ok_tri = bool(np.array_equal(mask_t, centers))
    _, _, _, in_tri = assign(lon, lat, t, height, width, r0t, c0t, mask_t)
    expected_tri = np.array(
        [tri.contains(Point(t.c + (c + 0.5) * t.a, t.f + (r + 0.5) * t.e)) for r, c in zip(krow, kcol)]
    )
    ok_tri_points = bool(np.array_equal(in_tri, expected_tri))
    far_lon = np.array([87.5, 95.0, 89.0])
    far_lat = np.array([26.0, 26.0, 28.0])
    _, _, far_inside, far_country = assign(far_lon, far_lat, t, height, width, r0, c0, mask)
    ok_outside = bool((~far_inside).all() and (~far_country).all())
    counts = np.zeros((h, w), dtype=np.int64)
    half = n // 2
    for sl in (slice(0, half), slice(half, n)):
        sel = in_country[sl]
        add_counts(counts, krow[sl][sel], kcol[sl][sel], r0, c0)
    crow, ccol, cn = cells_from_counts(counts, r0, c0)
    known: dict[tuple[int, int], int] = {}
    for r, c in zip(krow[expected], kcol[expected]):
        known[(int(r), int(c))] = known.get((int(r), int(c)), 0) + 1
    got = {(int(r), int(c)): int(k) for r, c, k in zip(crow, ccol, cn)}
    ok_counts = bool(got == known and int(cn.sum()) == int(expected.sum()))
    wq = weighted_quantile(np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float32), np.array([90, 4, 1, 5]), 0.95)
    ok_quantile = bool(wq == 2.0)
    checks = {
        "grid_index_500_points": ok_index,
        "sampler_agrees_with_grid_index": ok_sample,
        "aligned_rectangle_assignment": ok_rect,
        "triangle_mask_equals_cell_center_rule": ok_tri,
        "triangle_point_assignment": ok_tri_points,
        "points_outside_raster_rejected": ok_outside,
        "cell_counts_match_known": ok_counts,
        "weighted_quantile": ok_quantile,
    }
    for name, ok in checks.items():
        log(f"synthetic check {name}: {'PASS' if ok else 'FAIL'}")
    log(
        f"synthetic check summary: {n} points, {int(expected.sum())} expected in rectangle, "
        f"{int(in_country.sum())} assigned, {int(expected_tri.sum())} expected in triangle, "
        f"{int(in_tri.sum())} assigned, {len(known)} known cells, {len(got)} cells produced, "
        f"triangle mask cells {int(mask_t.sum())} against {int(centers.sum())} by cell center"
    )
    return all(checks.values())


def list_building_files(release: str) -> pd.DataFrame:
    prefix = f"release/{release}/theme=buildings/type=building/"
    keys: list[str] = []
    sizes: list[int] = []
    token = None
    while True:
        url = BUCKET_URL + "?list-type=2&prefix=" + urllib.parse.quote(prefix, safe="/=")
        if token:
            url += "&continuation-token=" + urllib.parse.quote(token, safe="")
        text = urllib.request.urlopen(url, timeout=120).read().decode()
        keys += re.findall(r"<Key>([^<]+)</Key>", text)
        sizes += [int(s) for s in re.findall(r"<Size>(\d+)</Size>", text)]
        m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", text)
        if not m:
            break
        token = m.group(1)
    df = pd.DataFrame({"key": keys, "bytes": sizes})
    df = df[df["key"].str.endswith(".parquet")].reset_index(drop=True)
    df["url"] = BUCKET_URL + df["key"]
    return df


def build_file_index(con, release: str, index_path: Path) -> pd.DataFrame:
    if index_path.exists():
        idx = pd.read_parquet(index_path)
        if len(idx) and (idx["release"] == release).all():
            log(f"file index loaded: {len(idx)} files, {int(idx['num_rows'].sum()):,} rows")
            return idx
    files = list_building_files(release)
    log(f"listed {len(files)} building files, {files['bytes'].sum() / 1e9:.1f} GB")
    parts = []
    step = 32
    for i in range(0, len(files), step):
        urls = files["url"].iloc[i : i + step].tolist()
        part = con.execute(
            """
            SELECT file_name AS url,
                   min(CASE WHEN path_in_schema = 'bbox, xmin' THEN CAST(stats_min_value AS DOUBLE) END) AS xmin,
                   max(CASE WHEN path_in_schema = 'bbox, xmax' THEN CAST(stats_max_value AS DOUBLE) END) AS xmax,
                   min(CASE WHEN path_in_schema = 'bbox, ymin' THEN CAST(stats_min_value AS DOUBLE) END) AS ymin,
                   max(CASE WHEN path_in_schema = 'bbox, ymax' THEN CAST(stats_max_value AS DOUBLE) END) AS ymax,
                   sum(CASE WHEN path_in_schema = 'bbox, xmin' THEN num_values END) AS num_rows,
                   count(DISTINCT row_group_id) AS row_groups
            FROM parquet_metadata(?)
            WHERE path_in_schema LIKE 'bbox, %'
            GROUP BY file_name
            """,
            [urls],
        ).df()
        parts.append(part)
        log(f"file index: {min(i + step, len(files))}/{len(files)} footers read")
    idx = pd.concat(parts, ignore_index=True).merge(files[["url", "bytes"]], on="url", how="left")
    idx["release"] = release
    idx = idx.sort_values("url").reset_index(drop=True)
    idx.to_parquet(index_path, index=False)
    log(f"file index written: {len(idx)} files, {int(idx['num_rows'].sum()):,} rows")
    return idx


def load_country(boundaries: Path, iso3: str):
    import geopandas as gpd

    gdf = gpd.read_file(boundaries, where=f"ADM0_A3 = '{iso3}'")
    if len(gdf) == 0:
        raise RuntimeError(f"{iso3}: no polygon with ADM0_A3 = {iso3}")
    if gdf.crs is not None and gdf.crs.to_epsg() != 4326:
        gdf = gdf.to_crs(4326)
    return gdf.geometry.union_all(), list(gdf["ADMIN"]) if "ADMIN" in gdf.columns else []


def process_country(iso3: str, args, con, index: pd.DataFrame, sample_raster, grid, deadline: float) -> dict | None:
    t0 = time.time()
    t, height, width = grid
    hazard = Path(args.hazard_dir)
    geom, names = load_country(Path(args.boundaries), iso3)
    r0, c0, h, w = window_for_geometry(geom, t, height, width)
    mask = rasterize_mask(geom, t, r0, c0, h, w)
    x0 = t.c + c0 * t.a
    x1 = t.c + (c0 + w) * t.a
    y1 = t.f + r0 * t.e
    y0 = t.f + (r0 + h) * t.e
    sel = index[(index["xmin"] <= x1) & (index["xmax"] >= x0) & (index["ymin"] <= y1) & (index["ymax"] >= y0)]
    log(
        f"{iso3} {names}: window rows {r0}-{r0 + h - 1}, cols {c0}-{c0 + w - 1}, {int(mask.sum()):,} country cells, "
        f"query box lon {x0:.4f} to {x1:.4f}, lat {y0:.4f} to {y1:.4f}, {len(sel)} of {len(index)} files overlap "
        f"({int(sel['num_rows'].sum()):,} rows, {sel['bytes'].sum() / 1e9:.1f} GB)"
    )
    if len(sel) == 0:
        raise RuntimeError(f"{iso3}: no building file overlaps the country box")
    sql = f"""
        SELECT (CAST(bbox.xmin AS DOUBLE) + CAST(bbox.xmax AS DOUBLE)) / 2 AS lon,
               (CAST(bbox.ymin AS DOUBLE) + CAST(bbox.ymax AS DOUBLE)) / 2 AS lat
        FROM read_parquet(?)
        WHERE bbox.xmin <= {x1!r} AND bbox.xmax >= {x0!r} AND bbox.ymin <= {y1!r} AND bbox.ymax >= {y0!r}
    """
    counts = np.zeros((h, w), dtype=np.int64)
    n_query = 0
    n_inside = 0
    n_country = 0
    n_rf = 0
    n_eq = 0
    n_th = np.zeros(5, dtype=np.int64)
    n_th_other = 0
    n_sampler_outside = 0
    sum_rf = 0.0
    res = con.execute(sql, [sel["url"].tolist()])
    chunk_id = 0
    while True:
        df = res.fetch_df_chunk(args.chunk_vectors)
        if len(df) == 0:
            break
        chunk_id += 1
        lon = df["lon"].to_numpy(np.float64)
        lat = df["lat"].to_numpy(np.float64)
        del df
        row, col, inside_raster, in_country = assign(lon, lat, t, height, width, r0, c0, mask)
        n_query += len(lon)
        n_inside += int(inside_raster.sum())
        k = int(in_country.sum())
        if k:
            blon = lon[in_country]
            blat = lat[in_country]
            add_counts(counts, row[in_country], col[in_country], r0, c0)
            rf, rf_in = sample_raster(hazard / RF_NAME, blon, blat)
            eq, _ = sample_raster(hazard / EQ_NAME, blon, blat)
            th, _ = sample_raster(hazard / TH_NAME, blon, blat)
            n_country += k
            n_sampler_outside += int((~rf_in).sum())
            n_rf += int((rf > 0).sum())
            n_eq += int((eq > 0).sum())
            thi = np.rint(th).astype(np.int64)
            valid = (thi >= 0) & (thi <= 4)
            n_th += np.bincount(thi[valid], minlength=5)[:5]
            n_th_other += int((~valid).sum())
            sum_rf += float(rf.astype(np.float64).sum())
        log(f"{iso3} chunk {chunk_id}: {n_query:,} rows read, {n_country:,} in country")
        if time.time() > deadline:
            log(f"{iso3}: time limit reached during the read, country NOT completed, nothing written")
            return None
    if n_country == 0:
        raise RuntimeError(f"{iso3}: query returned {n_query:,} rows and none fell in the country mask")
    crow, ccol, cn = cells_from_counts(counts, r0, c0)
    cells_path = Path(args.cells_dir) / f"cells_{iso3}.parquet"
    pq.write_table(
        pa.table({"row": crow.astype(np.int32), "col": ccol.astype(np.int32), "n_buildings": cn.astype(np.int32)}),
        cells_path,
        compression="zstd",
    )
    clon = t.c + (ccol + 0.5) * t.a
    clat = t.f + (crow + 0.5) * t.e
    cell_rf, _ = sample_raster(hazard / RF_NAME, clon, clat)
    p95 = weighted_quantile(cell_rf, cn, 0.95)
    cell_sum = float((cell_rf.astype(np.float64) * cn).sum())
    cell_nonzero = int(cn[cell_rf > 0].sum())
    minutes = (time.time() - t0) / 60.0
    log(
        f"{iso3} checks: rows in box {n_query:,}, inside raster extent {n_inside:,} "
        f"({100.0 * n_inside / max(n_query, 1):.4f}%), in country {n_country:,} "
        f"({100.0 * n_country / max(n_query, 1):.2f}% of box), sampler outside {n_sampler_outside}, "
        f"cells total {int(cn.sum()):,}, hazard class counts 0-4 {n_th.tolist()} other {n_th_other}, "
        f"rf sum per building {sum_rf:.6f} against per cell {cell_sum:.6f}, "
        f"rf nonzero per building {n_rf:,} against per cell {cell_nonzero:,}"
    )
    if int(cn.sum()) != n_country or cell_nonzero != n_rf or abs(cell_sum - sum_rf) > 1e-6 * max(abs(sum_rf), 1.0):
        raise RuntimeError(f"{iso3}: per-building and per-cell totals disagree")
    return {
        "iso3": iso3,
        "n_buildings": n_country,
        "n_cells_with_buildings": int(len(cn)),
        "n_rf_nonzero": n_rf,
        "pct_rf_nonzero": 100.0 * n_rf / n_country,
        "n_eq_nonzero": n_eq,
        "n_th_medium": int(n_th[3]),
        "n_th_high": int(n_th[4]),
        "pct_th_medium_or_high": 100.0 * float(n_th[3] + n_th[4]) / n_country,
        "mean_rf_frequency": sum_rf / n_country,
        "sum_rf_frequency": sum_rf,
        "p95_rf_frequency": p95,
        "overture_release": args.release,
        "minutes": round(minutes, 2),
    }


def write_row(csv_path: Path, record: dict) -> None:
    new = pd.DataFrame([record], columns=CSV_COLUMNS)
    if csv_path.exists():
        old = pd.read_csv(csv_path)
        old = old[old["iso3"] != record["iso3"]]
        new = pd.concat([old[CSV_COLUMNS], new], ignore_index=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(csv_path, index=False)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--countries", default="BGD,NPL,TJK,KGZ,AFG,MMR,PHL,MDG,ETH,PRK,COD,IDN")
    ap.add_argument("--hazard-dir", default=str(REPO / "data" / "raw" / "landslide_hazard_arup"))
    ap.add_argument("--sampler-dir", default=str(REPO / "topology"))
    ap.add_argument("--boundaries", default=str(REPO / "data" / "figures" / "naturalearth" / "ne_10m_admin_0_countries.shp"))
    ap.add_argument("--cells-dir", default=str(REPO / "data" / "interim" / "building_cells"))
    ap.add_argument("--csv", default=str(REPO / "data" / "processed" / "_buildings" / "building_exposure_by_country.csv"))
    ap.add_argument("--release", default="2026-11-18.0")
    ap.add_argument("--chunk-vectors", type=int, default=512)
    ap.add_argument("--max-minutes", type=float, default=1440.0)
    ap.add_argument("--validate-only", action="store_true")
    args = ap.parse_args()

    sys.path.insert(0, args.sampler_dir)
    from link_hazard_isolation import sample_raster

    cells_dir = Path(args.cells_dir)
    cells_dir.mkdir(parents=True, exist_ok=True)
    if not validate(sample_raster, cells_dir):
        log("synthetic validation FAILED, stopping before any real data is read")
        return 2
    log("synthetic validation PASSED")
    if args.validate_only:
        return 0

    hazard = Path(args.hazard_dir)
    with rasterio.open(hazard / RF_NAME) as ds:
        grid = (ds.transform, ds.height, ds.width)
        log(f"hazard grid: {ds.width} x {ds.height}, transform {tuple(ds.transform)[:6]}, crs {ds.crs}, nodata {ds.nodata}")
    for name in (EQ_NAME, TH_NAME):
        with rasterio.open(hazard / name) as ds:
            same = ds.transform.almost_equals(grid[0], precision=1e-9) and ds.height == grid[1] and ds.width == grid[2]
            log(
                f"{name}: {ds.width} x {ds.height}, dtype {ds.dtypes[0]}, nodata {ds.nodata}, "
                f"transform {tuple(ds.transform)[:6]}, same grid as RF: {same}"
            )

    import duckdb

    con = duckdb.connect()
    con.execute("SET threads=1")
    con.execute("SET memory_limit='1500MB'")
    con.execute("SET enable_progress_bar=false")
    con.execute("INSTALL httpfs")
    con.execute("LOAD httpfs")
    con.execute("SET http_retries=6")
    try:
        con.execute("SET enable_external_file_cache=false")
        cache_state = "off"
    except Exception as exc:
        cache_state = f"unchanged ({type(exc).__name__})"
    log(f"duckdb {duckdb.__version__}, external file cache {cache_state}")
    index = build_file_index(con, args.release, cells_dir / "overture_building_file_index.parquet")

    deadline = START + args.max_minutes * 60.0
    done: list[str] = []
    failed: list[str] = []
    todo = [c.strip().upper() for c in args.countries.split(",") if c.strip()]
    for pos, iso3 in enumerate(todo):
        if time.time() > deadline:
            log(f"time limit reached, not started: {todo[pos:]}")
            break
        record = None
        stopped = False
        for attempt in (1, 2):
            try:
                record = process_country(iso3, args, con, index, sample_raster, grid, deadline)
                stopped = record is None
                break
            except Exception as exc:
                log(f"{iso3} attempt {attempt} FAILED: {type(exc).__name__}: {str(exc)[:500]}")
        if stopped:
            log(f"stopped at {iso3}, not started: {todo[pos + 1:]}")
            break
        if record is None:
            failed.append(iso3)
            continue
        write_row(Path(args.csv), record)
        done.append(iso3)
        log(f"{iso3} DONE: " + ", ".join(f"{k}={record[k]}" for k in CSV_COLUMNS[1:]))
        log(f"{iso3} peak process memory {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0:.0f} MB")
        head = pq.read_table(cells_dir / f"cells_{iso3}.parquet").slice(0, 5).to_pandas()
        log(f"{iso3} cell file head:\n{head.to_string(index=False)}")
    log(f"completed {done}, failed {failed}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
