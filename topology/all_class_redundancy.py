"""Landslide isolation concentrates on single-access mountain roads

Author: Rakibul Ahasan
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

import duckdb
import igraph
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as pads
import pyarrow.parquet as pq
import rasterio
import rasterio.features
import rasterio.transform
import rasterio.windows
import shapefile
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

REPO = Path(__file__).resolve().parents[1]
BUCKET = "https://overturemaps-us-west-2.s3.amazonaws.com/"
TIERS = {
    "motorway": 0,
    "trunk": 0,
    "primary": 0,
    "secondary": 1,
    "tertiary": 1,
    "residential": 2,
    "unclassified": 2,
    "living_street": 2,
    "service": 3,
    "track": 3,
    "unknown": 3,
}
TIER_NAMES = ["strategic", "plus_secondary_tertiary", "plus_local", "plus_service_track"]
HAZARD_LAYERS = {"rf": "LS_RF_Mean_1980-2018_COG.tif", "eq": "ls_eq_tiled.tif"}
BLOCK_DEG = 2
MASK_MAX_CELLS = 3.0e8
T0 = time.time()


def log(msg: str) -> None:
    print(f"[{(time.time() - T0) / 60:7.2f} min] {msg}", flush=True)


def h64(values) -> np.ndarray:
    return np.fromiter(
        (int.from_bytes(hashlib.blake2b(str(v).encode(), digest_size=8).digest(), "little") for v in values),
        dtype=np.uint64,
        count=len(values),
    )


def two_edge_components(n_nodes: int, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    g = igraph.Graph(n=int(n_nodes), edges=edges)
    bridges = np.asarray(g.bridges(), dtype=np.int64)
    is_bridge = np.zeros(len(edges), dtype=bool)
    is_bridge[bridges] = True
    g.delete_edges(bridges.tolist())
    labels = np.asarray(g.connected_components().membership, dtype=np.int64)
    return labels, is_bridge


def n_components(n_nodes: int, edges: np.ndarray) -> tuple[int, np.ndarray]:
    a = coo_matrix((np.ones(len(edges), dtype=np.int8), (edges[:, 0], edges[:, 1])), shape=(n_nodes, n_nodes))
    return connected_components(a, directed=False)


def self_test(n_graphs: int = 300, seed: int = 20261213) -> bool:
    rng = np.random.default_rng(seed)
    n_edges_checked = 0
    n_bridges = 0
    for _ in range(n_graphs):
        n = int(rng.integers(5, 60))
        m = int(rng.integers(n // 2, 2 * n))
        edges = rng.integers(0, n, size=(m, 2)).astype(np.int64)
        dup = rng.integers(0, m, size=max(1, m // 8))
        edges = np.vstack([edges, edges[dup]])
        labels, is_bridge = two_edge_components(n, edges)
        base, _ = n_components(n, edges)
        truth = np.zeros(len(edges), dtype=bool)
        for e in range(len(edges)):
            k, _ = n_components(n, np.delete(edges, e, axis=0))
            truth[e] = k > base
        if not np.array_equal(truth, is_bridge):
            return False
        _, ref = n_components(n, edges[~truth])
        pairs = rng.integers(0, n, size=(200, 2))
        if not np.array_equal(ref[pairs[:, 0]] == ref[pairs[:, 1]], labels[pairs[:, 0]] == labels[pairs[:, 1]]):
            return False
        n_edges_checked += len(edges)
        n_bridges += int(truth.sum())
    known = np.array([[0, 1], [1, 2], [2, 0], [2, 3], [3, 4], [3, 4], [4, 5], [5, 5]], dtype=np.int64)
    _, kb = two_edge_components(6, known)
    if kb.tolist() != [False, False, False, True, False, False, True, False]:
        return False
    log(f"self-test passed: {n_graphs} random multigraphs, {n_edges_checked:,} edges checked by removal, {n_bridges:,} bridges")
    return True


def list_files(release: str, kind: str) -> list[str]:
    prefix = f"release/{release}/theme=transportation/type={kind}/"
    keys: list[str] = []
    token = None
    while True:
        url = BUCKET + "?list-type=2&prefix=" + prefix
        if token:
            url += "&continuation-token=" + urllib.parse.quote(token, safe="")
        text = urllib.request.urlopen(url, timeout=120).read().decode()
        keys += re.findall(r"<Key>([^<]+\.parquet)</Key>", text)
        m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", text)
        if not m:
            break
        token = m.group(1)
    return [BUCKET + k for k in keys]


def prepare_old_net(net_dir: Path, isos: list[str], dst: Path) -> None:
    need = [i for i in isos if not (dst / f"{i}.parquet").exists()]
    if not need:
        return
    dst.mkdir(parents=True, exist_ok=True)
    cols = ["seg", "u", "v", "cls", "iso3", "length_km", "ux", "uy", "vx", "vy"]
    ds = pads.dataset(str(net_dir), format="parquet")
    df = ds.to_table(columns=cols, filter=pads.field("iso3").isin(need)).to_pandas()
    df["iso3"] = df["iso3"].astype(str)
    df["cls"] = df["cls"].astype(str)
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
    for iso, sub in agg.groupby("iso3"):
        sub.drop(columns="iso3").to_parquet(dst / f"{iso}.parquet", index=False)
    log(f"old network extracts written for {agg['iso3'].nunique()} countries, {len(agg):,} segments")


def block_runs(xs: np.ndarray, ys: np.ndarray) -> list[tuple[int, int, int]]:
    good = np.isfinite(xs) & np.isfinite(ys)
    bx = np.floor(xs[good] / BLOCK_DEG).astype(np.int64)
    by = np.floor(ys[good] / BLOCK_DEG).astype(np.int64)
    occupied = set()
    for x, y in set(zip(bx.tolist(), by.tolist())):
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                occupied.add((x + dx, y + dy))
    runs = []
    for y in sorted({b[1] for b in occupied}):
        row = sorted(b[0] for b in occupied if b[1] == y)
        start = prev = row[0]
        for x in row[1:]:
            if x != prev + 1:
                runs.append((y, start, prev))
                start = x
            prev = x
        runs.append((y, start, prev))
    return runs


def fetch_segments(con, urls: list[str], runs, dst_dir: Path, iso: str, max_tier: int) -> list[Path]:
    lst = "[" + ",".join(f"'{u}'" for u in urls) + "]"
    cls = ",".join(f"'{c}'" for c, t in TIERS.items() if t <= max_tier)
    strat = ",".join(f"'{c}'" for c, t in TIERS.items() if t == 0)
    out = []
    for i, (by, bx0, bx1) in enumerate(runs):
        dst = dst_dir / f"segments_{iso}_t{max_tier}_{i:04d}.parquet"
        out.append(dst)
        if dst.exists():
            continue
        x0, x1 = bx0 * BLOCK_DEG, (bx1 + 1) * BLOCK_DEG
        y0, y1 = by * BLOCK_DEG, (by + 1) * BLOCK_DEG
        tmp = dst.with_suffix(".part")
        con.execute(
            f"""
            COPY (
                SELECT
                    CASE WHEN class IN ({strat}) THEN id END AS id,
                    class,
                    [hash(c.connector_id) FOR c IN connectors] AS cid_h,
                    CASE WHEN class IN ({strat}) THEN [c.connector_id FOR c IN connectors] END AS cid_s,
                    [c."at" FOR c IN connectors] AS at,
                    ((bbox.xmin + bbox.xmax) / 2)::FLOAT AS cx,
                    ((bbox.ymin + bbox.ymax) / 2)::FLOAT AS cy,
                    (ST_Length_Spheroid(geometry) / 1000.0)::FLOAT AS km
                FROM read_parquet({lst})
                WHERE subtype = 'road'
                  AND class IN ({cls})
                  AND len(connectors) >= 2
                  AND bbox.xmax >= {x0} AND bbox.xmin <= {x1}
                  AND bbox.ymax >= {y0} AND bbox.ymin <= {y1}
                  AND (bbox.xmin + bbox.xmax) / 2 >= {x0} AND (bbox.xmin + bbox.xmax) / 2 < {x1}
                  AND (bbox.ymin + bbox.ymax) / 2 >= {y0} AND (bbox.ymin + bbox.ymax) / 2 < {y1}
            ) TO '{tmp}' (FORMAT parquet, COMPRESSION zstd)
            """
        )
        tmp.rename(dst)
    return out


def country_mask(shp: Path, iso: str, bounds) -> tuple[np.ndarray, int]:
    reader = shapefile.Reader(str(shp))
    names = [f[0] for f in reader.fields[1:]]
    k = names.index("ADM0_A3")
    geoms = [sr.shape.__geo_interface__ for sr in reader.iterShapeRecords() if sr.record[k] == iso]
    x0, y0, x1, y1 = bounds
    cpd = 240
    while (x1 - x0) * (y1 - y0) * cpd * cpd > MASK_MAX_CELLS and cpd > 30:
        cpd //= 2
    w = int(np.ceil((x1 - x0) * cpd))
    h = int(np.ceil((y1 - y0) * cpd))
    tr = rasterio.transform.from_origin(x0, y1, 1 / cpd, 1 / cpd)
    return rasterio.features.rasterize(geoms, out_shape=(h, w), transform=tr, all_touched=True, dtype="uint8"), cpd


def sample_window(path: Path, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    out = np.zeros(len(lon), dtype=np.float64)
    if len(lon) == 0:
        return out
    with rasterio.open(path) as src:
        inv = ~src.transform
        col = np.floor(inv.a * lon + inv.b * lat + inv.c).astype(np.int64)
        row = np.floor(inv.d * lon + inv.e * lat + inv.f).astype(np.int64)
        ok = (col >= 0) & (col < src.width) & (row >= 0) & (row < src.height)
        if not ok.any():
            return out
        r0, r1 = int(row[ok].min()), int(row[ok].max()) + 1
        c0, c1 = int(col[ok].min()), int(col[ok].max()) + 1
        step = 2048
        nodata = src.nodata
        for rs in range(r0, r1, step):
            re_ = min(rs + step, r1)
            sel = np.nonzero(ok & (row >= rs) & (row < re_))[0]
            if len(sel) == 0:
                continue
            arr = src.read(1, window=rasterio.windows.Window(c0, rs, c1 - c0, re_ - rs))
            val = arr[row[sel] - rs, col[sel] - c0].astype(np.float64)
            if nodata is not None:
                val[val == nodata] = 0.0
            val[~np.isfinite(val)] = 0.0
            out[sel] = np.clip(val, 0.0, None)
    return out


def sampler_test(hazard_dir: Path, seed: int = 20261213) -> bool:
    path = hazard_dir / HAZARD_LAYERS["rf"]
    rng = np.random.default_rng(seed)
    lon = rng.uniform(88.0, 93.0, 5000)
    lat = rng.uniform(20.5, 26.5, 5000)
    got = sample_window(path, lon, lat)
    with rasterio.open(path) as src:
        ref = np.array([v[0] for v in src.sample(list(zip(lon.tolist(), lat.tolist())))], dtype=np.float64)
    ref[~np.isfinite(ref)] = 0.0
    ref = np.clip(ref, 0.0, None)
    same = bool(np.array_equal(got, ref))
    log(f"raster reader check against point-by-point reads: {'identical' if same else 'DIFFERENT'} at 5,000 points, {int((ref > 0).sum())} nonzero")
    return same


def process_country(con, urls: list[str], iso: str, args) -> dict:
    t_start = time.time()
    old = pd.read_parquet(args.old_net / f"{iso}.parquet")
    xs = np.concatenate([old["ux"].to_numpy(np.float64), old["vx"].to_numpy(np.float64)])
    ys = np.concatenate([old["uy"].to_numpy(np.float64), old["vy"].to_numpy(np.float64)])
    runs = block_runs(xs, ys)
    files = fetch_segments(con, urls, runs, args.scratch, iso, args.max_tier)
    t_fetch = time.time() - t_start
    bounds = (
        min(r[1] for r in runs) * BLOCK_DEG,
        min(r[0] for r in runs) * BLOCK_DEG,
        (max(r[2] for r in runs) + 1) * BLOCK_DEG,
        (max(r[0] for r in runs) + 1) * BLOCK_DEG,
    )
    mask, cpd = country_mask(args.countries_shp, iso, bounds)
    parts = []
    cls_names = list(TIERS)
    cls_values = pa.array(cls_names)
    n_blocks = 0
    n_kept = 0
    for f in files:
        for batch in pq.ParquetFile(f).iter_batches(batch_size=100_000):
            t = pa.Table.from_batches([batch])
            n_blocks += len(t)
            fx = t["cx"].to_numpy().astype(np.float64)
            fy = t["cy"].to_numpy().astype(np.float64)
            col = np.floor((fx - bounds[0]) * cpd).astype(np.int64)
            row = np.floor((bounds[3] - fy) * cpd).astype(np.int64)
            ok = (col >= 0) & (col < mask.shape[1]) & (row >= 0) & (row < mask.shape[0])
            ok[ok] = mask[row[ok], col[ok]] == 1
            if ok.any():
                t = t.filter(pa.array(ok)).combine_chunks()
                t = t.set_column(t.schema.get_field_index("class"), "class", pc.cast(pc.index_in(t["class"], value_set=cls_values), pa.int8()))
                t = t.set_column(t.schema.get_field_index("at"), "at", pc.cast(t["at"], pa.list_(pa.float32())))
                parts.append(t)
                n_kept += int(ok.sum())
            del t, batch
        if n_kept > args.max_segments:
            break
    del mask
    if not args.keep_raw:
        for f in files:
            f.unlink()
    if n_kept > args.max_segments:
        raise MemoryError(f"more than {args.max_segments:,} segments inside the country")
    tbl = pa.concat_tables(parts)
    del parts
    n_seg = len(tbl)
    cls_code = tbl["class"].to_numpy().astype(np.int8)
    tier = np.array([TIERS[c] for c in cls_names], dtype=np.int8)[cls_code]
    cx = tbl["cx"].to_numpy().astype(np.float64)
    cy = tbl["cy"].to_numpy().astype(np.float64)
    km = np.nan_to_num(tbl["km"].to_numpy(zero_copy_only=False).astype(np.float64))
    seg_per_tier = np.bincount(tier, minlength=4)
    km_per_tier = np.bincount(tier, weights=km, minlength=4)

    cid = tbl["cid_h"].combine_chunks()
    tbl = tbl.drop_columns(["cid_h"])
    offsets = cid.offsets.to_numpy().astype(np.int64)
    offsets = offsets - offsets[0]
    uniq, node = np.unique(cid.flatten().to_numpy(), return_inverse=True)
    n_nodes = len(uniq)
    node = node.astype(np.int32)
    del uniq, cid
    at = tbl["at"].combine_chunks().flatten().to_numpy()
    tbl = tbl.drop_columns(["at"])
    counts = np.diff(offsets)
    is_last = np.zeros(len(node), dtype=bool)
    is_last[offsets[1:] - 1] = True
    p = np.nonzero(~is_last)[0]
    del is_last
    eseg = np.repeat(np.arange(n_seg, dtype=np.int32), counts)[p]
    order = np.argsort(tier[eseg], kind="stable")
    p = p[order]
    eseg = eseg[order]
    del order
    edges = np.column_stack([node[p], node[p + 1]])
    e_frac = np.abs(at[p + 1] - at[p]).astype(np.float32)
    non_monotonic = int((at[p + 1] < at[p]).sum())
    seg_span = np.bincount(eseg, weights=e_frac, minlength=n_seg)
    m_tier = np.searchsorted(tier[eseg], np.arange(4), side="right")
    idx0 = np.nonzero(tier == 0)[0]
    n0 = len(idx0)
    m0 = int(m_tier[0])
    rank0 = np.full(n_seg, -1, dtype=np.int64)
    rank0[idx0] = np.arange(n0)
    e_at0 = at[p[:m0]].copy()
    e_at1 = at[p[:m0] + 1].copy()
    del at

    strat = tbl.take(pa.array(idx0)).combine_chunks()
    del tbl
    seg_h = h64(strat["id"].to_pandas().to_numpy())
    cid_s = strat["cid_s"].combine_chunks().flatten().to_pandas()
    uniq_s = pd.unique(cid_s)
    hash_of = pd.Series(h64(uniq_s), index=uniq_s)
    pos0 = np.concatenate([np.arange(offsets[i], offsets[i + 1]) for i in idx0]) if n0 else np.zeros(0, dtype=np.int64)
    hash_at_pos = pd.Series(hash_of.reindex(cid_s).to_numpy(), index=pos0)
    del cid_s, strat
    node_of_hash = pd.Series(node[pos0], index=hash_at_pos.to_numpy())
    node_of_hash = node_of_hash[~node_of_hash.index.duplicated()]
    old_u = node_of_hash.reindex(old["u"].to_numpy()).fillna(-1).to_numpy(np.int64)
    old_v = node_of_hash.reindex(old["v"].to_numpy()).fillna(-1).to_numpy(np.int64)
    ends_found = (old_u >= 0) & (old_v >= 0)
    edge_a = hash_at_pos.reindex(p[:m0]).to_numpy()
    edge_b = hash_at_pos.reindex(p[:m0] + 1).to_numpy()
    del node, p, hash_at_pos

    flags = np.zeros((m0, 4), dtype=bool)
    bridge_share = np.zeros((n0, 4), dtype=np.float64)
    ends_differ = np.zeros((len(old), 4), dtype=bool)
    bridge_km_all = np.zeros(n_seg, dtype=np.float64)
    stats = {}
    span0 = seg_span[idx0]
    r0 = rank0[eseg[:m0]]
    for k in range(4):
        if k > args.max_tier:
            flags[:, k] = flags[:, args.max_tier]
            bridge_share[:, k] = bridge_share[:, args.max_tier]
            ends_differ[:, k] = ends_differ[:, args.max_tier]
            continue
        mk = int(m_tier[k])
        labels, is_bridge = two_edge_components(n_nodes, edges[:mk].astype(np.int64))
        flags[:, k] = is_bridge[:m0]
        num = np.bincount(r0, weights=e_frac[:m0] * is_bridge[:m0], minlength=n0)
        bridge_share[:, k] = np.divide(num, span0, out=np.zeros(n0), where=span0 > 0)
        ends_differ[ends_found, k] = labels[old_u[ends_found]] != labels[old_v[ends_found]]
        stats[f"edges_{TIER_NAMES[k]}"] = mk
        stats[f"bridge_edges_{TIER_NAMES[k]}"] = int(is_bridge.sum())
        if k == args.max_tier:
            num = np.bincount(eseg, weights=e_frac * is_bridge, minlength=n_seg)
            bridge_km_all = km * np.divide(num, seg_span, out=np.zeros(n_seg), where=seg_span > 0)
        del labels, is_bridge
    del edges

    rf = sample_window(args.hazard_dir / HAZARD_LAYERS["rf"], cx, cy)
    eq = sample_window(args.hazard_dir / HAZARD_LAYERS["eq"], cx, cy)
    cls_cat = pd.Categorical.from_codes(cls_code, categories=cls_names)
    expo = pd.DataFrame(
        {
            "cls": cls_cat,
            "n_segments": 1,
            "km": km,
            "km_rf_nonzero": km * (rf > 0),
            "rf_rate_km": rf * km,
            "eq_rate_km": eq * km,
            "single_access_km": bridge_km_all,
            "single_access_km_rf_nonzero": bridge_km_all * (rf > 0),
            "single_access_rf_rate_km": rf * bridge_km_all,
            "single_access_eq_rate_km": eq * bridge_km_all,
        }
    ).groupby("cls", as_index=False, observed=True).sum()
    expo.insert(0, "iso3", iso)
    expo.insert(1, "max_tier", args.max_tier)
    expo.to_csv(args.out_dir / f"all_class_exposure_by_class_{iso}.csv", index=False)
    sa = bridge_km_all > 0
    pd.DataFrame(
        {
            "cls": cls_cat[sa],
            "cx": cx[sa].astype(np.float32),
            "cy": cy[sa].astype(np.float32),
            "single_access_km": bridge_km_all[sa].astype(np.float32),
            "rf": rf[sa].astype(np.float32),
            "eq": eq[sa].astype(np.float32),
        }
    ).to_parquet(args.out_dir / f"all_class_single_access_segments_{iso}.parquet", index=False)

    pd.DataFrame(
        {
            "seg": seg_h[r0],
            "a": edge_a,
            "b": edge_b,
            "at0": e_at0,
            "at1": e_at1,
            "br0": flags[:, 0],
            "br1": flags[:, 1],
            "br2": flags[:, 2],
            "br3": flags[:, 3],
        }
    ).to_parquet(args.out_dir / f"strategic_subedges_{iso}.parquet", index=False)

    new = pd.DataFrame({"seg": seg_h, "n_conn": counts[idx0]})
    for k in range(4):
        new[f"single_access_share_{k}"] = bridge_share[:, k]
    new = new.drop_duplicates("seg")
    merged = old[["seg", "u", "v", "cls", "length_km"]].merge(new, on="seg", how="left")
    by_id = merged["n_conn"].notna().to_numpy()
    by_ends = ~by_id & ends_found
    for k in range(4):
        c = f"single_access_share_{k}"
        vals = merged[c].to_numpy(np.float64).copy()
        vals[by_ends] = ends_differ[by_ends, k].astype(np.float64)
        vals[~by_id & ~by_ends] = np.nan
        merged[c] = vals
    merged["resolved"] = np.where(by_id, "segment_id", np.where(by_ends, "end_connectors", "unresolved"))
    merged.drop(columns=["u", "v"]).to_parquet(args.out_dir / f"strategic_redundancy_{iso}.parquet", index=False)

    L = merged["length_km"].to_numpy(np.float64)
    res = by_id | by_ends
    out = {
        "iso3": iso,
        "release": args.release,
        "max_tier": args.max_tier,
        "segments_in_blocks": int(n_blocks),
        "segments_in_country": int(n_seg),
        "nodes": int(n_nodes),
        "non_monotonic_at": non_monotonic,
        "old_strategic_segments": int(len(old)),
        "old_strategic_km": float(L.sum()),
        "old_km_resolved_by_segment_id_share": float(L[by_id].sum() / L.sum()),
        "old_km_resolved_by_end_connectors_share": float(L[by_ends].sum() / L.sum()),
        "old_km_unresolved_share": float(L[~res].sum() / L.sum()),
        "segments_with_interior_connectors_share": float((merged.loc[by_id, "n_conn"] > 2).mean()) if by_id.any() else float("nan"),
        "minutes_fetch": round(t_fetch / 60, 2),
    }
    for k in range(4):
        if k > args.max_tier:
            out[f"segments_{TIER_NAMES[k]}"] = float("nan")
            out[f"km_{TIER_NAMES[k]}"] = float("nan")
            out[f"single_access_km_share_{TIER_NAMES[k]}"] = float("nan")
            continue
        out[f"segments_{TIER_NAMES[k]}"] = int(seg_per_tier[: k + 1].sum())
        out[f"km_{TIER_NAMES[k]}"] = float(km_per_tier[: k + 1].sum())
        share = merged[f"single_access_share_{k}"].to_numpy(np.float64)
        out[f"single_access_km_share_{TIER_NAMES[k]}"] = float((L[res] * share[res]).sum() / L[res].sum()) if res.any() else float("nan")
    out.update(stats)
    out["all_class_single_access_km"] = float(bridge_km_all.sum())
    out["all_class_single_access_km_rf_nonzero"] = float((bridge_km_all * (rf > 0)).sum())
    out["minutes_total"] = round((time.time() - t_start) / 60, 2)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--isos", type=str, default="")
    ap.add_argument("--release", type=str, default="2026-11-18.0")
    ap.add_argument("--net-dir", type=Path, default=REPO / "data" / "interim" / "net")
    ap.add_argument("--old-net", type=Path, default=REPO / "data" / "interim" / "net_by_country")
    ap.add_argument("--countries-shp", type=Path, default=REPO / "data" / "figures" / "naturalearth" / "ne_10m_admin_0_countries.shp")
    ap.add_argument("--hazard-dir", type=Path, default=REPO / "data" / "raw" / "landslide_hazard_arup")
    ap.add_argument("--out-dir", type=Path, default=REPO / "data" / "processed" / "_all_class")
    ap.add_argument("--scratch", type=Path, default=REPO / "data" / "interim" / "overture_segments")
    ap.add_argument("--max-segments", type=int, default=14_000_000)
    ap.add_argument("--max-tier", type=int, default=3)
    ap.add_argument("--summary-name", type=str, default="all_class_redundancy_by_country.csv")
    ap.add_argument("--self-test-only", action="store_true")
    ap.add_argument("--keep-raw", action="store_true")
    args = ap.parse_args()

    if not self_test():
        log("self-test FAILED")
        return 1
    if not sampler_test(args.hazard_dir):
        return 1
    if args.self_test_only:
        return 0
    isos = [s for s in args.isos.split(",") if s]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.scratch.mkdir(parents=True, exist_ok=True)
    prepare_old_net(args.net_dir, isos, args.old_net)

    con = duckdb.connect()
    for stmt in (
        "INSTALL httpfs",
        "LOAD httpfs",
        "INSTALL spatial",
        "LOAD spatial",
        "SET geometry_always_xy = true",
        "SET threads=2",
        "SET memory_limit='1000MB'",
        "SET enable_progress_bar=false",
        "SET enable_http_metadata_cache=true",
        "SET enable_external_file_cache=false",
        "SET preserve_insertion_order=false",
    ):
        con.execute(stmt)
    urls = list_files(args.release, "segment")
    log(f"{len(urls)} segment files in release {args.release}")

    summary_path = args.out_dir / args.summary_name
    done = pd.read_csv(summary_path) if summary_path.exists() else pd.DataFrame()
    for iso in isos:
        if len(done) and iso in set(done["iso3"]):
            log(f"{iso}: already done")
            continue
        if not (args.old_net / f"{iso}.parquet").exists():
            log(f"{iso}: no strategic network, skipped")
            continue
        try:
            row = process_country(con, urls, iso, args)
        except Exception as exc:
            log(f"{iso}: FAILED {type(exc).__name__}: {exc}")
            continue
        finally:
            gc.collect()
        done = pd.concat([done, pd.DataFrame([row])], ignore_index=True)
        done.to_csv(summary_path, index=False)
        log(
            f"{iso}: {row['segments_in_country']:,} segments, {row['km_plus_service_track']:,.0f} km, "
            f"unresolved {100 * row['old_km_unresolved_share']:.1f}% of old km, single-access km share "
            f"{100 * row['single_access_km_share_strategic']:.1f}% -> "
            f"{100 * row['single_access_km_share_plus_secondary_tertiary']:.1f}% -> "
            f"{100 * row['single_access_km_share_plus_local']:.1f}% -> "
            f"{100 * row['single_access_km_share_plus_service_track']:.1f}%, {row['minutes_total']} min"
        )
    log("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
