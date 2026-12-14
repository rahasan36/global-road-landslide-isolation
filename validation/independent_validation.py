"""Landslide isolation concentrates on single-access mountain roads

Author: Rakibul Ahasan
"""
from __future__ import annotations

import argparse
import gc
import glob
import json
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as pads
import rasterio
from rasterio.io import MemoryFile
from rasterio.transform import from_origin
from rasterio.windows import Window
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[1]

STRIP_ROWS = 1024
EARTH_RADIUS_KM = 6371.0088
ISO2_TO_ADM0_A3 = {
    "BD": "BGD",
    "BR": "BRA",
    "CD": "COD",
    "CN": "CHN",
    "CO": "COL",
    "ID": "IDN",
    "IN": "IND",
    "KR": "KOR",
    "MW": "MWI",
    "MX": "MEX",
    "MZ": "MOZ",
    "PH": "PHL",
    "RW": "RWA",
    "US": "PRI",
    "VN": "VNM",
    "ZA": "ZAF",
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sample_raster(path: Path, lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lon = np.asarray(lon, dtype=np.float64)
    lat = np.asarray(lat, dtype=np.float64)
    out = np.zeros(len(lon), dtype=np.float32)
    with rasterio.open(path) as ds:
        t = ds.transform
        col = np.floor((lon - t.c) / t.a).astype(np.int64)
        row = np.floor((lat - t.f) / t.e).astype(np.int64)
        inside = (row >= 0) & (row < ds.height) & (col >= 0) & (col < ds.width)
        idx = np.nonzero(inside)[0]
        order = idx[np.argsort(row[idx], kind="stable")]
        r_sorted = row[order]
        for r0 in range(0, ds.height, STRIP_ROWS):
            lo = np.searchsorted(r_sorted, r0, side="left")
            hi = np.searchsorted(r_sorted, r0 + STRIP_ROWS, side="left")
            if hi == lo:
                continue
            sel = order[lo:hi]
            c = col[sel]
            c0 = int(c.min())
            width = int(c.max()) - c0 + 1
            height = min(STRIP_ROWS, ds.height - r0)
            block = ds.read(1, window=Window(c0, r0, width, height))
            out[sel] = block[row[sel] - r0, c - c0]
        nodata = ds.nodata
    bad = ~np.isfinite(out)
    if nodata is not None:
        bad |= out == np.float32(nodata)
    out[bad] = 0.0
    np.clip(out, 0.0, None, out=out)
    return out, inside


def cell_index(path: Path, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    with rasterio.open(path) as ds:
        t = ds.transform
        col = np.floor((np.asarray(lon, np.float64) - t.c) / t.a).astype(np.int64)
        row = np.floor((np.asarray(lat, np.float64) - t.f) / t.e).astype(np.int64)
        return row * np.int64(ds.width) + col


def haversine_km(lon1, lat1, lon2, lat2):
    lon1 = np.radians(np.asarray(lon1, np.float64))
    lat1 = np.radians(np.asarray(lat1, np.float64))
    lon2 = np.radians(np.asarray(lon2, np.float64))
    lat2 = np.radians(np.asarray(lat2, np.float64))
    a = np.sin((lat2 - lat1) / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def match_nearest(seg_lon, seg_lat, ev_lon, ev_lat, max_km: float, band_deg: float = 1.0, k: int = 4):
    seg_lon = np.asarray(seg_lon, np.float64)
    seg_lat = np.asarray(seg_lat, np.float64)
    ev_lon = np.asarray(ev_lon, np.float64)
    ev_lat = np.asarray(ev_lat, np.float64)
    n_ev = len(ev_lon)
    best_idx = np.full(n_ev, -1, dtype=np.int64)
    best_km = np.full(n_ev, np.inf, dtype=np.float64)
    if n_ev == 0 or len(seg_lon) == 0:
        return best_idx, best_km
    margin = max(0.05, 3.0 * max_km / 111.0)
    order = np.argsort(seg_lat, kind="stable")
    lat_sorted = seg_lat[order]
    band = np.floor(ev_lat / band_deg).astype(np.int64)
    for b in np.unique(band):
        ev_sel = np.nonzero(band == b)[0]
        lo = np.searchsorted(lat_sorted, b * band_deg - margin, side="left")
        hi = np.searchsorted(lat_sorted, (b + 1) * band_deg + margin, side="right")
        if hi == lo:
            continue
        cand = order[lo:hi]
        scale = np.cos(np.radians((b + 0.5) * band_deg))
        tree = cKDTree(np.column_stack([seg_lon[cand] * scale, seg_lat[cand]]))
        kk = min(k, len(cand))
        _, nn = tree.query(np.column_stack([ev_lon[ev_sel] * scale, ev_lat[ev_sel]]), k=kk, distance_upper_bound=margin)
        nn = np.asarray(nn).reshape(len(ev_sel), kk)
        valid = nn < len(cand)
        safe = np.where(valid, nn, 0)
        seg_ids = cand[safe]
        d = haversine_km(ev_lon[ev_sel][:, None], ev_lat[ev_sel][:, None], seg_lon[seg_ids], seg_lat[seg_ids])
        d = np.where(valid, d, np.inf)
        j = np.argmin(d, axis=1)
        rows = np.arange(len(ev_sel))
        dmin = d[rows, j]
        found = np.isfinite(dmin)
        best_idx[ev_sel[found]] = seg_ids[rows, j][found]
        best_km[ev_sel[found]] = dmin[found]
    return best_idx, best_km


class WeightedReference:
    def __init__(self, values: np.ndarray, weights: np.ndarray):
        order = np.argsort(values, kind="stable")
        self.values = np.asarray(values)[order]
        self.cum = np.concatenate([[0.0], np.cumsum(np.asarray(weights, np.float64)[order])])
        self.total = float(self.cum[-1])

    def below_and_equal(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = np.asarray(x, dtype=self.values.dtype)
        lo = np.searchsorted(self.values, x, side="left")
        hi = np.searchsorted(self.values, x, side="right")
        below = self.cum[lo] / self.total
        equal = (self.cum[hi] - self.cum[lo]) / self.total
        return below, equal

    def midrank(self, x: np.ndarray) -> np.ndarray:
        below, equal = self.below_and_equal(x)
        return below + 0.5 * equal

    def in_top_decile(self, x: np.ndarray) -> np.ndarray:
        below, _ = self.below_and_equal(x)
        return below >= 0.9 - 1e-12

    def top_decile_fraction(self, x: np.ndarray) -> np.ndarray:
        below, equal = self.below_and_equal(x)
        with np.errstate(divide="ignore", invalid="ignore"):
            frac = np.where(equal > 0, (below + equal - 0.9) / equal, (below >= 0.9).astype(np.float64))
        return np.clip(frac, 0.0, 1.0)

    def nonzero_share(self) -> float:
        below, equal = self.below_and_equal(np.zeros(1, dtype=self.values.dtype))
        return float(1.0 - below[0] - equal[0])


def bootstrap_mean_ci(p: np.ndarray, n_boot: int, seed: int) -> tuple[float, float]:
    n = len(p)
    if n == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=np.float64)
    step = max(1, min(n_boot, 2_000_000 // n))
    for s in range(0, n_boot, step):
        m = min(step, n_boot - s)
        idx = rng.integers(0, n, size=(m, n))
        means[s:s + m] = p[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def brute_auc(event_values: np.ndarray, ref_values: np.ndarray, ref_weights: np.ndarray) -> float:
    total = 0.0
    w = np.asarray(ref_weights, np.float64)
    for v in event_values:
        total += (w[ref_values < v].sum() + 0.5 * w[ref_values == v].sum()) / w.sum()
    return total / len(event_values)


def synthetic_check(max_km: float) -> None:
    rng = np.random.default_rng(7)
    for lat0, lon0 in [(62.0, 15.0), (-3.0, 102.0), (27.5, 84.0)]:
        seg_lon = lon0 + rng.uniform(-1.5, 1.5, 4000)
        seg_lat = lat0 + rng.uniform(-1.5, 1.5, 4000)
        ev_lon = lon0 + rng.uniform(-1.4, 1.4, 600)
        ev_lat = lat0 + rng.uniform(-1.4, 1.4, 600)
        idx, km = match_nearest(seg_lon, seg_lat, ev_lon, ev_lat, max_km)
        d = haversine_km(ev_lon[:, None], ev_lat[:, None], seg_lon[None, :], seg_lat[None, :])
        brute_idx = d.argmin(axis=1)
        brute_km = d.min(axis=1)
        near = brute_km <= 5.0
        assert near.sum() > 100
        assert np.array_equal(idx[near], brute_idx[near]), "nearest-segment index differs from brute force"
        assert np.allclose(km[near], brute_km[near], atol=1e-9), "nearest-segment distance differs from brute force"
        assert np.array_equal(km <= max_km, brute_km <= max_km), "1 km filter differs from brute force"
        log(
            f"synthetic nearest-segment check at lat {lat0:+.1f}: {int(near.sum())} events within 5 km all agree with brute force, "
            f"{int((km <= max_km).sum())} within {max_km:g} km in both methods"
        )
    seg_lon = np.array([10.0, 12.0, 14.0])
    seg_lat = np.array([60.0, 60.0, 60.0])
    step = 0.5 / (np.pi * EARTH_RADIUS_KM / 180.0)
    ev_lon = np.array([10.0, 12.0, 14.0, 12.0])
    ev_lat = np.array([60.0 + step, 60.0 - step, 60.0 + 3.0 * step, 63.0])
    idx, km = match_nearest(seg_lon, seg_lat, ev_lon, ev_lat, max_km)
    assert idx[:3].tolist() == [0, 1, 2] and idx[3] == -1
    assert np.allclose(km[:3], [0.5, 0.5, 1.5], atol=1e-6) and np.isinf(km[3])
    assert (km <= 1.0).tolist() == [True, True, False, False]
    log(f"synthetic planted offsets: distances {np.round(km[:3], 6).tolist()} km against the known 0.5, 0.5, 1.5 km, far event unmatched")

    ref_v = np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float32)
    ref_w = np.array([4.0, 3.0, 2.0, 1.0], dtype=np.float32)
    ref = WeightedReference(ref_v, ref_w)
    ev = np.array([0.0, 2.0, 3.0], dtype=np.float32)
    p = ref.midrank(ev)
    assert np.allclose(p, [0.2, 0.8, 0.95]), p
    assert ref.in_top_decile(ev).tolist() == [False, False, True]
    assert np.allclose(ref.top_decile_fraction(ev), [0.0, 0.0, 1.0])
    tied = WeightedReference(ref_v, np.array([4.0, 3.0, 1.0, 2.0], dtype=np.float32))
    assert np.allclose(tied.top_decile_fraction(ev), [0.0, 0.0, 0.5])
    assert tied.in_top_decile(ev).tolist() == [False, False, False]
    assert abs(ref.nonzero_share() - 0.6) < 1e-12
    assert abs(p.mean() - 0.65) < 1e-12
    assert abs(float(np.median(p)) - 0.8) < 1e-12
    log(f"synthetic percentile check: midrank {p.tolist()} against the known [0.2, 0.8, 0.95], AUC {p.mean():.4f} against the known 0.65, top decile flags correct")
    rv = rng.integers(0, 6, 500).astype(np.float32)
    rw = rng.uniform(0.01, 3.0, 500).astype(np.float32)
    evv = rng.integers(0, 7, 200).astype(np.float32)
    fast = float(WeightedReference(rv, rw).midrank(evv).mean())
    slow = brute_auc(evv, rv, rw)
    assert abs(fast - slow) < 1e-6, (fast, slow)
    self_auc = float((WeightedReference(rv, rw).midrank(rv) * rw).sum() / rw.sum())
    assert abs(self_auc - 0.5) < 1e-6, self_auc
    self_top = float((WeightedReference(rv, rw).top_decile_fraction(rv) * rw).sum() / rw.sum())
    assert abs(self_top - 0.1) < 1e-6, self_top
    lo, hi = bootstrap_mean_ci(np.full(50, 0.7), 200, 1)
    assert abs(lo - 0.7) < 1e-12 and abs(hi - 0.7) < 1e-12
    draws = np.random.default_rng(11).uniform(0, 1, 4000)
    lo, hi = bootstrap_mean_ci(draws, 1000, 3)
    se = draws.std(ddof=1) / np.sqrt(len(draws))
    assert abs((hi - lo) / (2 * 1.96 * se) - 1.0) < 0.1, (lo, hi, se)
    log(
        f"synthetic AUC check: weighted midrank AUC {fast:.6f} equals brute-force {slow:.6f}, reference against itself gives {self_auc:.6f} (known 0.5) and a tie-split top-decile share of {self_top:.6f} (known 0.1), "
        f"bootstrap interval width {hi - lo:.5f} against normal theory {2 * 1.96 * se:.5f}"
    )

    data = np.arange(48, dtype=np.float32).reshape(6, 8)
    data[0, 0] = -5.0
    profile = dict(driver="GTiff", height=6, width=8, count=1, dtype="float32", crs="EPSG:4326", transform=from_origin(10.0, 50.0, 0.5, 0.5))
    with MemoryFile() as mem:
        with mem.open(**profile) as dst:
            dst.write(data, 1)
        lon = np.array([10.75, 13.75, 11.2, 9.0, 10.1])
        lat = np.array([49.25, 47.25, 48.6, 49.0, 49.9])
        vals, inside = sample_raster(mem.name, lon, lat)
    assert vals.tolist() == [9.0, 47.0, 18.0, 0.0, 0.0], vals
    assert inside.tolist() == [True, True, True, False, True]
    log(f"synthetic raster read check: values {vals.tolist()} against the known [9, 47, 18, 0, 0], outside flag correct")
    log("SYNTHETIC CHECK PASSED")


def clean_events(df: pd.DataFrame, start: pd.Timestamp, name: str) -> pd.DataFrame:
    n0 = len(df)
    df = df[df["date"].notna()]
    n_dated = len(df)
    df = df[df["date"] >= start]
    n_period = len(df)
    lon = df["lon"].to_numpy(np.float64)
    lat = df["lat"].to_numpy(np.float64)
    ok = np.isfinite(lon) & np.isfinite(lat) & (np.abs(lat) <= 90.0) & (np.abs(lon) <= 180.0) & ~((lon == 0.0) & (lat == 0.0))
    df = df[ok].reset_index(drop=True)
    log(f"{name}: {n0:,} records, {n_dated:,} with a date, {n_period:,} dated {start.date()} or later, {len(df):,} of those with valid coordinates")
    return df


def load_franeitalia(events_dir: Path, start: pd.Timestamp) -> pd.DataFrame:
    path = events_dir / "italy_franeitalia" / "FraneItalia_ver02.gpkg"
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        raw = pd.read_sql_query('select LAT as lat, LONG as lon, "Initial day" as day, Roads as roads, Trigger as trigger from controllo_gis_franeitalia_20102024', con)
    finally:
        con.close()
    raw["date"] = pd.to_datetime(raw["day"], format="%d/%m/%y", errors="coerce")
    raw["country"] = "ITA"
    raw["roads"] = pd.to_numeric(raw["roads"], errors="coerce").fillna(0).astype(int)
    raw["trigger"] = raw["trigger"].fillna("").astype(str)
    return clean_events(raw[["lon", "lat", "date", "country", "roads", "trigger"]], start, "FraneItalia")


def load_coolr(events_dir: Path, start: pd.Timestamp) -> pd.DataFrame:
    import pyogrio

    gdbs = sorted(glob.glob(str(events_dir / "nasa_coolr_new_events" / "unzipped" / "**" / "*.gdb"), recursive=True))
    if not gdbs:
        raise FileNotFoundError("no file geodatabase under nasa_coolr_new_events/unzipped")
    raw = pyogrio.read_dataframe(
        gdbs[0],
        layer="nasa_coolr_events_new_point",
        read_geometry=False,
        columns=["latitude", "longitude", "ev_date", "ctry_code", "ev_title"],
    )
    date = pd.to_datetime(raw["ev_date"], errors="coerce", utc=True).dt.tz_localize(None)
    out = pd.DataFrame(
        {
            "lon": pd.to_numeric(raw["longitude"], errors="coerce"),
            "lat": pd.to_numeric(raw["latitude"], errors="coerce"),
            "date": date,
            "country": raw["ctry_code"].map(ISO2_TO_ADM0_A3),
            "title": raw["ev_title"].astype(str),
        }
    )
    unmapped = int(out["country"].isna().sum())
    if unmapped:
        log(f"NASA COOLR: {unmapped:,} records with a country code outside the lookup were dropped")
    out = out[out["country"].notna()]
    return clean_events(out, start, "NASA COOLR new events")


def load_bipad(events_dir: Path, start: pd.Timestamp) -> pd.DataFrame:
    rows = {}
    for f in sorted(glob.glob(str(events_dir / "nepal_bipad" / "landslide_incidents_*.json"))):
        with open(f, "r", encoding="utf-8") as fh:
            page = json.load(fh)
        for r in page.get("results", []):
            pt = r.get("point") or {}
            xy = pt.get("coordinates") or [np.nan, np.nan]
            day = r.get("incidentOn")
            rows[r.get("id")] = (float(xy[0]) if xy[0] is not None else np.nan, float(xy[1]) if xy[1] is not None else np.nan, day[:10] if day else None)
    raw = pd.DataFrame(list(rows.values()), columns=["lon", "lat", "day"])
    raw["date"] = pd.to_datetime(raw["day"], format="%Y-%m-%d", errors="coerce")
    raw["country"] = "NPL"
    return clean_events(raw[["lon", "lat", "date", "country"]], start, "Nepal BIPAD")


def load_alaska(events_dir: Path, start: pd.Timestamp) -> pd.DataFrame:
    rows = {}
    for f in sorted(glob.glob(str(events_dir / "alaska_dot_geo_event_tracker" / "geo_event_tracker_*.geojson"))):
        with open(f, "r", encoding="utf-8") as fh:
            page = json.load(fh)
        for ft in page.get("features", []):
            pr = ft.get("properties") or {}
            geom = ft.get("geometry") or {}
            xy = geom.get("coordinates") or [np.nan, np.nan]
            key = pr.get("GlobalID_2") or pr.get("FID")
            rows[key] = (
                float(xy[0]) if xy[0] is not None else np.nan,
                float(xy[1]) if xy[1] is not None else np.nan,
                pr.get("Date"),
                pr.get("EVENT_TYPE"),
            )
    raw = pd.DataFrame(list(rows.values()), columns=["lon", "lat", "ms", "event_type"])
    n_all = len(raw)
    raw = raw[raw["event_type"].isin([0, 1, 2])].copy()
    log(f"Alaska tracker: {n_all:,} records, {len(raw):,} of event type 0, 1 or 2")
    raw["date"] = pd.to_datetime(pd.to_numeric(raw["ms"], errors="coerce"), unit="ms", errors="coerce")
    raw["country"] = "USA"
    return clean_events(raw[["lon", "lat", "date", "country", "event_type"]], start, "Alaska tracker (types 0, 1, 2)")


def load_segments(path: Path, iso3: str, lat_min: float | None) -> dict[str, np.ndarray]:
    flt = pads.field("iso3") == iso3
    if lat_min is not None:
        flt = flt & (pads.field("my") > lat_min)
    table = pads.dataset(str(path)).to_table(columns=["length_km", "mx", "my", "lambda_rf_mean_link", "lambda_rf_mean_tile"], filter=flt)
    seg = {
        "km": table["length_km"].to_numpy().astype(np.float32),
        "lon": table["mx"].to_numpy().astype(np.float32),
        "lat": table["my"].to_numpy().astype(np.float32),
        "link": np.nan_to_num(table["lambda_rf_mean_link"].to_numpy().astype(np.float32), nan=0.0),
        "tile": np.nan_to_num(table["lambda_rf_mean_tile"].to_numpy().astype(np.float32), nan=0.0),
    }
    del table
    return seg


def period_text(dates: pd.Series) -> str:
    if len(dates) == 0:
        return ""
    return f"{dates.min().date()} to {dates.max().date()}"


def road_row(base: dict, ev: pd.DataFrame, seg: dict, refs: dict, max_km: float, n_boot: int, seed: int) -> dict:
    idx, km = match_nearest(seg["lon"], seg["lat"], ev["lon"].to_numpy(), ev["lat"].to_numpy(), max_km)
    keep = km <= max_km
    sidx = idx[keep]
    row = dict(base)
    row["n_events"] = int(len(ev))
    row["n"] = int(keep.sum())
    row["n_distinct_segments"] = int(len(np.unique(sidx)))
    row["median_match_km"] = float(np.median(km[keep])) if keep.any() else float("nan")
    for kind in ("link", "tile"):
        ref = refs[kind]
        row[f"network_km_share_nonzero_{kind}"] = ref.nonzero_share()
        if not keep.any():
            for c in ("share_nonzero", "top_decile_share", "top_decile_share_tiesplit", "median_percentile", "auc", "auc_ci_low", "auc_ci_high", "auc_dedup", "auc_dedup_ci_low", "auc_dedup_ci_high"):
                row[f"{c}_{kind}"] = float("nan")
            continue
        vals = seg[kind][sidx]
        p = ref.midrank(vals)
        row[f"share_nonzero_{kind}"] = float((vals > 0).mean())
        row[f"top_decile_share_{kind}"] = float(ref.in_top_decile(vals).mean())
        row[f"top_decile_share_tiesplit_{kind}"] = float(ref.top_decile_fraction(vals).mean())
        row[f"median_percentile_{kind}"] = float(100.0 * np.median(p))
        row[f"auc_{kind}"] = float(p.mean())
        row[f"auc_ci_low_{kind}"], row[f"auc_ci_high_{kind}"] = bootstrap_mean_ci(p, n_boot, seed)
        uniq = np.unique(sidx)
        pu = ref.midrank(seg[kind][uniq])
        row[f"auc_dedup_{kind}"] = float(pu.mean())
        row[f"auc_dedup_ci_low_{kind}"], row[f"auc_dedup_ci_high_{kind}"] = bootstrap_mean_ci(pu, n_boot, seed)
    return row


def map_row(base: dict, ev: pd.DataFrame, raster: Path, ref: WeightedReference, n_boot: int, seed: int) -> dict:
    lon = ev["lon"].to_numpy(np.float64)
    lat = ev["lat"].to_numpy(np.float64)
    vals, inside = sample_raster(raster, lon, lat)
    p = ref.midrank(vals)
    cells = cell_index(raster, lon, lat)
    _, first = np.unique(cells, return_index=True)
    row = dict(base)
    row["n"] = int(len(ev))
    row["n_outside_raster"] = int((~inside).sum())
    row["share_nonzero"] = float((vals > 0).mean())
    row["network_km_share_nonzero_link"] = ref.nonzero_share()
    row["top_decile_share"] = float(ref.in_top_decile(vals).mean())
    row["top_decile_share_tiesplit"] = float(ref.top_decile_fraction(vals).mean())
    row["median_percentile"] = float(100.0 * np.median(p))
    row["auc"] = float(p.mean())
    row["auc_ci_low"], row["auc_ci_high"] = bootstrap_mean_ci(p, n_boot, seed)
    row["n_distinct_cells"] = int(len(first))
    pu = p[np.sort(first)]
    row["auc_dedup_cell"] = float(pu.mean())
    row["auc_dedup_cell_ci_low"], row["auc_dedup_cell_ci_high"] = bootstrap_mean_ci(pu, n_boot, seed)
    return row


def subsets_for(dataset: str, ev: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
    if dataset == "FraneItalia ver02":
        rain = ev["trigger"].str.lower().str.contains("rainfall")
        return [
            ("all", ev),
            ("roads_1", ev[ev["roads"] == 1]),
            ("roads_0", ev[ev["roads"] != 1]),
            ("trigger_rainfall", ev[rain]),
        ]
    if dataset == "Alaska DOT&PF Geo Event Tracker":
        return [("event_types_0_1_2", ev)]
    return [("all", ev)]


def run_country(dataset, iso3, label, lat_min, ev, args, road_rows, map_rows) -> None:
    seg = load_segments(args.segments, iso3, lat_min)
    n_seg = len(seg["km"])
    if n_seg == 0:
        log(f"{dataset} {label}: no strategic segments found for iso3 {iso3}, country skipped")
        return
    total_km = float(seg["km"].astype(np.float64).sum())
    pad = 0.5
    box = (float(seg["lon"].min()) - pad, float(seg["lon"].max()) + pad, float(seg["lat"].min()) - pad, float(seg["lat"].max()) + pad)
    in_box = (ev["lon"] >= box[0]) & (ev["lon"] <= box[1]) & (ev["lat"] >= box[2]) & (ev["lat"] <= box[3])
    n_out = int((~in_box).sum())
    check, _ = sample_raster(args.raster, seg["lon"], seg["lat"])
    same = float((check == seg["link"]).mean())
    log(
        f"{dataset} {label}: {n_seg:,} segments, {total_km:,.0f} km, {len(ev):,} events, {n_out:,} of them more than {pad} degree outside the segment bounding box (kept); "
        f"raster re-read at midpoints equals the stored link hazard on {100 * same:.2f}% of segments"
    )
    del check
    refs = {"link": WeightedReference(seg["link"], seg["km"]), "tile": WeightedReference(seg["tile"], seg["km"])}
    for subset, sub in subsets_for(dataset, ev):
        sub = sub.reset_index(drop=True)
        base = {"dataset": dataset, "country": label, "subset": subset, "period": period_text(sub["date"])}
        if len(sub) == 0:
            log(f"{dataset} {label} {subset}: no events")
            continue
        r = road_row(base, sub, seg, refs, args.max_km, args.n_boot, args.seed)
        r["n_events_outside_bbox"] = n_out
        road_rows.append(r)
        m = map_row(base, sub, args.raster, refs["link"], args.n_boot, args.seed)
        map_rows.append(m)
        log(
            f"{dataset} {label} {subset}: road n {r['n']:,} of {r['n_events']:,}, distinct segments {r['n_distinct_segments']:,}, "
            f"nonzero {r['share_nonzero_link']:.3f} vs network {r['network_km_share_nonzero_link']:.3f}, top decile link {r['top_decile_share_link']:.3f} tile {r['top_decile_share_tile']:.3f} (tie-split {r['top_decile_share_tiesplit_link']:.3f}, {r['top_decile_share_tiesplit_tile']:.3f}), "
            f"AUC link {r['auc_link']:.3f} [{r['auc_ci_low_link']:.3f}, {r['auc_ci_high_link']:.3f}] dedup {r['auc_dedup_link']:.3f}; "
            f"map n {m['n']:,}, nonzero {m['share_nonzero']:.3f}, AUC {m['auc']:.3f} [{m['auc_ci_low']:.3f}, {m['auc_ci_high']:.3f}] dedup {m['auc_dedup_cell']:.3f}"
        )
    del seg, refs
    gc.collect()


def write_tables(out_dir: Path, road_rows: list[dict], map_rows: list[dict]) -> None:
    road_cols = [
        "dataset", "country", "subset", "period", "n_events", "n_events_outside_bbox", "n", "n_distinct_segments", "median_match_km",
        "share_nonzero_link", "network_km_share_nonzero_link", "top_decile_share_link", "top_decile_share_tiesplit_link", "median_percentile_link",
        "share_nonzero_tile", "network_km_share_nonzero_tile", "top_decile_share_tile", "top_decile_share_tiesplit_tile", "median_percentile_tile",
        "auc_link", "auc_ci_low_link", "auc_ci_high_link", "auc_dedup_link", "auc_dedup_ci_low_link", "auc_dedup_ci_high_link",
        "auc_tile", "auc_ci_low_tile", "auc_ci_high_tile", "auc_dedup_tile", "auc_dedup_ci_low_tile", "auc_dedup_ci_high_tile",
    ]
    map_cols = [
        "dataset", "country", "subset", "period", "n", "n_outside_raster", "share_nonzero", "network_km_share_nonzero_link",
        "top_decile_share", "top_decile_share_tiesplit", "median_percentile", "auc", "auc_ci_low", "auc_ci_high", "n_distinct_cells",
        "auc_dedup_cell", "auc_dedup_cell_ci_low", "auc_dedup_cell_ci_high",
    ]
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(road_rows, columns=road_cols).to_csv(out_dir / "independent_validation_road_test.csv", index=False, float_format="%.6g")
    pd.DataFrame(map_rows, columns=map_cols).to_csv(out_dir / "independent_validation_map_test.csv", index=False, float_format="%.6g")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--segments", type=Path, default=REPO / "data" / "interim" / "segment_hazard_tile_vs_link.parquet")
    ap.add_argument("--raster", type=Path, default=REPO / "data" / "raw" / "landslide_hazard_arup" / "LS_RF_Mean_1980-2018_COG.tif")
    ap.add_argument("--events-dir", type=Path, default=REPO / "data" / "raw" / "landslide_inventories")
    ap.add_argument("--out-dir", type=Path, default=REPO / "data" / "processed" / "_validation")
    ap.add_argument("--start-date", default="2019-01-01")
    ap.add_argument("--max-km", type=float, default=1.0)
    ap.add_argument("--min-events", type=int, default=30)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261213)
    ap.add_argument("--alaska-lat-min", type=float, default=51.0)
    ap.add_argument("--synthetic-only", action="store_true")
    args = ap.parse_args()

    synthetic_check(args.max_km)
    if args.synthetic_only:
        return 0

    start = pd.Timestamp(args.start_date)
    loaders = [
        ("FraneItalia ver02", load_franeitalia, None),
        ("NASA COOLR new events", load_coolr, None),
        ("Nepal BIPAD", load_bipad, None),
        ("Alaska DOT&PF Geo Event Tracker", load_alaska, args.alaska_lat_min),
    ]
    road_rows: list[dict] = []
    map_rows: list[dict] = []
    failures = []
    for dataset, loader, lat_min in loaders:
        try:
            ev = loader(args.events_dir, start)
        except Exception as exc:
            failures.append(dataset)
            log(f"{dataset}: COULD NOT BE READ ({type(exc).__name__}: {exc})")
            continue
        counts = ev.groupby("country").size().sort_values(ascending=False)
        log(f"{dataset}: events per country {counts.to_dict()}")
        for iso3, n in counts.items():
            if n < args.min_events:
                log(f"{dataset} {iso3}: {n} events, below the minimum of {args.min_events}, skipped")
                continue
            label = iso3 if lat_min is None else f"{iso3} north of {lat_min:g}N"
            try:
                run_country(dataset, iso3, label, lat_min, ev[ev["country"] == iso3].reset_index(drop=True), args, road_rows, map_rows)
            except Exception as exc:
                failures.append(f"{dataset} {label}")
                log(f"{dataset} {label}: FAILED ({type(exc).__name__}: {exc})")
            write_tables(args.out_dir, road_rows, map_rows)
        del ev
        gc.collect()
    write_tables(args.out_dir, road_rows, map_rows)
    log(f"wrote {len(road_rows)} road-test rows and {len(map_rows)} map-test rows to {args.out_dir}")
    log(f"failures: {failures if failures else 'none'}")
    log("DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
