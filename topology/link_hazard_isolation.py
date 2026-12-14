"""Landslide isolation concentrates on single-access mountain roads

Author: Rakibul Ahasan
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window

import mountain_network_isolation as base

LAYERS = {
    "lambda_rf_mean": "LS_RF_Mean_1980-2018_COG.tif",
    "lambda_rf_med": "LS_RF_Median_1980-2018_COG.tif",
    "lambda_eq": "ls_eq_tiled.tif",
}
STRIP_ROWS = 1024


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


def attach_link_hazard(agg: pd.DataFrame, hazard_dir: Path, diag_path: Path | None) -> pd.DataFrame:
    lon = agg["mx"].to_numpy(np.float64)
    lat = agg["my"].to_numpy(np.float64)
    diag = agg[["seg", "iso3", "cls", "length_km", "mx", "my"]].copy()
    for col, fname in LAYERS.items():
        values, inside = sample_raster(hazard_dir / fname, lon, lat)
        diag[col + "_tile"] = agg[col].to_numpy(np.float32)
        diag[col + "_link"] = values
        km = agg["length_km"].to_numpy(np.float64)
        base.log(
            f"{col}: link-level read at {len(values):,} segments, {int((~inside).sum()):,} outside the raster, "
            f"length-weighted mean {float((values * km).sum() / km.sum()):.6g} against "
            f"{float((agg[col].to_numpy(np.float64) * km).sum() / km.sum()):.6g} from tile averages"
        )
        agg[col] = values
    if diag_path is not None:
        diag_path.parent.mkdir(parents=True, exist_ok=True)
        diag.to_parquet(diag_path, index=False)
    return agg


def main() -> int:
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--hazard-dir", type=Path, default=base.REPO / "data" / "raw" / "landslide_hazard_arup")
    ap.add_argument("--diag-out", type=Path, default=None)
    own, rest = ap.parse_known_args()
    original = base.load_strategic_edges

    def load_with_link_hazard(*args, **kwargs):
        return attach_link_hazard(original(*args, **kwargs), own.hazard_dir, own.diag_out)

    base.load_strategic_edges = load_with_link_hazard
    sys.argv = [sys.argv[0]] + rest
    return base.main()


if __name__ == "__main__":
    raise SystemExit(main())
