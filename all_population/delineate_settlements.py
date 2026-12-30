"""Global landslide hazard on roads and the isolation of settled population

Delineates settlements on a gridded population with the rule of the Degree of
Urbanisation: contiguous cells at or above a density threshold form a
settlement, which is classed by its total population. Two thresholds are run,
300 residents per km2 (urban clusters) and 1,500 residents per km2 (dense
settlements, the threshold of urban centres). Cells touching at a side or a
corner are contiguous. The settlements of at least 50,000 inhabitants are
compared with the centers of the GHS Urban Centre Database.

Usage: delineate_settlements.py POPULATION_GEOTIFF URBAN_CENTERS_CSV OUT_FOLDER

Author: Rakibul Ahasan
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from scipy import ndimage

GRID, CENTERS, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
THRESHOLDS = {"density_300": 300.0, "density_1500": 1500.0}
LEVELS = (5000, 25000, 50000, 500000)
EARTH_KM = 6371.0088


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with rasterio.open(GRID) as src:
        pop = src.read(1)
        profile, transform = src.profile, src.transform
    pop[pop < 0] = 0
    rows, cols = pop.shape
    top = transform.f + transform.e * np.arange(rows)
    bottom = top + transform.e
    area = (EARTH_KM ** 2) * np.radians(abs(transform.a)) * np.abs(np.sin(np.radians(top)) - np.sin(np.radians(bottom)))
    lat = (top + bottom) / 2.0
    lon = transform.c + transform.a * (np.arange(cols) + 0.5)
    print("population", int(pop.sum(dtype=np.int64)), "cells with residents", int((pop > 0).sum()), flush=True)
    centers = pd.read_csv(CENTERS)
    centers = centers[centers["p15"] >= 50000]
    cr = np.clip(((centers["y"].to_numpy() - transform.f) / transform.e).astype(int), 0, rows - 1)
    cc = np.clip(((centers["x"].to_numpy() - transform.c) / transform.a).astype(int), 0, cols - 1)
    summary = []
    for name, threshold in THRESHOLDS.items():
        need = np.ceil(threshold * area).astype(np.int64)
        mask = pop >= need[:, None]
        labels, count = ndimage.label(mask, structure=np.ones((3, 3), dtype=bool), output=np.int32)
        del mask
        flat = labels.ravel()
        total = np.bincount(flat, weights=pop.ravel(), minlength=count + 1)
        cells = np.bincount(flat, minlength=count + 1)
        total[0] = 0.0
        keep = np.flatnonzero(total >= LEVELS[0])
        rr, cc2 = np.nonzero(labels)
        lab = labels[rr, cc2]
        w = pop[rr, cc2].astype(float)
        sx = np.bincount(lab, weights=w * lon[cc2], minlength=count + 1)
        sy = np.bincount(lab, weights=w * lat[rr], minlength=count + 1)
        del rr, cc2, lab, w
        table = pd.DataFrame({"settlement": keep, "population": total[keep], "cells": cells[keep], "lon": sx[keep] / total[keep], "lat": sy[keep] / total[keep]})
        table.to_csv(OUT / f"settlements_{name}.csv", index=False)
        size = total[labels].astype(np.float32)
        size[size < LEVELS[0]] = 0
        labels[size == 0] = 0
        meta = dict(profile, compress="deflate", tiled=True, blockxsize=512, blockysize=512, nodata=0, count=1, BIGTIFF="IF_SAFER")
        with rasterio.open(OUT / f"settlement_id_{name}.tif", "w", **dict(meta, dtype="int32")) as dst:
            dst.write(labels, 1)
        with rasterio.open(OUT / f"settlement_population_{name}.tif", "w", **dict(meta, dtype="float32")) as dst:
            dst.write(size, 1)
        at_center = size[cr, cc]
        row = {"threshold": name, "settlements_5000": int(len(table)), "population_in_settlements_5000": float(table["population"].sum())}
        for level in LEVELS:
            row[f"settlements_{level}"] = int((table["population"] >= level).sum())
            row[f"population_{level}"] = float(table.loc[table["population"] >= level, "population"].sum())
        row["largest_settlement"] = float(table["population"].max())
        row["database_centers"] = int(len(centers))
        row["database_centers_inside_settlement_50000"] = int((at_center >= 50000).sum())
        row["database_centers_inside_settlement_5000"] = int((at_center >= 5000).sum())
        summary.append(row)
        print(row, flush=True)
        del labels, size, total, cells
    pd.DataFrame(summary).to_csv(OUT / "settlement_summary.csv", index=False)


if __name__ == "__main__":
    main()
