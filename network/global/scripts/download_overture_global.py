"""Global landslide hazard on roads and the isolation of mountain cities

Download of the Overture Maps road segments used for the global network.
Each source file is written once, so the script can be rerun until none is pending.

Author: Rakibul Ahasan
"""
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import duckdb

RELEASE = "2026-11-18.0"
CLASSES = ("motorway", "trunk", "primary", "secondary", "tertiary", "residential", "unclassified", "living_street")
HERE = Path(__file__).resolve().parent.parent
INDEX = HERE.parent / "pilot" / f"overture_segment_index_{RELEASE}.json"
worker, workers = int(sys.argv[1]), int(sys.argv[2])
budget = float(sys.argv[3]) if len(sys.argv) > 3 else 1e9
start = time.time()
index = json.load(open(INDEX))
FIRST = ((67.3, 36.6, 75.2, 41.1), (80.0, 26.3, 88.3, 30.5))
files = sorted(index, key=lambda f: (not any(index[f]["xmin"] < x1 and index[f]["xmax"] > x0 and index[f]["ymin"] < y1 and index[f]["ymax"] > y0
                                             for x0, y0, x1, y1 in FIRST), f))
out = HERE / "overture"
out.mkdir(parents=True, exist_ok=True)
con = duckdb.connect()
con.execute("INSTALL httpfs; LOAD httpfs; SET s3_region='us-west-2'; SET threads=2; SET preserve_insertion_order=false;")
classes = ", ".join(f"'{c}'" for c in CLASSES)
pending = 0
for i, f in enumerate(files):
    if i % workers != worker:
        continue
    target = out / (Path(f).name.split("-")[1] + ".parquet")
    if target.exists():
        continue
    if time.time() - start > budget:
        pending += 1
        continue
    t = time.time()
    partial = Path(str(target) + ".copying")
    con.execute(f"""
        COPY (
            SELECT id, class, subclass, road_surface[1].value AS surface, CAST(access_restrictions AS VARCHAR) AS access_restrictions,
                   connectors, geometry
            FROM read_parquet('{f}')
            WHERE subtype = 'road' AND class IN ({classes})
        ) TO '{partial}' (FORMAT PARQUET, COMPRESSION ZSTD)
    """)
    os.replace(partial, target)
    print(target.name, round(time.time() - t), "s", round(target.stat().st_size / 1e6, 1), "MB", flush=True)
print("worker", worker, "pending", pending, "elapsed", round(time.time() - start), flush=True)
