"""Landslide isolation concentrates on single-access mountain roads

Author: Rakibul Ahasan
"""
import argparse
import hashlib
import re
import urllib.parse
import urllib.request
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]

BUCKET = "https://overturemaps-us-west-2.s3.amazonaws.com/"
STRATEGIC = ["motorway", "trunk", "primary"]
WINDOWS = {
    "TJK_anzob": {"bbox": [67.8, 70.1, 38.3, 40.4], "countries": ["TJK", "UZB", "KGZ", "AFG"]},
    "NPL_west": {"bbox": [80.6, 83.4, 27.4, 29.3], "countries": ["NPL", "IND", "CHN"]},
}


def h64(values) -> np.ndarray:
    return np.fromiter(
        (int.from_bytes(hashlib.blake2b(str(v).encode(), digest_size=8).digest(), "little") for v in values),
        dtype=np.uint64, count=len(values),
    )


def list_files(release: str) -> list:
    prefix = f"release/{release}/theme=transportation/type=segment/"
    keys, token = [], None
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", default="2026-11-18.0")
    ap.add_argument("--redundancy-dir", type=Path, default=REPO / "data" / "processed" / "_all_class")
    ap.add_argument("--urban-centers", type=Path, default=REPO / "data" / "ancillary" / "U1_urban_centers.csv")
    ap.add_argument("--out", type=Path, default=REPO / "data" / "interim" / "corridor_insets_five_class")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect()
    for stmt in ("INSTALL httpfs", "LOAD httpfs", "INSTALL spatial", "LOAD spatial", "SET geometry_always_xy = true",
                 "SET memory_limit='1200MB'", "SET enable_external_file_cache=false"):
        con.execute(stmt)
    files = "[" + ",".join(f"'{u}'" for u in list_files(a.release)) + "]"
    centers = pd.read_csv(a.urban_centers)

    for key, w in WINDOWS.items():
        x0, x1, y0, y1 = w["bbox"]
        roads = con.execute(f"""
            SELECT id, class, ST_AsText(ST_SimplifyPreserveTopology(geometry, 0.0008)) AS wkt
            FROM read_parquet({files})
            WHERE subtype = 'road' AND class IN ('motorway','trunk','primary','secondary','tertiary')
              AND bbox.xmax >= {x0 - 0.3} AND bbox.xmin <= {x1 + 0.3}
              AND bbox.ymax >= {y0 - 0.3} AND bbox.ymin <= {y1 + 0.3}""").df()
        red = pd.concat(
            [pd.read_parquet(a.redundancy_dir / f"strategic_redundancy_{iso}.parquet").assign(iso3=iso) for iso in w["countries"]],
            ignore_index=True,
        )
        roads["seg"] = h64(roads["id"]).astype(red["seg"].dtype)
        m = roads.merge(red[["seg", "iso3", "single_access_share_0", "single_access_share_1"]], on="seg", how="left")
        strategic = m["class"].isin(STRATEGIC)
        status = np.where(m["single_access_share_1"] >= 0.5, "none",
                          np.where(m["single_access_share_0"] >= 0.5, "lower_class", "strategic"))
        m["status"] = np.where(strategic, status, "lower")
        m[["class", "status", "iso3", "wkt"]].to_parquet(a.out / f"{key}_edges.parquet", index=False)
        c = centers[(centers["x"] >= x0) & (centers["x"] <= x1) & (centers["y"] >= y0) & (centers["y"] <= y1)]
        c[["name", "iso3", "p15", "x", "y"]].sort_values("p15", ascending=False).to_csv(a.out / f"{key}_cities.csv", index=False)
        print(key, len(m), m["status"].value_counts().to_dict())


if __name__ == "__main__":
    main()
