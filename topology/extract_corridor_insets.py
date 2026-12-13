"""Landslide isolation concentrates on single-access mountain roads

Author: Rakibul Ahasan
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
NET_DIR = REPO / "data" / "interim" / "net"
UCDB_CSV = REPO / "data" / "ancillary" / "U1_urban_centers.csv"
OUT_DIR = REPO / "data" / "interim" / "corridor_insets"

WINDOWS = [
    {
        "id": "tjk_m34",
        "iso3": "TJK",
        "title": "Tajikistan · M34 Anzob",
        "subtitle": "Rank #3 · 529k pd yr⁻¹",
        "bbox": [67.8, 70.1, 38.3, 40.4],
        "scale_km": 50,
    },
    {
        "id": "npl_west",
        "iso3": "NPL",
        "title": "Nepal · Western trunk",
        "subtitle": "Rank #5 · 456k pd yr⁻¹",
        "bbox": [80.6, 83.4, 27.4, 29.3],
        "scale_km": 50,
    },
    {
        "id": "phl_pan",
        "iso3": "PHL",
        "title": "Philippines · Pan-Philippine",
        "subtitle": "Ranks #1–2 · 1.13M pd yr⁻¹",
        "bbox": [121.0, 123.5, 12.9, 14.7],
        "scale_km": 50,
    },
]


def find_ucdb_path() -> Path:
    candidates = [
        UCDB_CSV,
        NET_DIR / "U1_urban_centers.csv",
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(f"U1_urban_centers.csv not found in {candidates}")


def tarjan_bridges_multigraph(n_nodes: int, edges: list[tuple[int, int]]) -> set[int]:
    adj: list[list[tuple[int, int]]] = [[] for _ in range(n_nodes)]
    for eid, (u, v) in enumerate(edges):
        if u == v:
            continue
        adj[u].append((v, eid))
        adj[v].append((u, eid))

    disc = [-1] * n_nodes
    low = [0] * n_nodes
    bridges: set[int] = set()
    timer = 0

    for root in range(n_nodes):
        if disc[root] != -1:
            continue
        disc[root] = low[root] = timer
        timer += 1
        stack = [(root, -1, 0)]
        while stack:
            u, peid, idx = stack[-1]
            if idx < len(adj[u]):
                v, eid = adj[u][idx]
                stack[-1] = (u, peid, idx + 1)
                if eid == peid:
                    continue
                if disc[v] == -1:
                    disc[v] = low[v] = timer
                    timer += 1
                    stack.append((v, eid, 0))
                else:
                    if disc[v] < low[u]:
                        low[u] = disc[v]
            else:
                stack.pop()
                if stack:
                    pu, _, _ = stack[-1]
                    if low[u] < low[pu]:
                        low[pu] = low[u]
                    if low[u] > disc[pu]:
                        bridges.add(peid)
    return bridges


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    target_isos = {w["iso3"] for w in WINDOWS}

    parts = {iso: [] for iso in target_isos}
    cols = ["seg", "u", "v", "cls", "iso3", "length_km", "ux", "uy", "vx", "vy"]
    for pf in sorted(NET_DIR.glob("net_*.parquet")):
        df = pd.read_parquet(pf, columns=cols)
        sub = df[df["iso3"].isin(target_isos)]
        if len(sub):
            for iso, g in sub.groupby("iso3"):
                parts[iso].append(g)

    ucdb = pd.read_csv(find_ucdb_path())
    print("UCDB cols:", list(ucdb.columns))

    iso_col = next(c for c in ucdb.columns if c.lower() in ("iso3", "ctr_mn_iso", "iso"))
    lon_col = next(c for c in ucdb.columns if "lon" in c.lower() or c.lower() in ("x", "gcpnt_lon"))
    lat_col = next(c for c in ucdb.columns if "lat" in c.lower() or c.lower() in ("y", "gcpnt_lat"))
    pop_col = next(c for c in ucdb.columns if "pop" in c.lower())
    name_col = next((c for c in ucdb.columns if "name" in c.lower() or "uc_nm" in c.lower()), None)

    meta = []
    for w in WINDOWS:
        iso = w["iso3"]
        gdf = pd.concat(parts[iso], ignore_index=True).drop_duplicates(subset=["seg"])
        nodes = pd.Index(pd.concat([gdf["u"], gdf["v"]], ignore_index=True).unique())
        nmap = pd.Series(np.arange(len(nodes), dtype=np.int32), index=nodes)
        u_idx = nmap.loc[gdf["u"].values].to_numpy()
        v_idx = nmap.loc[gdf["v"].values].to_numpy()
        edges = list(zip(u_idx.tolist(), v_idx.tolist()))
        bridges = tarjan_bridges_multigraph(len(nodes), edges)
        gdf["is_bridge"] = [i in bridges for i in range(len(gdf))]

        x0, x1, y0, y1 = w["bbox"]
        pad = 0.25
        in_win = (
            ((gdf["ux"].between(x0 - pad, x1 + pad)) & (gdf["uy"].between(y0 - pad, y1 + pad)))
            | ((gdf["vx"].between(x0 - pad, x1 + pad)) & (gdf["vy"].between(y0 - pad, y1 + pad)))
        )
        sub = gdf.loc[in_win, ["cls", "length_km", "ux", "uy", "vx", "vy", "is_bridge"]].copy()
        sub.to_parquet(OUT_DIR / f"{w['id']}_edges.parquet", index=False)

        uc = ucdb[
            (ucdb[lon_col].between(x0 + 0.05, x1 - 0.05))
            & (ucdb[lat_col].between(y0 + 0.05, y1 - 0.05))
        ].copy()
        uc_out = pd.DataFrame({
            "name": uc[name_col].astype(str) if name_col else "",
            "iso3": uc[iso_col].astype(str),
            "lon": uc[lon_col].astype(float),
            "lat": uc[lat_col].astype(float),
            "pop": uc[pop_col].astype(float),
        }).sort_values("pop", ascending=False)
        uc_out.to_csv(OUT_DIR / f"{w['id']}_cities.csv", index=False)

        br_km = float(sub.loc[sub["is_bridge"], "length_km"].sum())
        tot_km = float(sub["length_km"].sum())
        print(
            f"{w['id']}: {len(sub):,} edges ({tot_km:,.0f} km, "
            f"{br_km:,.0f} km bridges = {100*br_km/max(tot_km,1):.1f}%), "
            f"{len(uc_out)} cities (top: {uc_out.head(3)['name'].tolist()})"
        )
        meta.append({**w, "n_edges": int(len(sub)), "bridge_km": round(br_km, 1), "total_km": round(tot_km, 1)})

    (OUT_DIR / "insets_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
