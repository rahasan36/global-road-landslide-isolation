"""Landslide isolation concentrates on single-access mountain roads

Author: Rakibul Ahasan
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import link_hazard_isolation as link
import mountain_network_isolation as base

HAZARD_COLS = ["lambda_rf_mean", "lambda_rf_med", "lambda_eq"]


def apply_parameters(path: Path) -> None:
    p = json.loads(path.read_text())
    base.W_EFF_KM = float(p["w_eff_km"])
    base.W_EFF_SENS = {
        "low_25m": float(p["w_eff_km_low"]),
        "base_50m": float(p["w_eff_km"]),
        "high_100m": float(p["w_eff_km_high"]),
    }
    base.MULT_10YR = float(p["cluster_multiplier_10yr"])
    base.MULT_50YR = float(p["cluster_multiplier_50yr"])
    base.CLEARANCE_DAYS = {k: float(v) for k, v in p["clearance_days"].items()}
    base.DEFAULT_CLEARANCE_DAYS = float(p["clearance_days_default"])
    base.CLEARANCE_LOW_MULT = float(p["clearance_low_multiplier"])
    base.CLEARANCE_HIGH_MULT = float(p["clearance_high_multiplier"])


def restructure(agg: pd.DataFrame, all_class_dir: Path, tier: int, junctions: bool, log_path: Path | None) -> pd.DataFrame:
    parts = []
    notes = []
    for iso, sub in agg.groupby("iso3", sort=False):
        red_path = all_class_dir / f"strategic_redundancy_{iso}.parquet"
        if not red_path.exists():
            parts.append(sub)
            continue
        red = pd.read_parquet(red_path).drop_duplicates("seg").set_index("seg")
        share = red[f"single_access_share_{max(tier, 0)}"].reindex(sub["seg"]).to_numpy(np.float64)
        resolved = red["resolved"].reindex(sub["seg"]).fillna("unresolved").to_numpy()
        factor = np.where(np.isfinite(share), share, 1.0) if tier >= 0 else np.ones(len(sub))
        by_id = resolved == "segment_id"
        keep = sub[~by_id].copy() if junctions else sub.copy()
        f_keep = factor[~by_id] if junctions else factor
        for c in HAZARD_COLS:
            keep[c] = (keep[c].to_numpy(np.float64) * f_keep).astype(np.float32)
        parts.append(keep)
        n_split = 0
        if junctions and by_id.any():
            parent = sub[by_id].set_index("seg")
            edges = pd.read_parquet(all_class_dir / f"strategic_subedges_{iso}.parquet")
            edges = edges[edges["seg"].isin(parent.index)]
            frac = (edges["at1"] - edges["at0"]).abs().to_numpy(np.float64)
            span = pd.Series(frac).groupby(edges["seg"].to_numpy()).transform("sum").to_numpy()
            w = np.divide(frac, span, out=np.zeros(len(frac)), where=span > 0)
            par = parent.reindex(edges["seg"].to_numpy())
            ux, uy = par["ux"].to_numpy(np.float64), par["uy"].to_numpy(np.float64)
            vx, vy = par["vx"].to_numpy(np.float64), par["vy"].to_numpy(np.float64)
            t0, t1 = edges["at0"].to_numpy(np.float64), edges["at1"].to_numpy(np.float64)
            seg_arr = edges["seg"].to_numpy()
            is_first = ~pd.Series(seg_arr).duplicated(keep="first").to_numpy()
            is_last = ~pd.Series(seg_arr).duplicated(keep="last").to_numpy()
            a = edges["a"].to_numpy().copy()
            b = edges["b"].to_numpy().copy()
            pu, pv = par["u"].to_numpy(), par["v"].to_numpy()
            a_first = pd.Series(a[is_first], index=seg_arr[is_first]).reindex(seg_arr).to_numpy()
            b_last = pd.Series(b[is_last], index=seg_arr[is_last]).reindex(seg_arr).to_numpy()
            reversed_seg = (a_first == pv) & (b_last == pu) & ~((a_first == pu) & (b_last == pv))
            fix_a = is_first & ~reversed_seg
            fix_b = is_last & ~reversed_seg
            a[fix_a] = pu[fix_a]
            b[fix_b] = pv[fix_b]
            t0 = np.where(reversed_seg, 1.0 - t0, t0)
            t1 = np.where(reversed_seg, 1.0 - t1, t1)
            on = edges[f"br{tier}"].to_numpy(np.float64) if tier >= 0 else np.ones(len(edges))
            split = pd.DataFrame(
                {
                    "seg": edges["seg"].to_numpy(),
                    "u": a,
                    "v": b,
                    "cls": par["cls"].to_numpy(),
                    "iso3": iso,
                    "ux": (ux + (vx - ux) * t0).astype(np.float32),
                    "uy": (uy + (vy - uy) * t0).astype(np.float32),
                    "vx": (ux + (vx - ux) * t1).astype(np.float32),
                    "vy": (uy + (vy - uy) * t1).astype(np.float32),
                    "length_km": (par["length_km"].to_numpy(np.float64) * w).astype(np.float32),
                }
            )
            split["mx"] = (0.5 * (split["ux"] + split["vx"])).astype(np.float32)
            split["my"] = (0.5 * (split["uy"] + split["vy"])).astype(np.float32)
            for c in HAZARD_COLS:
                split[c] = (par[c].to_numpy(np.float64) * on).astype(np.float32)
            for c in sub.columns:
                if c not in split.columns:
                    split[c] = par[c].to_numpy()
            parts.append(split[sub.columns])
            n_split = len(split)
        L = sub["length_km"].to_numpy(np.float64)
        notes.append(
            {
                "iso3": iso,
                "segments": len(sub),
                "km": float(L.sum()),
                "km_split_at_junctions": float(L[by_id].sum()) if junctions else 0.0,
                "sub_edges": n_split,
                "km_unresolved": float(L[resolved == "unresolved"].sum()),
                "hazard_weighted_share_kept": float(
                    (L * sub["lambda_rf_mean"].to_numpy(np.float64) * factor).sum()
                    / max((L * sub["lambda_rf_mean"].to_numpy(np.float64)).sum(), 1e-30)
                ),
            }
        )
    out = pd.concat(parts, ignore_index=True)
    if log_path is not None and notes:
        pd.DataFrame(notes).to_csv(log_path, index=False)
    return out


def edges_from_extracts(by_country: Path, segment_hazard: Path, isos: list[str]) -> pd.DataFrame:
    import pyarrow.dataset as pads

    haz = pads.dataset(str(segment_hazard), format="parquet").to_table(
        columns=["seg", "lambda_rf_mean_link", "lambda_rf_med_link", "lambda_eq_link"],
        filter=pads.field("iso3").isin(isos),
    ).to_pandas().drop_duplicates("seg").set_index("seg")
    parts = []
    for iso in isos:
        f = by_country / f"{iso}.parquet"
        if not f.exists():
            continue
        d = pd.read_parquet(f)
        d["iso3"] = iso
        d["tile_id"] = np.int32(-1)
        for c in ("ux", "uy", "vx", "vy", "length_km"):
            d[c] = d[c].astype(np.float32)
        d["mx"] = (0.5 * (d["ux"].to_numpy(np.float64) + d["vx"].to_numpy(np.float64))).astype(np.float32)
        d["my"] = (0.5 * (d["uy"].to_numpy(np.float64) + d["vy"].to_numpy(np.float64))).astype(np.float32)
        h = haz.reindex(d["seg"].to_numpy())
        for c in HAZARD_COLS:
            d[c] = h[c + "_link"].to_numpy(np.float32)
        parts.append(d)
    agg = pd.concat(parts, ignore_index=True)
    base.log(f"Built {len(agg):,} segments for {agg['iso3'].nunique()} countries from extracts, {int(agg[HAZARD_COLS[0]].isna().sum()):,} without hazard")
    for c in HAZARD_COLS:
        agg[c] = agg[c].fillna(0.0)
    return agg


def main() -> int:
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--hazard-dir", type=Path, default=base.REPO / "data" / "raw" / "landslide_hazard_arup")
    ap.add_argument("--all-class-dir", type=Path, default=base.REPO / "data" / "processed" / "_all_class")
    ap.add_argument("--edges-by-country", type=Path, default=None)
    ap.add_argument("--segment-hazard", type=Path, default=None)
    ap.add_argument("--isos", type=str, default=None)
    ap.add_argument("--tier", type=int, default=-1)
    ap.add_argument("--junctions", action="store_true")
    ap.add_argument("--parameters", type=Path, default=None)
    ap.add_argument("--restructure-log", type=Path, default=None)
    ap.add_argument("--mc-draws", type=int, default=None)
    own, rest = ap.parse_known_args()
    if own.mc_draws is not None:
        base.MC_DRAWS = int(own.mc_draws)
    if own.parameters is not None:
        apply_parameters(own.parameters)
    original = base.load_strategic_edges

    def load(*args, **kwargs):
        if own.edges_by_country is not None:
            isos = [x.strip().upper() for x in (own.isos or "").split(",") if x.strip()]
            agg = edges_from_extracts(own.edges_by_country, own.segment_hazard, isos)
        else:
            agg = link.attach_link_hazard(original(*args, **kwargs), own.hazard_dir, None)
        if own.tier >= 0 or own.junctions:
            agg = restructure(agg, own.all_class_dir, own.tier, own.junctions, own.restructure_log)
        return agg

    base.load_strategic_edges = load
    sys.argv = [sys.argv[0]] + rest + (["--isos", own.isos] if own.isos else [])
    return base.main()


if __name__ == "__main__":
    raise SystemExit(main())
