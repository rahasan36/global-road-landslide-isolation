"""Landslide isolation concentrates on single-access mountain roads

Author: Rakibul Ahasan
"""
from __future__ import annotations

import pickle
from pathlib import Path
import numpy as np
import geopandas as gpd
import pyproj
from shapely.geometry import box
from shapely.ops import transform as shp_transform, unary_union
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.collections import PatchCollection

from landslide_config import NE_COUNTRIES, INTERIM_DIR

LAT_LIM = (-60.0, 82.0)
DROP = {"ATA"}
SIMPLIFY = 0.08
LON_0 = 11.0
LON_LO, LON_HI = LON_0 - 180.0, LON_0 + 180.0

CRS_ROBIN = pyproj.CRS.from_proj4(
    f"+proj=robin +lon_0={LON_0} +datum=WGS84 +units=m +no_defs"
)
_FWD = pyproj.Transformer.from_crs("EPSG:4326", CRS_ROBIN, always_xy=True)
_INV = pyproj.Transformer.from_crs(CRS_ROBIN, "EPSG:4326", always_xy=True)


def wrap_lon(lon):
    lon = np.asarray(lon, float)
    return ((lon - LON_0 + 180.0) % 360.0) - 180.0 + LON_0


X_MAX = _FWD.transform(LON_HI - 1e-9, 0.0)[0]
Y_TOP = _FWD.transform(0.0, LAT_LIM[1])[1]
Y_BOT = _FWD.transform(0.0, LAT_LIM[0])[1]

TOP_FACE = "#EAE8E4"
SIDE_WALL = "#C4C1BC"
BORDER = "#CFCBC6"
SHADOW = "#9E9B97"
GRATICULE = "#E2E0DC"


def project(lon, lat):
    return _FWD.transform(wrap_lon(lon), np.asarray(lat, float))


def _cache_path() -> Path:
    return INTERIM_DIR / "basemap" / "basemap_robinson_global_v1.pkl"


def load_countries_robinson():
    cache = _cache_path()
    if cache.exists():
        with open(cache, "rb") as fh:
            return pickle.load(fh)
    gdf = gpd.read_file(NE_COUNTRIES)
    code_col = "ADM0_A3" if "ADM0_A3" in gdf.columns else "ISO_A3"
    from shapely.affinity import translate as _translate

    east = box(LON_LO + 1e-6, LAT_LIM[0], 180.0, LAT_LIM[1])
    west = box(-180.0, LAT_LIM[0], LON_LO - 1e-6, LAT_LIM[1])
    records = []
    all_geoms = []
    for geom, code in zip(gdf.geometry, gdf[code_col]):
        if geom is None or geom.is_empty or code in DROP:
            continue
        parts = []
        a = geom.intersection(east)
        if not a.is_empty:
            parts.append(a)
        b = geom.intersection(west)
        if not b.is_empty:
            parts.append(_translate(b, xoff=360.0))
        proj_parts = []
        for gi in parts:
            gi = gi.simplify(SIMPLIFY, preserve_topology=True)
            if not gi.is_empty:
                all_geoms.append(gi)
                proj_parts.append(shp_transform(lambda x, y, z=None: _FWD.transform(x, y), gi))
        if proj_parts:
            records.append((str(code), proj_parts))
    land = unary_union(all_geoms).buffer(0)
    land_r = shp_transform(lambda x, y, z=None: _FWD.transform(x, y), land)
    out = (records, land_r)
    cache.parent.mkdir(parents=True, exist_ok=True)
    with open(cache, "wb") as fh:
        pickle.dump(out, fh, protocol=4)
    return out


def _rings(geom):
    if geom.is_empty:
        return
    if geom.geom_type == "Polygon":
        yield np.asarray(geom.exterior.coords)
    elif geom.geom_type in ("MultiPolygon", "GeometryCollection"):
        for g in geom.geoms:
            yield from _rings(g)


def draw_globe(ax, depth=0.0045, shadow=0.009, borders=True, graticule=True,
               zorder=0, min_span=4.5e5, top_face=None):
    records, land_r = load_countries_robinson()
    span = 2 * X_MAX
    dx, dy = depth * span, -depth * span * 0.70
    sx, sy = shadow * span, -shadow * span * 0.70

    rings_all = list(_rings(land_r))
    big = [
        r for r in rings_all
        if (r[:, 0].max() - r[:, 0].min()) > min_span
        or (r[:, 1].max() - r[:, 1].min()) > min_span
    ]

    def collection(rings, off, **kw):
        if not rings:
            return None
        pc = PatchCollection(
            [MplPolygon(r + np.asarray(off), closed=True) for r in rings], **kw
        )
        ax.add_collection(pc)
        return pc

    for i, a in enumerate((0.08, 0.11, 0.14)):
        f = (i + 1) / 3.0
        collection(big, (sx * f, sy * f), facecolor=SHADOW, edgecolor="none",
                   alpha=a, zorder=zorder)
    collection(big, (dx, dy), facecolor=SIDE_WALL, edgecolor="none",
               zorder=zorder + 0.2)

    if graticule:
        draw_graticule(ax, zorder=zorder + 0.3)

    collection(rings_all, (0, 0), facecolor=top_face or TOP_FACE,
               edgecolor="none", zorder=zorder + 0.5)
    if borders:
        for _, parts in records:
            for g in parts:
                for r in _rings(g):
                    ax.plot(r[:, 0], r[:, 1], color=BORDER, lw=0.22,
                            solid_joinstyle="round", zorder=zorder + 0.6)


def draw_choropleth(ax, iso_to_color: dict[str, object], default_color="#EAE8E4",
                    border_color="#FFFFFF", border_lw=0.22, zorder=1.0):
    records, _ = load_countries_robinson()
    polys = []
    fcolors = []
    for iso, parts in records:
        col = iso_to_color.get(iso, default_color)
        for g in parts:
            for r in _rings(g):
                polys.append(MplPolygon(r, closed=True))
                fcolors.append(col)
    pc = PatchCollection(
        polys,
        facecolors=fcolors,
        edgecolors=border_color,
        linewidths=border_lw,
        zorder=zorder,
    )
    ax.add_collection(pc)
    return pc


def draw_graticule(ax, lon_step=15, lat_step=15, zorder=0.3, lw=0.22, labels=True, label_fs=6.5):
    lats = np.linspace(LAT_LIM[0], LAT_LIM[1], 180)
    for lon_edge in (LON_LO + 1e-4, LON_HI - 1e-4):
        xe, ye = project(np.full_like(lats, lon_edge), lats)
        ax.plot(xe, ye, color="#CFCBC4", lw=0.45, zorder=zorder)
    for lon in np.arange(-165, 196, lon_step):
        if LON_LO + 0.5 < lon < LON_HI - 0.5:
            x, y = project(np.full_like(lats, lon), lats)
            ax.plot(x, y, color="#E7E5E1", lw=lw, zorder=zorder)
    lons = np.linspace(LON_LO + 1e-4, LON_HI - 1e-4, 180)
    for lat in range(-60, 82, lat_step):
        if LAT_LIM[0] < lat < LAT_LIM[1]:
            x, y = project(lons, np.full_like(lons, lat))
            ax.plot(x, y, color="#E7E5E1", lw=lw, zorder=zorder)
    for lat_edge in (LAT_LIM[0], LAT_LIM[1]):
        x, y = project(lons, np.full_like(lons, lat_edge))
        ax.plot(x, y, color="#CFCBC4", lw=0.45, zorder=zorder)

    if labels:
        span = 2 * X_MAX
        for lon in (-150, -120, -90, -60, -30, 0, 30, 60, 90, 120, 150):
            lab = "0°" if lon == 0 else (f"{abs(lon)}°W" if lon < 0 else f"{lon}°E")
            xb, yb = project(lon, LAT_LIM[0])
            ax.text(xb, yb - 0.010 * span, lab, ha="center", va="top",
                    fontsize=label_fs, color="#5A5A5A", zorder=zorder + 5, clip_on=False)
            if lon in (-120, -60, 0, 60, 120):
                xt, yt = project(lon, LAT_LIM[1])
                ax.text(xt, yt + 0.008 * span, lab, ha="center", va="bottom",
                        fontsize=label_fs, color="#5A5A5A", zorder=zorder + 5, clip_on=False)
        for lat in (-45, -30, -15, 0, 15, 30, 45, 60):
            lab = "0°" if lat == 0 else (f"{abs(lat)}°S" if lat < 0 else f"{lat}°N")
            xr, yr = project(LON_HI - 1e-4, lat)
            ax.text(xr + 0.009 * span, yr, lab, ha="left", va="center",
                    fontsize=label_fs, color="#5A5A5A", zorder=zorder + 5, clip_on=False)
            xl, yl = project(LON_LO + 1e-4, lat)
            ax.text(xl - 0.009 * span, yl, lab, ha="right", va="center",
                    fontsize=label_fs, color="#5A5A5A", zorder=zorder + 5, clip_on=False)


def frame(ax, pad=0.006):
    span = 2 * X_MAX
    ax.set_xlim(-X_MAX - 0.046 * span, X_MAX + 0.046 * span)
    ax.set_ylim(Y_BOT - 0.032 * span, Y_TOP + 0.028 * span)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_facecolor("white")
