"""Landslide isolation concentrates on single-access mountain roads

Author: Rakibul Ahasan
"""
from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PROJECT = Path(os.environ.get("LANDSLIDE_PROJECT", str(REPO)))

RAW_DIR = Path(os.environ.get("LANDSLIDE_RAW", str(PROJECT / "data" / "raw")))
INTERIM_DIR = Path(os.environ.get("LANDSLIDE_INTERIM", str(PROJECT / "data" / "interim")))
PROC_DIR = Path(os.environ.get("LANDSLIDE_PROC", str(PROJECT / "data" / "processed")))
FIG_DATA_DIR = Path(os.environ.get("LANDSLIDE_FIG_DATA", str(PROJECT / "data" / "figures")))
FIG_DIR = Path(os.environ.get("LANDSLIDE_FIG_DIR", str(PROJECT / "figures")))
SUPP_TABLES_DIR = PROJECT / "data" / "supplementary_tables"
SUPP_DATA_DIR = PROJECT / "data" / "supplementary_data"
WORKBOOK_DIR = PROJECT / "data" / "workbook"
MANUSCRIPT_DIR = PROJECT / "manuscript"

NE_COUNTRIES = Path(os.environ.get(
    "LANDSLIDE_NE",
    str(FIG_DATA_DIR / "naturalearth" / "ne_10m_admin_0_countries.shp"),
))

ROAD_CLASSES = ["motorway", "trunk", "primary", "secondary", "tertiary"]
STRATEGIC_CLASSES = ["motorway", "trunk", "primary"]
INCOME_ORDER = [
    "Low income",
    "Lower middle income",
    "Upper middle income",
    "High income",
]
MC_DRAWS = 3000
MC_SEED = 20261201
LAT_MIN = -60.0
LAT_MAX = 72.0
