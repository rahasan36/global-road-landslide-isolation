"""Landslide isolation concentrates on single-access mountain roads

Author: Rakibul Ahasan
"""
from __future__ import annotations

from pathlib import Path
import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
FIG_ROOT = REPO / "figures"
DATA_FIG = REPO / "data" / "figures" / "tables"
WB_OUT = REPO / "data" / "workbook" / "Source_Data_Figures.xlsx"


def build_source_data_workbook():
    wb = openpyxl.Workbook()
    hdr_fill = PatternFill("solid", fgColor="173F86")
    hdr_font = Font(name="Arial", size=9, bold=True, color="FFFFFF")
    body_font = Font(name="Arial", size=9, color="1A1A1A")
    title_font = Font(name="Arial", size=11, bold=True, color="1A1A1A")

    def add_sheet(name: str, title: str, df: pd.DataFrame):
        ws = wb.create_sheet(name[:31])
        ws.cell(1, 1, title).font = title_font
        ws.append(list(df.columns))
        for c in range(1, df.shape[1] + 1):
            cell = ws.cell(2, c)
            cell.fill = hdr_fill
            cell.font = hdr_font
            cell.alignment = Alignment(horizontal="center", vertical="center")
        for row in df.itertuples(index=False, name=None):
            ws.append([None if (isinstance(x, float) and pd.isna(x)) else x for x in row])
        for r in range(3, ws.max_row + 1):
            for c in range(1, ws.max_column + 1):
                ws.cell(r, c).font = body_font
        ws.freeze_panes = "A3"

    ws0 = wb.active
    ws0.title = "README"
    ws0.cell(1, 1, "Source Data for Figures and Extended Data Figures").font = title_font
    readme = [
        ("Project", "Landslide isolation concentrates on single-access mountain roads"),
        ("Author", "Rakibul Ahasan"),
        ("Structure", "One sheet per figure input table (Fig1-Fig4, EDFig1-EDFig8) plus Contents and Inputs sheets"),
        ("Source data policy", "Derived summary values only. No hazard raster or road geometry is included"),
    ]
    for k, v in readme:
        ws0.append([k, v])

    fcsv = pd.read_csv(FIG_ROOT / "figure_scripts.csv")
    add_sheet("Contents", "Display items and contents", fcsv[["item", "content", "script"]])
    add_sheet("Inputs", "Figure input files in data/figures/tables", fcsv[["item", "inputs"]])

    ce = pd.read_csv(DATA_FIG / "_exposure" / "country_exposure.csv")
    cd = pd.read_csv(DATA_FIG / "_damage" / "country_damage.csv")
    topo, fut, ada = DATA_FIG / "_topology_all_centers", DATA_FIG / "_future_all_centers", DATA_FIG / "_adaptation_all_centers"
    links = pd.read_csv(topo / "isolation_links.csv")
    tiles = pd.read_csv(DATA_FIG / "_exposure" / "tile_landslide.csv")
    curves = pd.read_csv(DATA_FIG / "_damage" / "nirandjan_landslide_curves.csv")
    reg = pd.read_csv(DATA_FIG / "_damage" / "burden_regression.csv")
    lisa = pd.read_csv(DATA_FIG / "_damage" / "lisa_countries.csv")
    casc = pd.read_csv(DATA_FIG / "_future" / "cascades_pyro_cryo.csv")
    cv = pd.read_csv(DATA_FIG / "_validation" / "spatial_block_cv.csv")

    add_sheet("Fig1", "Source data for Figure 1 (n = 214 countries)", cd[["iso3", "income_group", "network_km", "rf_mean_val_km", "eq_val_km", "combined_val_km", "trigger_regime", "ead_med_flat", "ead_p05_shared_flat", "ead_p95_shared_flat"]])
    add_sheet("Fig2_links", "Source data for Figure 2 (isolating links under four road sets)", links)
    add_sheet("Fig2_countries", "Source data for Figure 2 (isolation by country under four road sets)", pd.read_csv(topo / "isolation_by_country.csv"))
    add_sheet("Fig2_road_sets", "Source data for Figure 2 (totals by road set)", pd.read_csv(topo / "isolation_scenarios.csv"))
    add_sheet("Fig3_countries", "Source data for Figure 3 (rate change by country, SSP5-8.5 by 2080)", pd.read_csv(fut / "country_rate_change_ssp585_2080.csv"))
    add_sheet("Fig3_scenarios", "Source data for Figure 3 (added isolation by scenario)", pd.read_csv(fut / "added_isolation_by_scenario.csv"))
    add_sheet("Fig3_regions", "Source data for Figure 3 (AR6 regions, SSP5-8.5 by 2080)", pd.read_csv(fut / "region_rate_change_ssp585_2080.csv"))
    add_sheet("Fig3_overlap", "Source data for Figure 3 (hazard overlap ratios)", pd.read_csv(fut / "hazard_overlap_ratio.csv"))
    add_sheet("Fig4_budget", "Source data for Figure 4 (isolation removed against budget)", pd.read_csv(ada / "isolation_removed_by_budget.csv"))
    add_sheet("Fig4_countries", "Source data for Figure 4 (treatment by country)", pd.read_csv(ada / "treatment_by_country.csv"))
    add_sheet("EDFig1", "Source data for Extended Data Fig. 1 (n = 246 tiles)", tiles[["tile_id", "lon", "lat", "network_km", "rf_mean_val_km", "eq_val_km", "combined_val_km", "dominant_trigger"]])
    add_sheet("EDFig2", "Source data for Extended Data Fig. 2 (34 Nirandjan curves)", curves)
    add_sheet("EDFig3", "Source data for Extended Data Fig. 3 (HC3 OLS regressions)", reg)
    add_sheet("EDFig4", "Source data for Extended Data Fig. 4 (LISA clusters, n = 214)", lisa)
    add_sheet("EDFig5_clusters", "Source data for Extended Data Fig. 5 (isolation under event clusters by income group)", pd.read_csv(topo / "cluster_isolation_by_income.csv"))
    add_sheet("EDFig5_countries", "Source data for Extended Data Fig. 5 (hazard ratio and detours on strategic roads)", pd.read_csv(topo / "strategic_hazard_ratio_and_detours.csv"))
    add_sheet("EDFig6", "Source data for Extended Data Fig. 6 (Pyro-geomorphic cascades, material)", casc[casc["level"] == "material"])
    add_sheet("EDFig7", "Source data for Extended Data Fig. 7 (Spatial block CV)", cv)
    add_sheet("EDFig8", "Source data for Extended Data Fig. 8 (isolating links, five road classes)", links[links["scenario"] == "five_classes"])

    WB_OUT.parent.mkdir(parents=True, exist_ok=True)
    wb.save(WB_OUT)
    print(f"Wrote {WB_OUT} ({len(wb.sheetnames)} sheets)")


if __name__ == "__main__":
    build_source_data_workbook()
