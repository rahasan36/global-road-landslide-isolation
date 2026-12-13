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
        ("Authors", "Rakibul Ahasan, Inci Güneralp, Burak Güneralp"),
        ("Structure", "One sheet per figure (Fig1-Fig4, EDFig1-EDFig8) plus Contents and Inputs sheets"),
        ("Source data policy", "Derived summary values only. No hazard raster or road geometry is included"),
    ]
    for k, v in readme:
        ws0.append([k, v])

    fcsv = pd.read_csv(FIG_ROOT / "figure_scripts.csv")
    add_sheet("Contents", "Display items and contents", fcsv[["item", "content", "script"]])
    add_sheet("Inputs", "Figure input files in data/figures/tables", fcsv[["item", "inputs"]])

    ce = pd.read_csv(DATA_FIG / "_exposure" / "country_exposure.csv")
    cd = pd.read_csv(DATA_FIG / "_damage" / "country_damage.csv")
    ct = pd.read_csv(DATA_FIG / "_topology" / "country_topology_isolation.csv")
    bot = pd.read_csv(DATA_FIG / "_topology" / "global_bottleneck_links_top250.csv")
    ad_c = pd.read_csv(DATA_FIG / "_topology" / "adaptation_frontier_curve.csv")
    ad_cty = pd.read_csv(DATA_FIG / "_topology" / "adaptation_by_country.csv")
    fut_c = pd.read_csv(DATA_FIG / "_future" / "future_country_scenarios.csv")
    fut_a = pd.read_csv(DATA_FIG / "_future" / "future_ar6_scenarios.csv")
    tiles = pd.read_csv(DATA_FIG / "_exposure" / "tile_landslide.csv")
    curves = pd.read_csv(DATA_FIG / "_damage" / "nirandjan_landslide_curves.csv")
    reg = pd.read_csv(DATA_FIG / "_damage" / "burden_regression.csv")
    lisa = pd.read_csv(DATA_FIG / "_damage" / "lisa_countries.csv")
    casc = pd.read_csv(DATA_FIG / "_future" / "cascades_pyro_cryo.csv")
    cv = pd.read_csv(DATA_FIG / "_validation" / "spatial_block_cv.csv")

    add_sheet("Fig1", "Source data for Figure 1 (n = 214 countries)", cd[["iso3", "income_group", "network_km", "rf_mean_val_km", "eq_val_km", "combined_val_km", "trigger_regime", "ead_med_flat", "ead_p05_shared_flat", "ead_p95_shared_flat"]])
    add_sheet("Fig2", "Source data for Figure 2 (n = 156 routed countries)", ct[["iso3", "income_group", "network_km", "bridge_len_share", "bridge_hazard_ratio", "exp_iso_pop_500k_dual", "exp_iso_person_days_500k_dual"]])
    add_sheet("Fig3", "Source data for Figure 3 (SSP5-8.5 2080 AR6 regions & countries)", fut_a[fut_a["scenario"] == "ssp585_2080"][["ar6", "ar6_name", "dual_val_km", "dual_val_km_fut_med", "dual_escalation_pct_med", "eq_tectonic_share_base_pct", "add_iso_pd_500k_med"]])
    add_sheet("Fig4", "Source data for Figure 4 (Global Stabilize-vs-Bypass frontier)", ad_c)
    add_sheet("EDFig1", "Source data for Extended Data Fig. 1 (n = 246 tiles)", tiles[["tile_id", "lon", "lat", "network_km", "rf_mean_val_km", "eq_val_km", "combined_val_km", "dominant_trigger"]])
    add_sheet("EDFig2", "Source data for Extended Data Fig. 2 (34 Nirandjan curves)", curves)
    add_sheet("EDFig3", "Source data for Extended Data Fig. 3 (HC3 OLS regressions)", reg)
    add_sheet("EDFig4", "Source data for Extended Data Fig. 4 (LISA clusters, n = 214)", lisa)
    add_sheet("EDFig5", "Source data for Extended Data Fig. 5 (Cluster scaling & detours)", ct[["iso3", "income_group", "bridge_hazard_ratio", "exp_iso_pop_500k_dual", "exp_iso_pop_500k_10yr", "exp_iso_pop_500k_50yr", "median_detour_affected_top10pct", "p90_detour_affected_top10pct"]])
    add_sheet("EDFig6", "Source data for Extended Data Fig. 6 (Pyro-geomorphic cascades, material)", casc[casc["level"] == "material"])
    add_sheet("EDFig7", "Source data for Extended Data Fig. 7 (Spatial block CV)", cv)
    add_sheet("EDFig8", "Source data for Extended Data Fig. 8 (Top 250 bottlenecks)", bot)

    WB_OUT.parent.mkdir(parents=True, exist_ok=True)
    wb.save(WB_OUT)
    print(f"Wrote {WB_OUT} ({len(wb.sheetnames)} sheets)")


if __name__ == "__main__":
    build_source_data_workbook()
