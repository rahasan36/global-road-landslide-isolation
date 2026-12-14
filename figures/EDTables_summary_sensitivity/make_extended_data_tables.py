"""Landslide isolation concentrates on single-access mountain roads

Author: Rakibul Ahasan
"""
import argparse
import json
import os
import sys
import textwrap
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
HEADERS = ["Quantity", "Estimate", "Range or comparison"]


def million(x: float) -> str:
    return f"{x / 1e6:.2f}"


def summary_rows(n: dict, r: dict) -> list:
    gl, ead = r["exposure"]["global_landslide"], r["damage"]["global_ead_flat_mc"]
    return [
        ("Road length analyzed, five classes in 214 countries and territories", f"{million(r['exposure']['network_km'])} million km", ""),
        ("Road length at nonzero rainfall-triggered frequency", f"{million(gl['rf_mean_exposed_km'])} million km", f"{gl['rf_mean_exposed_pct']:.1f}% of length"),
        ("Expected annual direct damage, median", f"USD {ead['median_usd'] / 1e9:.2f} billion",
         f"USD {ead['p05_shared_usd'] / 1e9:.2f} to {ead['p95_shared_usd'] / 1e9:.2f} billion, 90% interval"),
        ("Single-access length on strategic roads alone, 156 countries", f"{n['single_access_km']:,.0f} km", f"{n['single_access_share_pct']:.1f}% of strategic length"),
        ("Single-access share of strategic length with secondary and tertiary roads counted", f"{n['single_access_share_five_classes']:.1f}%",
         f"{n['single_access_share_strategic']:.1f}% on strategic roads alone in the same road release"),
        ("Landslide frequency on single-access links relative to other links", f"{n['hazard_ratio_global']:.2f}",
         f"{n['hazard_ratio_plus_secondary_tertiary']:.2f} with secondary and tertiary roads counted"),
        ("Isolated urban residents per year, strategic roads alone", f"{million(n['strategic_residents'])} million", ""),
        ("Isolated urban residents per year, five road classes", f"{million(n['five_class_residents'])} million",
         f"{million(n['five_class_residents_width_low'])} to {million(n['five_class_residents_width_high'])} million across corridor widths of 30 to 220 m"),
        ("Isolated person-days per year, five road classes", f"{million(n['five_class_person_days'])} million",
         f"{million(n['five_class_person_days_low'])} to {million(n['five_class_person_days_high'])} million across clearance times"),
        ("Strategic links with no alternative that isolate an urban center", f"{n['isolating_links_five_class_roads_sourced_constants']:,.0f}",
         f"{n['links_for_90pct_five_class_roads_sourced_constants']:.0f} account for 90% of person-days"),
        ("Isolated residents under 10-year and 50-year regional clusters", f"{million(n['five_class_residents_10yr'])} and {million(n['five_class_residents_50yr'])} million", ""),
        ("Change in combined landslide rate by 2080, SSP2-4.5 and SSP5-8.5", f"{n['ssp245_2080_dual_escalation_pct_med']:.1f}% and {n['ssp585_2080_dual_escalation_pct_med']:.1f}%",
         f"{n['ssp245_2080_combined_low']:.1f} to {n['ssp245_2080_combined_high']:.1f}% and {n['ssp585_2080_combined_low']:.1f} to {n['ssp585_2080_combined_high']:.1f}%, 10th to 90th percentile across climate models"),
        ("Added isolated person-days per year by 2080, SSP2-4.5 and SSP5-8.5",
         f"{million(n['ssp245_2080_add_iso_person_days_500k_med'])} and {million(n['ssp585_2080_add_iso_person_days_500k_med'])} million", ""),
        ("Isolation removed by USD 1.0 billion of bypasses and slope stabilization", f"{n['adaptation_$1B_pct_global_pd_avoided']:.1f}% on {n['adaptation_$1B_n_links_treated']:.0f} links",
         f"{n['adaptation_$1B_p05']:.1f} to {n['adaptation_$1B_p95']:.1f}%, 5 to 95% interval"),
    ]


def sensitivity_rows(n: dict, r: dict) -> list:
    gl, ead = r["exposure"]["global_landslide"], r["damage"]["global_ead_flat_mc"]
    cost = r["damage"]["global_ead_by_cost_schedule"]
    comp = r["validation"]["completeness_audit_188_countries"]
    cv = r["validation"]["spatial_block_cv"]
    beta = r["future"]["scenarios"]["ssp585_2080"]["dual_escalation_pct_beta_1p0_to_2p2"]
    auc = lambda c: f"{n[f'road_test_{c}_auc_link']:.3f} ({n[f'road_test_{c}_auc_ci_low_link']:.3f} to {n[f'road_test_{c}_auc_ci_high_link']:.3f})"
    return [
        ("Unit construction cost: uniform, graded by income, doubled spread", "Expected annual damage",
         f"USD {cost['flat']['ead_med_usd'] / 1e9:.2f}, {cost['rocks_income_graded']['ead_med_usd'] / 1e9:.2f} and {cost['spread_2x']['ead_med_usd'] / 1e9:.2f} billion"),
        ("Rainfall frequency layer: mean and median", "Expected annual damage",
         f"USD {ead['rf_mean_only_med_usd'] / 1e9:.2f} and {ead['rf_med_only_med_usd'] / 1e9:.2f} billion, with {million(gl['rf_mean_exposed_km'])} and {million(gl['rf_med_exposed_km'])} million km at nonzero frequency"),
        ("Corridor width: 30, 70 and 220 m", "Isolated residents per year, five road classes",
         f"{million(n['five_class_residents_width_low'])}, {million(n['five_class_residents'])} and {million(n['five_class_residents_width_high'])} million"),
        ("Clearance time: 0.5, 1 and 2.3 times the central values", "Isolated person-days per year, five road classes",
         f"{million(n['five_class_person_days_low'])}, {million(n['five_class_person_days'])} and {million(n['five_class_person_days_high'])} million"),
        ("Road classes counted: strategic, five classes, plus local roads, plus service roads and tracks", "Isolated residents per year",
         f"{million(n['strategic_residents'])}, {million(n['five_class_residents'])}, {million(n['plus_local_residents'])} and {million(n['plus_tracks_residents'])} million"),
        ("Earlier assumed constants on strategic roads alone", "Isolated residents and person-days per year",
         f"{million(n['original_constants_residents'])} and {million(n['original_constants_person_days'])} million"),
        ("Mapped length scaled to the GRIP4 inventory, 184 countries", "Change in exposure and in isolated person-days",
         f"{comp['undermapping_upside_exposure_pct']:.1f}% and {comp['undermapping_upside_isolation_pct']:.1f}% higher"),
        ("Each continent held out in turn", "Rank correlation for damage burden and for isolation",
         f"{cv['landslide_gdp_burden_spatial_oof']['spearman_rho']:.3f} and {cv['topological_isolation_spatial_oof']['spearman_rho']:.3f}"),
        ("Landslides on roads dated 2019 or later: Italy, Alaska, Nepal", "Probability that an event segment outranks a random network kilometer",
         f"{auc('ITA')}, {auc('USA')} and {auc('NPL')}"),
        ("Draws of treatment effectiveness at USD 1.0 billion", "Isolation removed",
         f"{n['adaptation_$1B_pct_global_pd_avoided']:.1f}% ({n['adaptation_$1B_p05']:.1f} to {n['adaptation_$1B_p95']:.1f}%)"),
        ("Rainfall elasticity of 1.0, 1.5 and 2.2, SSP5-8.5 by 2080", "Change in combined landslide rate",
         f"{beta[0]:.1f}%, {n['ssp585_2080_dual_escalation_pct_med']:.1f}% and {beta[1]:.1f}%"),
    ]


def render(rows: list, headers: list, widths: tuple, out_dir: Path, name: str):
    import matplotlib.pyplot as plt
    import landslide_style as st
    import landslide_frame as fr

    st.apply_rc(min_pt=6.8)
    fs, line_h, pad = 7.0, 0.128, 0.075
    wrapped = [[textwrap.wrap(str(c), w) or [""] for c, w in zip(row, widths)] for row in rows]
    heights = [max(len(c) for c in row) * line_h + pad for row in wrapped]
    hdr_h, margin = 0.26, 0.10
    fig_h = margin * 2 + hdr_h + sum(heights)
    fig = plt.figure(figsize=(fr.NATURE_FULL_W, fig_h))
    ax = fig.add_axes([0.01, 0.0, 0.98, 1.0])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, fig_h)
    ax.axis("off")
    col_x = [0.0, 0.405, 0.650]
    y = fig_h - margin
    ax.plot([0, 1], [y, y], color=st.INK, lw=1.0)
    for h, cx in zip(headers, col_x):
        ax.text(cx, y - hdr_h / 2, h, fontsize=fs, fontweight="bold", ha="left", va="center", color=st.INK)
    y -= hdr_h
    ax.plot([0, 1], [y, y], color=st.INK, lw=0.55)
    for row, hgt in zip(wrapped, heights):
        for cell, cx in zip(row, col_x):
            ax.text(cx, y - pad / 2 - 0.02, "\n".join(cell), fontsize=fs, ha="left", va="top", color=st.INK, linespacing=1.15)
        y -= hgt
    ax.plot([0, 1], [y, y], color=st.INK, lw=1.0)
    return fr.save_figure(fig, str(out_dir), name)


def main():
    import pandas as pd

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--numbers", type=Path, default=REPO / "data" / "figures" / "tables" / "headline_values.csv")
    ap.add_argument("--results", type=Path, default=REPO / "data" / "figures" / "tables" / "results.json")
    ap.add_argument("--out", default=str(HERE))
    a = ap.parse_args()
    os.environ.setdefault("MPLBACKEND", "Agg")
    sys.path[:0] = [str(REPO / "common")]
    num = pd.read_csv(a.numbers)
    n = dict(zip(num["key"], num["value"]))
    r = json.loads(a.results.read_text())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows, headers in [
        ("EDTable1_global_summary", summary_rows(n, r), HEADERS),
        ("EDTable2_sensitivity_validation", sensitivity_rows(n, r), ["Variation or test", "Quantity", "Result"]),
    ]:
        pd.DataFrame(rows, columns=headers).to_csv(out / f"{name}.csv", index=False)
        png, pdf = render(rows, headers, (58, 34, 50), out, name)
        print(png)


if __name__ == "__main__":
    main()
