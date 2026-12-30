# Incomplete road maps misdirect adaptation to landslide isolation

Code and figure data for a global assessment of how the road map chosen for an analysis changes the estimate of landslide isolation and the ranking of roads for adaptation. Every edge of 294 million road edges in 243 countries and territories (54.4 million km) is closed alone, and the residents left without a route to a settlement of at least 50,000 inhabitants are counted on four nested road maps: major roads, five road classes, all mapped roads, and roads not tagged as unpaved. Isolation is 23.19 million person-days a year on the major-road map and 9.58 million on all mapped roads. Closures of secondary, tertiary and local roads cause 70% of isolation on all mapped roads, and a budget of USD 1.0 billion ranked on the major-road map forgoes 85% of the isolation it removes when ranked on all mapped roads. Two further maps of the same roads, the GRIP4 inventory and the main map as it stood in January 2018, and a test that removes minor roads at random, measure the effect of roads missing from the map.

**Keywords:** landslides, road networks, network completeness, isolation, rural access, infrastructure risk, climate adaptation

## Analysis

The analysis of the paper is in the folders network and all_population. The scripts run in the order of the table, and the head of each script gives its purpose and its arguments.

| Step | Script | What it does |
|---|---|---|
| 1 | network/global/scripts/download_overture_global.py | Downloads the Overture Maps road segments of the release used for the global network. |
| 2 | network/global/scripts/build_edges.py | Splits road segments at their junctions into edges with length, class, surface tag, travel time and landslide frequency. |
| 3 | all_population/delineate_settlements.py | Delineates settlements on a population grid at 1,500 and 300 residents per km2 and classes them by population. |
| 4 | all_population/run_all_population.py | Counts isolation from single closures, country by country, on the four road maps, for four destination sizes, two settlement rules and up to four population grids. It also searches the fastest route around each isolating major-road edge. Options run the random removal of minor roads (--thin), the comparison with direct removal (--check), a subset of maps (--maps) and the map all_roads_major_entry, which keeps residents at their entry node on the major-road map. |
| 5 | all_population/summarize_all_population.py | Totals by road map, country and income group, the split into total disconnection and secondary access, the agreement of country ranks and of leading stretches, detours, and the cost of isolation by budget. |
| 6 | all_population/summarize_entry_held_fixed.py | The share of the major-road estimate with another mapped route when the entry point is held fixed. |
| 7 | all_population/build_grip4_edges.py, all_population/build_earlier_map_edges.py | Build the road network of GRIP4 and the main network reduced to the roads present in an OpenStreetMap extract of an earlier date. Steps 4 and 5 then run on each with --edges. |
| 8 | all_population/compare_road_maps.py | Compares isolation, country ranks and the cost of isolation on another road map with the main map. |
| 9 | all_population/summarize_thinning.py | Isolation after random removal of minor roads against the full map. |
| 10 | all_population/isolation_drivers.py | Associations of isolation with hazard on the roads, network form, income and governance across one-degree cells. |
| 11 | all_population/make_figure_tables.py, all_population/freeze_numbers_all_population.py, all_population/make_manuscript_tables.py | Write the tables the figures read, one long table of every number quoted in the paper with its file, row and column, and the tables of the manuscript. |

all_population/bridge_isolation.py holds the search for the edges whose closure isolates residents. `python all_population/bridge_isolation.py test` compares it with direct removal of every edge on 300 random networks. all_population/reproduce_city_totals.py runs the comparison case that counts urban centers alone. The folder common holds the figure style, the panel layout and save helpers, and the Robinson base map.

A typical run, from the repository folder, with PROJECT the folder that holds the inputs listed under Source data:

    python all_population/delineate_settlements.py POPULATION_GEOTIFF URBAN_CENTERS_CSV settlements
    python all_population/run_all_population.py PROJECT settlements main_run 3
    python all_population/summarize_all_population.py PROJECT main_run summary
    python all_population/run_all_population.py PROJECT settlements entry_run 3 --maps=all_roads_major_entry --detours=0
    python all_population/summarize_entry_held_fixed.py entry_run summary_entry_held_fixed summary

## Manuscript

The folder manuscript holds the text of the paper (manuscript.md) and its Supplementary Information (supplementary_information.md) in Markdown, with each figure and table in place, and the same two documents as Word files.

## Figures

The folder figures holds the script behind each figure of the paper, one folder per figure, with the figure it draws as PNG (400 dpi) and PDF. Text is set in Arial, or Helvetica where Arial is absent, and a script stops with a message if neither font is installed. The scripts read the tables in data/figures/tables/_all_population, so every figure can be drawn without the source data, for example

    python figures/Fig5_cost_of_isolation/make_fig5_cost_of_isolation.py

--out writes the figure to another folder and --data points a script to another copy of the tables.

| Figure | Content | Script (in figures/) | Inputs (in data/figures/tables/_all_population) |
|---|---|---|---|
| Figure 1 | Isolation on all mapped roads by one-degree cell, in the leading countries and on the leading stretches | Fig1_isolation_on_all_roads/make_fig1_isolation_on_all_roads.py | isolation_by_cell.csv, isolation_by_country.csv, stretch_concentration.csv |
| Figure 2 | Isolation on the four road maps by size of the destination settlement and by income group | Fig2_isolation_by_road_map/make_fig2_isolation_by_road_map.py | isolation_all_population_world.csv, disconnection_and_secondary_access.csv |
| Figure 3 | Total disconnection, secondary access and detours | Fig3_secondary_access_and_detours/make_fig3_secondary_access_and_detours.py | disconnection_and_secondary_access.csv, detour_time_distribution.csv, detour_summary.csv |
| Figure 4 | Country isolation on two maps and isolation by class of the closed road | Fig4_closures_and_ranks_missed/make_fig4_closures_and_ranks_missed.py | isolation_by_country.csv, all_roads_isolation_by_class_of_closed_road.csv |
| Figure 5 | Cost of isolation by budget | Fig5_cost_of_isolation/make_fig5_cost_of_isolation.py | cost_of_isolation.csv |
| Figure 6 | Isolation on GRIP4, on the map of January 2018 and after random removal of minor roads | Fig6_other_road_maps/make_fig6_other_road_maps.py | grip4_against_main_by_country.csv, earlier_2018_against_main_by_country.csv, cost_of_isolation.csv, cost_of_isolation_ranked_on_grip4.csv, cost_of_isolation_ranked_on_earlier_2018.csv, thinning_summary.csv |
| Figure 7 | Hazard on the roads and network form across one-degree cells | Fig7_hazard_and_network_form/make_fig7_hazard_and_network_form.py | isolation_drivers.csv, isolation_by_hazard_and_network_form.csv |

The same list is in figures/figure_scripts.csv.

## Figure inputs

The 29 tables in data/figures/tables/_all_population are sums by country, income group, road class, road map and budget, written by all_population/make_figure_tables.py. They hold no hazard raster, no population grid and no road geometry. Tables of single stretches give a midpoint, a road class and a length. data/supplementary_data/Supplementary_Data_1_isolation_by_country.csv is the country table of the paper. data/ancillary/country_covariates.csv holds the income group, income per person and government effectiveness of each country, and data/figures/naturalearth holds the Natural Earth country outlines.

## Source data

The analysis reads the inputs below. None is included. Obtain each from its provider, accept the provider's terms, and place the files at the paths given, relative to the project folder.

| Product | Used for | Source | Path |
|---|---|---|---|
| Overture Maps transportation segments, release 2026-11-18.0<sup>1</sup> | The road network of every class | https://overturemaps.org (ODbL 1.0), downloaded by network/global/scripts/download_overture_global.py | network/global/edges after step 2 |
| Global Landslide Hazard Map<sup>2</sup>: annual frequency of rainfall-triggered and earthquake-triggered landslides at 30 arcsec | Closure rate of each edge | World Bank Data Catalog, dataset 0037584 (CC BY-NC 4.0) | data/raw/landslide_hazard_arup |
| LandScan Global 2026 and 2020 | Residents and settlements | Oak Ridge National Laboratory, https://landscan.ornl.gov | data/population/landscan_global_2026, data/population/landscan_global_2020 |
| WorldPop population counts at 1 km, 2020 | Second population grid | https://www.worldpop.org | network/population_check/worldpop_1km_2020 |
| GHS-POP R2023A, epoch 2020, 30 arcsec<sup>3</sup> | Third population grid | https://doi.org/10.2905/2FF68A52-5B5B-4A22-8F40-C41DA8332CFE | data/population/ghs_pop_2020 |
| GRIP4 global roads<sup>4</sup>, regional geodatabases | Second road inventory | https://doi.org/10.5281/zenodo.6420961 | given to build_grip4_edges.py |
| OpenStreetMap country extracts dated 1 January 2018 | The main map as it stood in January 2018 | Geofabrik, https://download.geofabrik.de (ODbL 1.0) | given to build_earlier_map_edges.py |
| GHS Urban Centre Database<sup>5</sup> | Check of the delineated settlements and the comparison case | https://human-settlement.emergency.copernicus.eu | given to delineate_settlements.py |
| Natural Earth 1:10m admin-0 countries | Country of each population cell and base maps | https://www.naturalearthdata.com | data/figures/naturalearth (included) |

## Earlier analysis

The folders measurement, damage, topology, future, validation and supplementary_tables, and the figure folders not listed above, hold an earlier analysis that counted urban centers on the strategic network. README_earlier_analysis.md documents them. validation/independent_validation.py produces the tests of the hazard layer against landslide inventories that the Supplementary Information reports.

## Environment

environment.yml creates a conda environment with Python 3.12 and the packages the code imports (`conda env create -f environment.yml`), and requirements.txt lists the same packages for pip.

## Sources

The source products keep the licenses and terms of their providers. The files in data/figures, data/ancillary and data/supplementary_data are derived from the source products, and none of them holds a hazard raster, a population grid or a road geometry.

## References

<sup>1</sup> Overture Maps Foundation (2026). *Overture Maps transportation theme*, release 2026-11-18.0. https://overturemaps.org

<sup>2</sup> Arup (2020). *The Global Landslide Hazard Map: Final Project Report*. World Bank Group and Global Facility for Disaster Reduction and Recovery. World Bank Data Catalog, dataset 0037584.

<sup>3</sup> Schiavina, M., Freire, S., Carioli, A., & MacManus, K. (2023). *GHS-POP R2023A: GHS population grid multitemporal (1975–2030)*. European Commission, Joint Research Centre. https://doi.org/10.2905/2FF68A52-5B5B-4A22-8F40-C41DA8332CFE

<sup>4</sup> Meijer, J. R., Huijbregts, M. A. J., Schotten, K. C. G. J., & Schipper, A. M. (2018). Global patterns of current and future road infrastructure. *Environmental Research Letters, 13*, 064006.

<sup>5</sup> European Commission, Joint Research Centre. *GHS Urban Centre Database*. Global Human Settlement Layer. https://human-settlement.emergency.copernicus.eu

## License

The code and figures are released under the Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International License (see LICENSE). The source data are not covered by this license.
