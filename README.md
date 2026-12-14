# Landslide isolation concentrates on single-access mountain roads

Code and figure data for a global assessment of landslide risk to the road network. The analysis measures the exposure of 17.53 million km of road in 214 countries and territories to rainfall-triggered and earthquake-triggered landslides, estimates direct damage, identifies the links of the strategic network (5.81 million km in 156 countries) whose loss disconnects part of a national network, counts the secondary, tertiary, local and service roads that offer a way around them, and estimates the urban population that landslides isolate on the links that remain without an alternative, how that isolation changes with rainfall intensification to 2080, and which stabilization and bypass investments remove the most isolation per dollar. The source products are not redistributed here (see Source data).

**Keywords:** landslides, road networks, network redundancy, urban isolation, infrastructure risk, climate adaptation, mountain regions

## Analyses

| Folder | Contents |
|---|---|
| common | Shared settings and helpers. landslide_config.py holds the paths, the road classes, the income groups and the Monte Carlo settings. landslide_style.py, landslide_frame.py and landslide_robinson.py hold the figure style, the panel layout and save helpers, and the Robinson base map. |
| measurement | From the tile accumulators to exposure tables. combine_full_network.py sums road length and length-weighted annual landslide frequency (rainfall-triggered mean and median, earthquake-triggered, ThinkHazard class) by tile, country, road class, income group and IPCC AR6 region, and the overlap of landslide hazard with six further hazards on 500 m sub-segments. building_exposure.py counts the buildings of twelve countries on cells with landslide hazard. |
| damage | Direct damage. landslide_damage_mc.py assigns the road vulnerability curves to road classes, draws expected annual disrupted length and damage in a Monte Carlo over the damage ratio, the effective width, the unit cost and the rainfall frequency model (3,000 draws), decomposes the variance, compares income groups, fits the burden regressions and maps spatial clusters. |
| topology | Network structure and isolation. mountain_network_isolation.py builds the routable strategic network of each country, finds the single-access links (graph bridges), attaches landslide frequency, and simulates link failure and the urban population isolated, counting every urban center of 50,000 residents or more. link_hazard_isolation.py reads the landslide frequency at each strategic segment. all_class_redundancy.py adds the secondary, tertiary, local and service roads and tracks of a later Overture release and finds the strategic segments that keep no alternative at each road set. isolation_all_class.py runs the isolation model for a road set and a set of constants (isolation_parameters.json). isolation_scenario_tables.py assembles the road-set tables. adaptation_frontier.py ranks slope stabilization and bypass options on the isolating links under a budget. extract_corridor_insets_five_class.py cuts the two corridors mapped in Fig. 2. |
| future | Climate scaling and hazard overlap. rx1day_scaling_build.py derives the change in annual maximum daily precipitation per degree of warming in each AR6 region from CMIP6 regional means. climate_and_cascades.py scales rainfall-triggered frequency by that change under SSP2-4.5 and SSP5-8.5 for 2050 and 2080, holds earthquake-triggered frequency fixed, carries the change through the isolation model, and sums the road length at landslide hazard together with wildfire, heat and drought hazard. |
| validation | Consistency checks. benchmark_and_circularity.py compares the landslide layers with one another, measures the overlap of landslide and flood hazard, adjusts for road-network completeness against GRIP4, refits the country relationships with each continent held out, and tabulates earlier global estimates. independent_validation.py tests the landslide frequency on the road network against four landslide inventories dated 2019 or later. |
| supplementary_tables | The tables of the paper. build_all_tables_and_data.py assembles results.json, copies the results to data/figures/tables, and writes the supplementary tables and workbooks. headline_values.py collects the values quoted in the paper, each with the table it comes from. |
| figures | The script and the output of each figure, Extended Data figure and Extended Data table of the paper (see Figures). figures/plotting holds the plotting code the scripts share. |

run_pipeline.py runs the stages in order, from the tile accumulators to the tables and the figures. From the repository folder,

    python run_pipeline.py measurement
    python run_pipeline.py damage
    python run_pipeline.py topology
    python run_pipeline.py future
    python run_pipeline.py validation
    python run_pipeline.py tables
    python run_pipeline.py figures
    python run_pipeline.py workbook

or `python run_pipeline.py all` for every stage. One script runs on its own with `python run_pipeline.py module <script> [arguments]`, for example `python run_pipeline.py module topology/mountain_network_isolation.py --isos NPL,TJK`. The topology stage reads the full strategic network of every country and the road segments of every class from the Overture release, and is the longest.

The topology stage runs the isolation model six times with 2,000 Monte Carlo draws. The central case counts the five road classes with the sourced constants and writes to data/processed/_topology. The strategic-roads-only case writes to data/processed_strategic/_topology. Four further runs add local roads, add service roads and tracks, and repeat the first two cases with the earlier constants (data/processed/_topology_plus_local, _topology_plus_tracks, _topology_strategic_original_constants and _topology_original_constants). The eight countries with the largest networks (Brazil, China, France, Germany, India, Japan, Russia and the United States) are processed with the five road classes only.

The analysis reads its inputs from data/raw, data/interim and data/ancillary and writes its results to data/processed, all inside the repository folder (see Source data for the inputs to place there). The tables stage copies the results to data/figures/tables and writes the tables the figures read. MH7_DIR points the measurement stage to another copy of the tile accumulators, and each script of the topology, future and validation stages takes its input and output folders as arguments (`--help` lists them).

## Figures

The folder figures holds the script behind each figure, Extended Data figure and Extended Data table of the paper, one folder per figure and one for the two tables, with the figure it draws as PNG (400 dpi) and PDF. Text is set in Arial, or Helvetica where Arial is absent, and a script stops with a message if neither font is installed. The folder data/figures holds the inputs the scripts read, so the figures can be drawn without the source products or the analysis. Run a script from the repository folder without arguments, for example

    python figures/Fig1_dual_trigger_damage/make_fig1_dual_trigger_damage.py

Each script writes the figure to its own folder, or to the folder given by --out, and adds _r1, _r2 and so on to the name so that an existing figure is never overwritten. --data points a script to another copy of the figure inputs, and for Figure 1 and Extended Data Figs. 1 to 4, 6 and 7 --pipeline draws the figure from the outputs of run_pipeline.py in data/processed.

Figure 2 is the one exception. Its panels b and c map the roads of five classes along two corridors (Anzob in Tajikistan and western Nepal), and those road geometries derive from Overture Maps and are not included. topology/extract_corridor_insets_five_class.py writes them to data/interim/corridor_insets_five_class from the Overture release and the outputs of topology/all_class_redundancy.py (see Source data), after which the script of Figure 2 runs as the others do.

| Figure | Content | Script (in figures/) | Inputs (in data/figures/tables) |
|---|---|---|---|
| Figure 1 | Landslide exposure and direct damage on the road network | Fig1_dual_trigger_damage/make_fig1_dual_trigger_damage.py | _exposure/country_exposure.csv, _exposure/class_exposure.csv, _damage/global_mc_shared.npy, _damage/global_mc_indep.npy, results.json |
| Figure 2 | Road links that isolate urban centers | Fig2_isolation_links/make_fig2_isolation_links.py | _topology_all_centers/isolation_links.csv, _topology_all_centers/isolation_by_country.csv, and data/interim/corridor_insets_five_class (not included) |
| Figure 3 | Projected change in landslide rate and overlap with other hazards | Fig3_climate_landslide_rate/make_fig3_climate_landslide_rate.py | _future_all_centers/country_rate_change_ssp585_2080.csv, added_isolation_by_scenario.csv, region_rate_change_ssp585_2080.csv, hazard_overlap_ratio.csv |
| Figure 4 | Isolation removed by bypass and stabilization of isolating links | Fig4_link_treatment/make_fig4_link_treatment.py | _adaptation_all_centers/isolation_removed_by_budget.csv, treatment_by_country.csv |
| Extended Data Fig. 1 | Landslide rates by tile and latitude | EDFig1_tile_geography/make_edfig1_tile_geography.py | _exposure/tile_landslide.csv |
| Extended Data Fig. 2 | Road vulnerability curves and parameter sensitivity | EDFig2_vulnerability_sensitivity/make_edfig2_vulnerability_sensitivity.py | _damage/nirandjan_landslide_curves.csv, results.json |
| Extended Data Fig. 3 | Exposure and damage burden by income group | EDFig3_burden_equity/make_edfig3_burden_equity.py | _damage/country_damage.csv, _damage/income_tests.csv, _damage/burden_regression.csv |
| Extended Data Fig. 4 | Spatial clusters of landslide intensity and damage burden | EDFig4_spatial_clustering/make_edfig4_spatial_clustering.py | _damage/lisa_countries.csv, results.json |
| Extended Data Fig. 5 | Clustered failures, hazard ratio and detours | EDFig5_clusters_hazard_ratio_detours/make_edfig5_clusters_hazard_ratio_detours.py | _topology_all_centers/cluster_isolation_by_income.csv, strategic_hazard_ratio_and_detours.csv |
| Extended Data Fig. 6 | Road at landslide and wildfire hazard together | EDFig6_pyro_geomorphic_corridors/make_edfig6_pyro_geomorphic_corridors.py | _future/cascades_pyro_cryo.csv |
| Extended Data Fig. 7 | Hazard layer agreement, network completeness and held-out validation | EDFig7_validation_completeness/make_edfig7_validation_completeness.py | _validation/model_cross_checks.csv, _validation/spatial_block_cv.csv, results.json |
| Extended Data Fig. 8 | Links that isolate the most people | EDFig8_isolating_links/make_edfig8_isolating_links.py | _topology_all_centers/isolation_links.csv |
| Extended Data Table 1 | Global summary statistics | EDTables_summary_sensitivity/make_extended_data_tables.py | headline_values.csv, results.json |
| Extended Data Table 2 | Sensitivity and validation | EDTables_summary_sensitivity/make_extended_data_tables.py | headline_values.csv, results.json |

The same list is in figures/figure_scripts.csv. The Extended Data table script draws both tables and also writes each as CSV beside the figure. The maps are drawn in the Robinson projection.

## Figure inputs

| File or folder in data/figures | Contents | Written by |
|---|---|---|
| tables/_exposure/country_exposure.csv, country_class_exposure.csv, class_exposure.csv, income_exposure.csv, ar6_exposure.csv | Road length exposed to rainfall-triggered and earthquake-triggered landslide hazard and length-weighted annual frequency, by country, country and road class, road class, income group and AR6 region | measurement/combine_full_network.py |
| tables/_exposure/tile_landslide.csv, exposure_summary.json | The same quantities in the 246 tiles of 10 by 10 degrees that contain roads, and the global totals | measurement/combine_full_network.py |
| tables/_damage/country_damage.csv, damage_mc_summary.json, global_mc_shared.npy, global_mc_indep.npy | Expected annual disrupted length and damage by country with their intervals, and the 3,000 global draws under shared and independent sampling of the parameters | damage/landslide_damage_mc.py |
| tables/_damage/nirandjan_landslide_curves.csv | The 34 road damage ratios for landslides taken from the vulnerability database of Nirandjan et al.<sup>3</sup> (CC BY 4.0), with the road classes each is assigned to | damage/landslide_damage_mc.py |
| tables/_damage/cost_schedules.csv, variance_decomposition.csv, income_tests.csv, burden_regression.csv, lisa_countries.csv | Damage under three unit-cost schedules, variance shares of the sampled parameters, tests across income groups, the burden regressions, and the local Moran clusters by country | damage/landslide_damage_mc.py |
| tables/_topology/country_topology_isolation.csv, topology_summary.json | The central case (five road classes, sourced constants). By country: strategic network length, single-access links, and expected isolated population and person-days under annual hazard and under event clusters. In this case the frequency on a strategic segment is scaled by the share of its length that keeps no alternative, so the hazard ratio of single-access links, the detour ratios and the comparison with river flooding are taken from the strategic-roads-only run | topology/isolation_all_class.py |
| tables/_topology/global_bottleneck_links_top250.csv | The 250 single-access links with the highest expected annual isolated person-days in the central case: midpoint, road class, length, failure probability and population isolated (no geometry) | topology/isolation_all_class.py |
| tables/_topology_strategic/topology_summary.json, adaptation_summary.json | Summaries of the strategic-roads-only run: single-access length, hazard ratio, detours, the comparison with river flooding, and the allocation ranked by damage | topology/isolation_all_class.py, topology/adaptation_frontier.py |
| tables/_topology_all_centers/isolation_links.csv, isolation_by_country.csv, isolation_scenarios.csv | The links that isolate an urban center under four road sets (strategic, five classes, plus local roads, plus service roads and tracks): midpoint, road class, length, closure probability, residents isolated and person-days (no geometry), with the totals by country and by road set | topology/isolation_scenario_tables.py |
| tables/_topology_all_centers/cluster_isolation_by_income.csv, strategic_hazard_ratio_and_detours.csv | Isolation under annual hazard and under 10-year and 50-year event clusters by income group, and the hazard ratio and detour ratios by country on strategic roads | figures/plotting/isolation_figure_tables.py |
| tables/_road_classes/isolation_scenario_ladder.csv, isolation_scenarios_by_country.csv, isolation_link_concentration.csv, isolation_links_by_scenario.csv | Isolation under the six runs of the model (four road sets with the sourced constants, two with the earlier constants), by run and by country, and the concentration of person-days on links | topology/isolation_scenario_tables.py |
| tables/_road_classes/all_class_redundancy_by_country.csv, all_class_totals.csv, all_class_exposure_by_class.csv, all_class_exposure_by_class_by_country.csv, all_class_single_access_hazard_by_country.csv, all_class_single_access_hazard_ratio.csv | Road length, single-access share and landslide frequency by road class and road set, by country and in total | topology/all_class_redundancy.py, topology/isolation_scenario_tables.py |
| tables/_road_classes/link_pass_segment_hazard_stats.csv | Landslide frequency read at each strategic segment against the tile average: agreement, share of length at zero frequency and concentration | topology/isolation_scenario_tables.py |
| tables/_topology/adaptation_frontier_curve.csv, adaptation_by_country.csv, adaptation_summary.json | Isolation removed against budget for stabilization, bypass and both in the central case, and the allocation by country | topology/adaptation_frontier.py |
| tables/_adaptation_all_centers/isolation_removed_by_budget.csv, treatment_by_country.csv | Isolation removed against budget by option, with the damage-ranked allocation on strategic roads, and spending and person-days removed by country | figures/plotting/isolation_figure_tables.py |
| tables/_future/future_country_scenarios.csv, future_ar6_scenarios.csv, future_summary.json | Landslide frequency and isolation by country and AR6 region under four scenario and horizon pairs | future/climate_and_cascades.py |
| tables/_future_all_centers/country_rate_change_ssp585_2080.csv, added_isolation_by_scenario.csv, region_rate_change_ssp585_2080.csv, hazard_overlap_ratio.csv | Change in landslide rate by country and AR6 region under SSP5-8.5 by 2080, added isolated person-days by scenario with the 10th and 90th percentiles across climate models, and the overlap of landslide hazard with six further hazards | figures/plotting/isolation_figure_tables.py |
| tables/_future/cascades_pyro_cryo.csv | Road length at landslide hazard together with wildfire, heat and drought hazard, by country and severity level | future/climate_and_cascades.py |
| tables/_validation/model_cross_checks.csv, spatial_block_cv.csv, literature_benchmarks.csv, validation_summary.json | Agreement among the landslide layers, overlap with flood hazard, completeness adjustment, held-out fits and earlier global estimates | validation/benchmark_and_circularity.py |
| tables/_validation/flood_detour_ref.csv | Median detour ratio by country under river flooding, from the flood co-exposure study | topology/mountain_network_isolation.py |
| tables/_validation/independent_validation_road_test.csv, independent_validation_map_test.csv | Landslide frequency at the road segments nearest to recorded landslides against the rest of the network, and at mapped landslide points against the country, for inventories dated 2019 or later | validation/independent_validation.py |
| tables/_buildings/building_exposure_by_country.csv | Buildings on cells with rainfall-triggered and earthquake-triggered landslide hazard in twelve countries | measurement/building_exposure.py |
| tables/results.json | The summaries of the exposure, damage, central topology, adaptation, future and validation stages in one file | supplementary_tables/build_all_tables_and_data.py |
| tables/headline_values.csv | The values quoted in the paper, each with the table and the run it comes from | supplementary_tables/headline_values.py |
| naturalearth | Natural Earth 1:10m admin-0 countries, version 5.1.1. The scripts write a base-map cache to data/interim/basemap on the first run. | Natural Earth |

The folder data/ancillary holds the settings and the small country tables the analysis reads: params.yaml (unit costs, discount rates and Monte Carlo settings shared with the flood co-exposure study), income_groups.yaml and country_covariates.csv (World Bank income group, GDP, population and government effectiveness), completeness_by_country.csv (road length in this network against GRIP4, by country), A0_country_ar6_weights.csv (area share of each country in each AR6 region), isolation_parameters.json (the corridor width, the event-cluster multipliers and the clearance times of the isolation model) with parameter_evidence.csv (the published values behind them), and rx1day_scaling_by_ar6_region.csv (the change in extreme daily precipitation per degree of warming by AR6 region, derived from the CMIP6 regional means of Hauser<sup>8</sup>).

## Figure source data

The workbook data/workbook/Source_Data_Figures.xlsx holds the values plotted in the figures and Extended Data figures of the paper, one sheet per figure input table (Fig1 to Fig4, EDFig1 to EDFig8). Its Contents sheet lists the items and its Inputs sheet lists the files in data/figures/tables each one reads. figures/make_workbook.py writes the workbook from data/figures

    python figures/make_workbook.py

## Source data

The analysis reads the inputs below. None is included. Obtain each from its provider, accept the provider's terms, and place the files at the paths given, relative to the repository folder.

| Product | Used for | Source | Path in the repository |
|---|---|---|---|
| Tile accumulators of the seven-hazard pass: road length by tile, country, road class and hazard class for the 246 tiles that contain roads (b7_, cl7_, mk7_, sh7_ and tot_ Parquet files). They are sums of length and hold no raster and no geometry. | Exposure, damage, hazard overlap and the landslide frequency attached to network links | Archive grfc_tile_accumulators_other.tar.gz in the data deposit of the flood co-exposure study (global-road-flood-coexposure) | data/interim/mh7 |
| Processed results and code of the flood co-exposure study | Country covariates, income groups, AR6 weights, urban centers, network completeness and flood detour ratios | Archives grfc_processed_results.zip and grfc_code.zip in the same deposit | data/raw/flood_coexposure |
| Global Landslide Hazard Map<sup>1</sup>: mean and median annual frequency of rainfall-triggered landslides (1980 to 2018), annual frequency of earthquake-triggered landslides, and the ThinkHazard class, at 30 arcsec | The landslide hazard read at each road sub-segment in the tile pass that wrote the accumulators | World Bank Data Catalog, dataset 0037584 (CC BY-NC 4.0) | data/raw/landslide_hazard_arup (LS_RF_Mean_1980-2018_COG.tif, LS_RF_Median_1980-2018_COG.tif, ls_eq_tiled.tif, LS_TH_COG.tif), read by the topology stage, measurement/building_exposure.py and validation/independent_validation.py |
| Overture Maps transportation segments, release 2026-08-19.0<sup>2</sup>, in five road classes (motorway, trunk, primary, secondary, tertiary) | The road network, and the routable strategic network of motorway, trunk and primary roads (net_*.parquet), which the network stage of the flood co-exposure code builds | https://overturemaps.org (ODbL 1.0) | data/interim/net |
| Overture Maps transportation segments of every road class and building footprints, release 2026-11-18.0<sup>2</sup> | The secondary, tertiary, local and service roads and tracks around each strategic segment, the corridor maps of Fig. 2, and the building counts | Read from the public Overture release by topology/all_class_redundancy.py, topology/extract_corridor_insets_five_class.py and measurement/building_exposure.py (ODbL 1.0) | none, read from the release |
| Physical vulnerability database for critical infrastructure, version 1.1.0<sup>3</sup> | Road damage ratios for landslides | https://doi.org/10.5281/zenodo.13889558 (Table_D2_Hazard_Fragility_and_Vulnerability_Curves_V1.1.0.xlsx, CC BY 4.0) | data/raw/vulnerability |
| GHS Urban Centre Database<sup>4</sup>, as the table of urban centers U1_urban_centers.csv | Urban population and its location on the network | data/processed/_lcu/U1_urban_centers.csv inside grfc_processed_results.zip | data/ancillary/U1_urban_centers.csv (for topology/extract_corridor_insets_five_class.py) |
| Tile grid of the JRC global river flood hazard maps (tile_extents.geojson) | Position of each of the 271 tiles of 10 by 10 degrees | Distributed with the JRC flood hazard maps<sup>5</sup> | data/ancillary/tile_extents.geojson |
| GRIP4 global roads<sup>6</sup> | Completeness of the road network by country (the country totals are in data/ancillary/completeness_by_country.csv) | https://doi.org/10.5281/zenodo.6420961 | none, country totals included |
| IPCC AR6 reference regions<sup>7</sup> | Regional aggregation and climate scaling (the country weights are in data/ancillary/A0_country_ar6_weights.csv) | https://github.com/IPCC-WG1/Atlas | none, country weights included |
| CMIP6 regional means of climate indices at global warming levels<sup>8</sup> | Change in annual maximum daily precipitation by AR6 region (the regional values are in data/ancillary/rx1day_scaling_by_ar6_region.csv) | https://github.com/mathause/cmip_indices_regional, https://doi.org/10.5281/zenodo.4603427 | data/raw/cmip_indices_regional, downloaded by future/rx1day_scaling_build.py |
| FraneItalia, version 2, a catalog of landslides in Italy | Road test of the landslide frequency in Italy | https://doi.org/10.5281/zenodo.15144334 (CC BY 4.0) | data/raw/landslide_inventories/italy_franeitalia/FraneItalia_ver02.gpkg |
| Alaska DOT&PF Geo Event Tracker, geohazard events on state roads | Road test in Alaska | https://services.arcgis.com/r4A0V7UzH9fcLVvv/arcgis/rest/services/Geo_Event_Tracker/FeatureServer/0 | data/raw/landslide_inventories/alaska_dot_geo_event_tracker/geo_event_tracker_*.geojson |
| Nepal BIPAD portal, landslide incidents | Road test in Nepal | https://bipadportal.gov.np | data/raw/landslide_inventories/nepal_bipad/landslide_incidents_*.json |
| NASA COOLR new event inventories of rainfall-triggered landslides | Map test of the landslide frequency in the countries of the inventories | https://doi.org/10.6084/m9.figshare.26972467 | data/raw/landslide_inventories/nasa_coolr_new_events/unzipped |
| Natural Earth 1:10m admin-0 countries | Country outlines of the maps and country centroids | https://www.naturalearthdata.com/downloads/10m-cultural-vectors/10m-admin-0-countries/ | data/figures/naturalearth (included) |

## Environment

environment.yml creates a conda environment with Python 3.12 and the packages the code imports (`conda env create -f environment.yml`), and requirements.txt lists the same packages for pip: numpy, pandas, scipy, matplotlib, geopandas, shapely, pyproj, pyarrow, statsmodels, libpysal, esda, openpyxl, pyyaml, rasterio, duckdb, python-igraph, pyshp, pyogrio and affine.

## Sources

The source products keep the licenses and terms of their providers. The files in data/figures, data/ancillary and data/workbook are derived from the source products, and none of them holds a hazard raster or a road geometry. The Global Landslide Hazard Map is distributed by the World Bank under CC BY-NC 4.0. Overture Maps transportation data are distributed under ODbL 1.0. The vulnerability database, the GHS Urban Centre Database, GRIP4, the IPCC AR6 reference regions, the CMIP6 regional means, FraneItalia and the World Bank indicators are distributed under CC BY 4.0. The Alaska, Nepal and NASA inventories carry the terms of their providers. Natural Earth is in the public domain.

## References

<sup>1</sup> Arup (2020). *The Global Landslide Hazard Map: Final Project Report*. World Bank Group and Global Facility for Disaster Reduction and Recovery. World Bank Data Catalog, dataset 0037584.

<sup>2</sup> Overture Maps Foundation (2026). *Overture Maps transportation and buildings themes*, releases 2026-08-19.0 and 2026-11-18.0. https://overturemaps.org

<sup>3</sup> Nirandjan, S., et al. (2024). Physical vulnerability database for critical infrastructure hazard risk assessments. *Natural Hazards and Earth System Sciences, 24*, 4341–4368. Data: https://doi.org/10.5281/zenodo.13889558

<sup>4</sup> European Commission, Joint Research Centre. *GHS Urban Centre Database*. Global Human Settlement Layer. https://human-settlement.emergency.copernicus.eu

<sup>5</sup> European Commission, Joint Research Centre. *Global river flood hazard maps*. JRC Data Catalogue. https://data.jrc.ec.europa.eu

<sup>6</sup> Meijer, J. R., Huijbregts, M. A. J., Schotten, K. C. G. J., & Schipper, A. M. (2018). Global patterns of current and future road infrastructure. *Environmental Research Letters, 13*, 064006.

<sup>7</sup> Iturbide, M., et al. (2020). An update of IPCC climate reference regions for subcontinental analysis of climate model data: definition and aggregated datasets. *Earth System Science Data, 12*, 2959–2970.

<sup>8</sup> Hauser, M. (2021). *Multi-model-median regional means at warming levels for selected indices (CMIP6)*. https://doi.org/10.5281/zenodo.4603427

## License

The code and figures are released under the Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International License (see LICENSE). The source data are not covered by this license.
