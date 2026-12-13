# Landslide isolation concentrates on single-access mountain roads

Code and figure data for a global assessment of landslide risk to the road network. The analysis measures the exposure of 17.53 million km of road in 214 countries and territories to rainfall-triggered and earthquake-triggered landslides, estimates direct damage, identifies the links of the strategic network (5.81 million km in 156 countries) whose loss disconnects part of a national network, and estimates the urban population that landslides isolate on those links, how that isolation changes with rainfall intensification to 2080, and which stabilization and bypass investments remove the most isolation per dollar. The source products are not redistributed here (see Source data).

**Keywords:** landslides, road networks, network redundancy, urban isolation, infrastructure risk, climate adaptation, mountain regions

## Analyses

| Folder | Contents |
|---|---|
| common | Shared settings and helpers. landslide_config.py holds the paths, the road classes, the income groups and the Monte Carlo settings. landslide_style.py, landslide_frame.py and landslide_robinson.py hold the figure style, the panel layout and save helpers, and the Robinson base map. |
| measurement | From the tile accumulators to exposure tables. combine_full_network.py sums road length and length-weighted annual landslide frequency (rainfall-triggered mean and median, earthquake-triggered, ThinkHazard class) by tile, country, road class, income group and IPCC AR6 region, and the overlap of landslide hazard with six further hazards on 500 m sub-segments. |
| damage | Direct damage. landslide_damage_mc.py assigns the road vulnerability curves to road classes, draws expected annual disrupted length and damage in a Monte Carlo over the damage ratio, the effective width, the unit cost and the rainfall frequency model (3,000 draws), decomposes the variance, compares income groups, fits the burden regressions and maps spatial clusters. |
| topology | Network structure and isolation. mountain_network_isolation.py builds the routable strategic network of each country, finds the single-access links (graph bridges), attaches landslide frequency, and simulates link failure and the urban population isolated. adaptation_frontier.py ranks slope stabilization and bypass options on those links under a budget. extract_corridor_insets.py cuts the three corridors mapped in Fig. 2. |
| future | Climate scaling and hazard overlap. climate_and_cascades.py scales rainfall-triggered frequency by regional extreme-precipitation change under SSP2-4.5 and SSP5-8.5 for 2050 and 2080, holds earthquake-triggered frequency fixed, carries the change through the isolation model, and sums the road length at landslide hazard together with wildfire, heat and drought hazard. |
| validation | Consistency checks. benchmark_and_circularity.py compares the landslide layers with one another, measures the overlap of landslide and flood hazard, adjusts for road-network completeness against GRIP4, refits the country relationships with each continent held out, and tabulates earlier global estimates. |
| supplementary_tables | The tables of the paper. build_all_tables_and_data.py assembles results.json, copies the figure inputs to data/figures/tables, and writes Supplementary Tables 1 to 10 and Supplementary Data 1 to 3. |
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

or `python run_pipeline.py all` for every stage. One script runs on its own with `python run_pipeline.py module <script> [arguments]`, for example `python run_pipeline.py module topology/mountain_network_isolation.py --isos NPL,TJK`. The topology stage reads the full strategic network of every country and is the longest.

The analysis reads its inputs from data/raw, data/interim and data/ancillary and writes its results to data/processed, all inside the repository folder (see Source data for the inputs to place there). The tables stage copies the results the figures read to data/figures/tables. MH7_DIR points the measurement stage to another copy of the tile accumulators, and each script of the topology, future and validation stages takes its input and output folders as arguments (`--help` lists them).

## Figures

The folder figures holds the script behind each figure, Extended Data figure and Extended Data table of the paper, one folder per item, with the figure it draws as PNG (400 dpi) and PDF. Text is set in Arial, or Helvetica where Arial is absent, and a script stops with a message if neither font is installed. The folder data/figures holds the inputs the scripts read, so the figures can be drawn without the source products or the analysis. Run a script from the repository folder without arguments, for example

    python figures/Fig1_dual_trigger_damage/make_fig1_dual_trigger_damage.py

Each script writes the figure to its own folder, or to the folder given by --out, and adds _r1, _r2 and so on to the name so that an existing figure is never overwritten. --data points a script to another copy of the figure inputs, and --pipeline draws the figure from the outputs of run_pipeline.py in data/processed.

Figure 2 is the one exception. Its panels b to d map the strategic network along three corridors, and those road geometries derive from Overture Maps and are not included. topology/extract_corridor_insets.py writes them to data/interim/corridor_insets from the strategic network (see Source data), after which the script of Figure 2 runs as the others do.

| Figure | Content | Script (in figures/) | Inputs (in data/figures/tables) |
|---|---|---|---|
| Figure 1 | Landslide exposure and direct damage on the road network | Fig1_dual_trigger_damage/make_fig1_dual_trigger_damage.py | _exposure/country_exposure.csv, _exposure/class_exposure.csv, _damage/global_mc_shared.npy, _damage/global_mc_indep.npy, results.json |
| Figure 2 | Single-access links and urban isolation | Fig2_topological_isolation/make_fig2_topological_isolation.py | _topology/country_topology_isolation.csv, _topology/global_bottleneck_links_top250.csv, _damage/country_damage.csv, results.json, and data/interim/corridor_insets (not included) |
| Figure 3 | Projected change in landslide rate and overlap with other hazards | Fig3_future_cascades/make_fig3_future_cascades.py | _future/future_country_scenarios.csv, _future/future_ar6_scenarios.csv, results.json |
| Figure 4 | Isolation removed by stabilization and bypass investment | Fig4_adaptation_frontier/make_fig4_adaptation_frontier.py | _topology/adaptation_frontier_curve.csv, _topology/adaptation_by_country.csv, results.json |
| Extended Data Fig. 1 | Landslide rates by tile and latitude | EDFig1_tile_geography/make_edfig1_tile_geography.py | _exposure/tile_landslide.csv |
| Extended Data Fig. 2 | Road vulnerability curves and parameter sensitivity | EDFig2_vulnerability_sensitivity/make_edfig2_vulnerability_sensitivity.py | _damage/nirandjan_landslide_curves.csv, results.json |
| Extended Data Fig. 3 | Exposure and damage burden by income group | EDFig3_burden_equity/make_edfig3_burden_equity.py | _damage/country_damage.csv, _damage/income_tests.csv, _damage/burden_regression.csv |
| Extended Data Fig. 4 | Spatial clusters of landslide intensity and damage burden | EDFig4_spatial_clustering/make_edfig4_spatial_clustering.py | _damage/lisa_countries.csv, results.json |
| Extended Data Fig. 5 | Clustered failures, hazard ratio and detours | EDFig5_extreme_clusters_detours/make_edfig5_extreme_clusters_detours.py | _topology/country_topology_isolation.csv, _validation/flood_detour_ref.csv, results.json |
| Extended Data Fig. 6 | Road at landslide and wildfire hazard together | EDFig6_pyro_geomorphic_corridors/make_edfig6_pyro_geomorphic_corridors.py | _future/cascades_pyro_cryo.csv |
| Extended Data Fig. 7 | Hazard layer agreement, network completeness and held-out validation | EDFig7_validation_completeness/make_edfig7_validation_completeness.py | _validation/model_cross_checks.csv, _validation/spatial_block_cv.csv, results.json |
| Extended Data Fig. 8 | Single-access links that isolate the most people | EDFig8_bottleneck_profiles/make_edfig8_bottleneck_profiles.py | _topology/global_bottleneck_links_top250.csv |
| Extended Data Table 1 | Global summary statistics | EDTable1_global_summary/make_edtable1_global_summary.py | data/supplementary_tables/Table_S1_global_summary.csv |
| Extended Data Table 2 | Sensitivity and validation | EDTable2_robustness/make_edtable2_robustness.py | results.json |

The same list is in figures/figure_scripts.csv. The two Extended Data table scripts also write the table as CSV beside the figure. The maps are drawn in the Robinson projection.

## Figure inputs

| File or folder in data/figures | Contents | Written by |
|---|---|---|
| tables/_exposure/country_exposure.csv, country_class_exposure.csv, class_exposure.csv, income_exposure.csv, ar6_exposure.csv | Road length exposed to rainfall-triggered and earthquake-triggered landslide hazard and length-weighted annual frequency, by country, country and road class, road class, income group and AR6 region | measurement/combine_full_network.py |
| tables/_exposure/tile_landslide.csv, exposure_summary.json | The same quantities in the 246 tiles of 10 by 10 degrees that contain roads, and the global totals | measurement/combine_full_network.py |
| tables/_damage/country_damage.csv, damage_mc_summary.json, global_mc_shared.npy, global_mc_indep.npy | Expected annual disrupted length and damage by country with their intervals, and the 3,000 global draws under shared and independent sampling of the parameters | damage/landslide_damage_mc.py |
| tables/_damage/nirandjan_landslide_curves.csv | The 34 road damage ratios for landslides taken from the vulnerability database of Nirandjan et al.<sup>3</sup> (CC BY 4.0), with the road classes each is assigned to | damage/landslide_damage_mc.py |
| tables/_damage/cost_schedules.csv, variance_decomposition.csv, income_tests.csv, burden_regression.csv, lisa_countries.csv | Damage under three unit-cost schedules, variance shares of the sampled parameters, tests across income groups, the burden regressions, and the local Moran clusters by country | damage/landslide_damage_mc.py |
| tables/_topology/country_topology_isolation.csv, topology_summary.json | By country: strategic network length, single-access links, landslide frequency on and off those links, and expected isolated population and person-days under annual hazard and under event clusters | topology/mountain_network_isolation.py |
| tables/_topology/global_bottleneck_links_top250.csv | The 250 single-access links with the highest expected annual isolated person-days: midpoint, road class, length, failure probability and population isolated (no geometry) | topology/mountain_network_isolation.py |
| tables/_topology/adaptation_frontier_curve.csv, adaptation_by_country.csv, adaptation_summary.json | Isolation removed against budget for stabilization, bypass and both, and the allocation by country | topology/adaptation_frontier.py |
| tables/_future/future_country_scenarios.csv, future_ar6_scenarios.csv, future_summary.json | Landslide frequency and isolation by country and AR6 region under four scenario and horizon pairs | future/climate_and_cascades.py |
| tables/_future/cascades_pyro_cryo.csv | Road length at landslide hazard together with wildfire, heat and drought hazard, by country and severity level | future/climate_and_cascades.py |
| tables/_validation/model_cross_checks.csv, spatial_block_cv.csv, literature_benchmarks.csv, validation_summary.json | Agreement among the landslide layers, overlap with flood hazard, completeness adjustment, held-out fits and earlier global estimates | validation/benchmark_and_circularity.py |
| tables/_validation/flood_detour_ref.csv | Median detour ratio by country under river flooding, from the flood co-exposure study | topology/mountain_network_isolation.py |
| tables/results.json | Every headline value of the paper, assembled from the summaries above | supplementary_tables/build_all_tables_and_data.py |
| naturalearth | Natural Earth 1:10m admin-0 countries, version 5.1.1. The scripts write a base-map cache to data/interim/basemap on the first run. | Natural Earth |

The folder data/ancillary holds the settings and the small country tables the analysis reads: params.yaml (unit costs, discount rates and Monte Carlo settings shared with the flood co-exposure study), income_groups.yaml and country_covariates.csv (World Bank income group, GDP, population and government effectiveness), completeness_by_country.csv (road length in this network against GRIP4, by country) and A0_country_ar6_weights.csv (area share of each country in each AR6 region).

## Supplementary Data

The folder data/supplementary_data holds the Supplementary Data of the paper and data/supplementary_tables holds Supplementary Tables 1 to 10 as CSV, both written by supplementary_tables/build_all_tables_and_data.py from the outputs of the analysis.

| File | Contents |
|---|---|
| Supplementary_Data_1.xlsx | Exposure, damage and covariates for 214 countries, network structure and isolation for the 156 countries with a routed strategic network, the 250 single-access links with the highest expected isolation, and the spatial cluster class of each country. |
| Supplementary_Data_2.xlsx | The adaptation frontier and its allocation by country, the tests across income groups, the burden regressions, the variance decomposition, the consistency checks, the held-out validation and the comparison with earlier global estimates. |
| Supplementary_Data_3.xlsx | Landslide frequency and isolation by country and AR6 region under the four scenarios, hazard overlap by country and severity level, the summary of the 246 tiles, exposure by road class and the road vulnerability curves. |

Each workbook opens on a README sheet that describes its sheets.

## Figure source data

The workbook data/workbook/Source_Data_Figures.xlsx holds the values plotted in the figures and Extended Data figures of the paper, one sheet per figure (Fig1 to Fig4, EDFig1 to EDFig8). Its Contents sheet lists the items and its Inputs sheet lists the files in data/figures/tables each one reads. figures/make_workbook.py writes the workbook from data/figures

    python figures/make_workbook.py

## Source data

The analysis reads the inputs below. None is included. Obtain each from its provider, accept the provider's terms, and place the files at the paths given, relative to the repository folder.

| Product | Used for | Source | Path in the repository |
|---|---|---|---|
| Tile accumulators of the seven-hazard pass: road length by tile, country, road class and hazard class for the 246 tiles that contain roads (b7_, cl7_, mk7_, sh7_ and tot_ Parquet files). They are sums of length and hold no raster and no geometry. | Exposure, damage, hazard overlap and the landslide frequency attached to network links | Archive grfc_tile_accumulators_other.tar.gz in the data deposit of the flood co-exposure study (global-road-flood-coexposure) | data/interim/mh7 |
| Processed results and code of the flood co-exposure study | Country covariates, income groups, AR6 weights, urban centers, network completeness and flood detour ratios | Archives grfc_processed_results.zip and grfc_code.zip in the same deposit | data/raw/flood_coexposure |
| Global Landslide Hazard Map<sup>1</sup>: mean and median annual frequency of rainfall-triggered landslides (1980 to 2018), annual frequency of earthquake-triggered landslides, and the ThinkHazard class, at 30 arcsec | The landslide hazard read at each road sub-segment in the tile pass that wrote the accumulators | World Bank Data Catalog, dataset 0037584 (CC BY-NC 4.0) | none, read in the tile pass |
| Overture Maps transportation segments, release 2026-08-19.0<sup>2</sup>, in five road classes (motorway, trunk, primary, secondary, tertiary) | The road network, and the routable strategic network of motorway, trunk and primary roads (net_*.parquet), which the network stage of the flood co-exposure code builds | https://overturemaps.org (ODbL 1.0) | data/interim/net |
| Physical vulnerability database for critical infrastructure, version 1.1.0<sup>3</sup> | Road damage ratios for landslides | https://doi.org/10.5281/zenodo.13889558 (Table_D2_Hazard_Fragility_and_Vulnerability_Curves_V1.1.0.xlsx, CC BY 4.0) | data/raw/vulnerability |
| GHS Urban Centre Database<sup>4</sup>, as the table of urban centers U1_urban_centers.csv | Urban population and its location on the network | data/processed/_lcu/U1_urban_centers.csv inside grfc_processed_results.zip | data/ancillary/U1_urban_centers.csv (for topology/extract_corridor_insets.py) |
| Tile grid of the JRC global river flood hazard maps (tile_extents.geojson) | Position of each of the 271 tiles of 10 by 10 degrees | Distributed with the JRC flood hazard maps<sup>5</sup> | data/ancillary/tile_extents.geojson |
| GRIP4 global roads<sup>6</sup> | Completeness of the road network by country (the country totals are in data/ancillary/completeness_by_country.csv) | https://doi.org/10.5281/zenodo.6420961 | none, country totals included |
| IPCC AR6 reference regions<sup>7</sup> | Regional aggregation and climate scaling (the country weights are in data/ancillary/A0_country_ar6_weights.csv) | https://github.com/IPCC-WG1/Atlas | none, country weights included |
| Natural Earth 1:10m admin-0 countries | Country outlines of the maps and country centroids | https://www.naturalearthdata.com/downloads/10m-cultural-vectors/10m-admin-0-countries/ | data/figures/naturalearth (included) |

## Environment

environment.yml creates a conda environment with Python 3.12 and the packages the code imports (`conda env create -f environment.yml`), and requirements.txt lists the same packages for pip: numpy, pandas, scipy, matplotlib, geopandas, shapely, pyproj, pyarrow, statsmodels, libpysal, esda, openpyxl and pyyaml.

## Sources

The source products keep the licenses and terms of their providers. The files in data/figures, data/ancillary, data/supplementary_data, data/supplementary_tables and data/workbook are derived from the source products, and none of them holds a hazard raster or a road geometry. The Global Landslide Hazard Map is distributed by the World Bank under CC BY-NC 4.0. Overture Maps transportation data are distributed under ODbL 1.0. The vulnerability database, the GHS Urban Centre Database, GRIP4, the IPCC AR6 reference regions and the World Bank indicators are distributed under CC BY 4.0. Natural Earth is in the public domain.

## References

<sup>1</sup> Arup (2020). *The Global Landslide Hazard Map: Final Project Report*. World Bank Group and Global Facility for Disaster Reduction and Recovery. World Bank Data Catalog, dataset 0037584.

<sup>2</sup> Overture Maps Foundation (2026). *Overture Maps transportation theme*, release 2026-08-19.0. https://overturemaps.org

<sup>3</sup> Nirandjan, S., et al. (2024). Physical vulnerability database for critical infrastructure hazard risk assessments. *Natural Hazards and Earth System Sciences, 24*, 4341–4368. Data: https://doi.org/10.5281/zenodo.13889558

<sup>4</sup> European Commission, Joint Research Centre. *GHS Urban Centre Database*. Global Human Settlement Layer. https://human-settlement.emergency.copernicus.eu

<sup>5</sup> European Commission, Joint Research Centre. *Global river flood hazard maps*. JRC Data Catalogue. https://data.jrc.ec.europa.eu

<sup>6</sup> Meijer, J. R., Huijbregts, M. A. J., Schotten, K. C. G. J., & Schipper, A. M. (2018). Global patterns of current and future road infrastructure. *Environmental Research Letters, 13*, 064006.

<sup>7</sup> Iturbide, M., et al. (2020). An update of IPCC climate reference regions for subcontinental analysis of climate model data: definition and aggregated datasets. *Earth System Science Data, 12*, 2959–2970.

## License

The code and figures are released under the Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International License (see LICENSE). The source data are not covered by this license.
