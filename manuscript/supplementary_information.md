# Supplementary Information

**Incomplete road maps misdirect adaptation to landslide isolation**

Rakibul Ahasan

This file contains Supplementary Notes 1 to 6, Supplementary Tables 1 to 15, a guide to Supplementary Data 1 and the Supplementary References.

## Supplementary Note 1 | Tests of the hazard layer against landslides dated after its record

The tests use events dated 1 January 2019 or later, after the 1980 to 2018 record behind the hazard map<sup>1</sup>, and the mean rainfall-triggered frequency layer. Each event is assigned to the nearest mid-point of a major-road segment within 1 km, and the frequency of that segment is ranked within the distribution of frequency over the major-road length of the same country. The reported probability is the mean rank of the events, with ties split, and equals 0.5 when events fall on the network without regard to hazard. Intervals are the 2.5th and 97.5th percentiles of 1,000 bootstrap resamples of events.

The probability is 0.717 (0.705 to 0.728) for 1,907 matched events in Italy<sup>2</sup>, 0.760 (0.743 to 0.777) for 779 events in Alaska<sup>3</sup> and 0.604 (0.587 to 0.624) for 655 events in Nepal<sup>4</sup> (Supplementary Table 11). One event per segment gives 0.716, 0.726 and 0.624. Eight inventories of landslides mapped after single storms<sup>5</sup> with at least 30 matched events give 0.54 in South Africa and 0.65 to 0.93 in the other seven countries. Landslides of one storm cluster in a few hazard cells, so the intervals for the storm inventories are narrower than the true uncertainty.

The same records give the number of landslide events a year on major roads, which we compared with the number that the hazard map implies, the sum over major-road segments of frequency, length and capture width (Supplementary Table 12). Recorded events exceed the implied number 5.6-fold in Nepal, 12.8-fold for events flagged for roads and 15.7-fold for all events in Italy, and 133.3-fold in Alaska at the capture width of 70 m. The records include failures smaller than the events of the hazard map, and reporting differs among the three inventories, so the ratios are upper bounds on the shortfall of the modeled frequency.

## Supplementary Note 2 | Published records behind the closure constants

The hazard map<sup>1</sup> counts significant landslides, nominally about 1,000 m<sup>2</sup> or larger and in any case larger than 100 m<sup>2</sup>. The capture width is the number of landslide intersections per kilometer of road divided by the number of landslides per square kilometer. Two Italian rainfall events give 60 m in northeastern Sicily in 2009 (520 intersections on 128 km of road, 67.3 landslides km<sup>-2</sup>), 219 m in Marche in 2013 (681 intersections on 428 km, 7.3 landslides km<sup>-2</sup>) and 70 m for the 218 Marche sites with functional or structural damage<sup>6</sup>. We use 70 m, the estimate from the damage sites (Supplementary Table 13).

Clearance takes about a day in the Swiss record and several days in the record for Nepal. Half of 296 closures in Switzerland ended within a day, 41% lasted between a day and a week and 9% lasted longer<sup>7</sup>. Landslide closures of national highways in Nepal lasted 1.6 days per site in 2022 and 4.2 days per event over 2021 to 2022, with 14.3 days on the worst highway<sup>8</sup>. We apply three days in every country. Engineered slopes in Hong Kong failed 80 to 88% less often than other slopes in 2019<sup>9</sup>, which supports the stabilization effectiveness of 80%. Published costs describe single sites, programs or road construction and give no stabilization cost per kilometer by income group, so the unit costs of treatment remain assumptions. Person-days of isolation are proportional to the capture width and to the closure time on every road map, so the two constants scale the totals and leave the ratios between maps unchanged.

## Supplementary Note 3 | Settlements and destinations

Settlements are delineated on the population grid for 2026<sup>10</sup> with the density rule of the Degree of Urbanisation<sup>11</sup>. Cells of at least 1,500 residents per km<sup>2</sup> that touch at a side or a corner form one settlement, and its population is the sum over its cells. The rule gives 8,594 settlements of at least 50,000 inhabitants, which hold 3.23 billion residents, and the largest holds 42.4 million (Supplementary Table 14). At 300 residents per km<sup>2</sup> the rule gives 8,109 settlements of at least 50,000 inhabitants with 5.52 billion residents. The largest of them holds 981 million, because contiguous rural density joins the cities of the Indo-Gangetic plain into one settlement.

The density of 1,500 residents per km<sup>2</sup> is the main case because it keeps neighboring cities apart, so a resident's destination is a town within reach. The density of 300 is carried as a sensitivity case through every result (Extended Data Table 2). Of the 13,122 centers of an independent urban center database<sup>12</sup>, 7,437 lie inside a settlement of at least 50,000 inhabitants at the higher density and 11,238 at the lower density. A settlement serves as a destination through every node of the road map inside it. Where a road map has no node inside a settlement, the settlement is joined at the node nearest its population-weighted center, within 25 km on the major-road and five-class maps and 5 km on the other two.

## Supplementary Note 4 | Networks built from GRIP4

GRIP4<sup>13</sup> is a harmonized inventory of national and regional road datasets, and it is independent of the user-generated map behind the main road network<sup>14</sup>. We built one network per country from the vector lines of all seven regions, for 220 countries and territories. Lines with existence codes 3 and 4 are left out. Lines are joined where the end of one coincides with a vertex of another, and a loose end is joined to the nearest vertex of another line within 50 m. The surface field is left unused because its codes could not be confirmed against the documentation, so the comparison covers all GRIP4 roads.

GRIP4 edges take the hazard layers, travel speeds, closure constants, population grid and settlements of the main analysis, and residents within 5 km of a GRIP4 road are the origins. In the 184 countries with results on both maps, GRIP4 roads lie within 5 km of 7.38 of the 8.07 billion residents near a road of the main map, and of 581 of 749 million in low-income countries. Among residents near a GRIP4 road, 4.2% have no route to a settlement of at least 50,000 inhabitants before any closure, against 1.2% on the main map, and 6.6% against 1.1% in upper-middle-income countries (Supplementary Table 5). For the budget comparison, a stretch funded on another map removes the isolation of the main-map stretches whose mid-points lie within 500 m plus half the length of the funded stretch of its mid-point (Supplementary Table 7).

## Supplementary Note 5 | The main road map as it stood in January 2018

The earlier map is a subset of the main road network. An edge is kept when its mid-point lies within one cell of a 0.0003-degree grid, about 33 m, of a road in the OpenStreetMap extract of the country for 1 January 2018. Roads in the extract are the ways of every class from motorway to residential, with tracks and service roads. Edges outside the boundary of the extract, 72,373 km in the 24 countries, are kept, so that roads of the widened country margin stay in both maps. The 24 countries are those among the 28 with the most isolation on all mapped roads that have a country extract of workable size for that date, and they hold 8.46 of the 9.58 million person-days on the main map.

The earlier map holds 8.21 of 17.22 million km, 79.7% of the major roads, 63.5% of the secondary and tertiary roads and 34.0% of the local roads (Supplementary Table 6). Road class, geometry, hazard and travel time of every kept edge are those of the main network, so differences in tagging between the two dates do not enter. Roads present in 2018 and removed from the map since then are absent from both maps. The added roads combine roads mapped since 2018 with roads built since then, and the comparison does not separate the two. Residents within 5 km of a road of the earlier map are the origins, 4.55 of the 4.72 billion near a road of the main map in these countries. Of them, 4.8% have no route to a settlement of at least 50,000 inhabitants before any closure.

## Supplementary Note 6 | Random removal of mapped roads

The test removes a random 10, 25 or 50% of the secondary, tertiary and local edges of the main map, with major roads kept, in the 37 countries that hold 95% of isolation on all mapped roads. Each share is drawn three times. Residents are attached again to the nearest node of the thinned map within 5 km, and the search for single points of failure is repeated for destinations of at least 50,000 inhabitants.

Isolation rises to 1.58 times the full-map value at 10% removed and falls to 0.56 times at 50% removed, and the three draws agree within 7% of their mean in every case for the world (Supplementary Table 9). Two effects act in opposite directions. Removed edges take away alternative routes, which adds isolating stretches. They also cut residents off from every settlement before any closure, and those residents leave the count, 10.0% of them at 10% removed and 42.9% at 50% removed. Random removal takes edges without regard to location and fragments a network more than gaps in mapping that cluster in remote districts, so the test gives the direction of each effect and an upper range for its size.

## Supplementary Tables

**Supplementary Table 1 | Isolation by size of the smallest destination.** Million person-days a year on four road maps. Total disconnection and closures of minor roads (secondary, tertiary and local) are counted on all mapped roads, and secondary access is a share of the major-road estimate.

| Smallest destination | Major roads | Five classes | Not tagged unpaved | All roads | Total disconnection | Secondary access (%) | Minor-road closures |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 5,000 | 10.67 | 9.76 | 7.20 | 6.93 | 1.32 | 87.6 | 5.60 |
| 25,000 | 19.31 | 14.52 | 10.70 | 9.43 | 2.65 | 86.3 | 6.77 |
| 50,000 | 23.19 | 15.92 | 11.54 | 9.58 | 2.85 | 87.7 | 6.72 |
| 500,000 | 61.30 | 26.42 | 22.27 | 11.40 | 5.06 | 91.7 | 6.33 |

**Supplementary Table 2 | Agreement of country totals on three road maps with all mapped roads.** Countries with isolation on either map.

| Smallest destination | Road map | Countries | Spearman coefficient | Leading 20 shared | Over twice all roads | Under half all roads |
| --- | --- | --- | --- | --- | --- | --- |
| 5,000 | Major roads | 202 | 0.86 | 15 | 67 | 66 |
| 5,000 | Five road classes | 202 | 0.98 | 19 | 41 | 16 |
| 5,000 | Roads not tagged unpaved | 201 | 0.97 | 19 | 45 | 17 |
| 25,000 | Major roads | 200 | 0.85 | 16 | 98 | 40 |
| 25,000 | Five road classes | 201 | 0.98 | 18 | 52 | 14 |
| 25,000 | Roads not tagged unpaved | 199 | 0.96 | 18 | 59 | 16 |
| 50,000 | Major roads | 200 | 0.84 | 14 | 104 | 33 |
| 50,000 | Five road classes | 201 | 0.97 | 17 | 53 | 15 |
| 50,000 | Roads not tagged unpaved | 199 | 0.95 | 16 | 62 | 13 |
| 500,000 | Major roads | 200 | 0.88 | 14 | 126 | 27 |
| 500,000 | Five road classes | 201 | 0.97 | 18 | 62 | 13 |
| 500,000 | Roads not tagged unpaved | 199 | 0.94 | 16 | 70 | 6 |

**Supplementary Table 3 | Leading stretches on three road maps against all mapped roads.** Stretches ranked by person-days, for destinations of at least 50,000 inhabitants.

| Road map | Stretches with at least 0.1 person-days | Leading stretches | Shared with all roads | Share of the map's isolation (%) | Share of all-roads isolation (%) | All-roads share on its own leading stretches (%) |
| --- | --- | --- | --- | --- | --- | --- |
| Major roads | 187,852 | 100 | 9 | 16.1 | 4.3 | 19.6 |
| Major roads | 187,852 | 1,000 | 123 | 46.2 | 12.4 | 41.0 |
| Major roads | 187,852 | 10,000 | 1,213 | 86.2 | 22.5 | 69.3 |
| Five road classes | 556,740 | 100 | 40 | 17.6 | 14.2 | 19.6 |
| Five road classes | 556,740 | 1,000 | 456 | 41.0 | 31.0 | 41.0 |
| Five road classes | 556,740 | 10,000 | 4,410 | 73.7 | 53.3 | 69.3 |
| Roads not tagged unpaved | 899,154 | 100 | 36 | 15.8 | 7.8 | 19.6 |
| Roads not tagged unpaved | 899,154 | 1,000 | 381 | 38.0 | 19.6 | 41.0 |
| Roads not tagged unpaved | 899,154 | 10,000 | 4,645 | 69.6 | 39.7 | 69.3 |

**Supplementary Table 4 | Isolation removed by budget and ranking map.** Stretches are funded in order of person-days removed per dollar on the ranking map, and removal is counted on all mapped roads. Destinations of at least 50,000 inhabitants.

| Ranked on | Budget (USD billion) | Stretches funded | Removed on all roads (million person-days) | Cost of isolation (million person-days) | Cost of isolation (% of removable) | Spending on stretches under 0.1 person-days on all roads (%) |
| --- | --- | --- | --- | --- | --- | --- |
| All mapped roads | 0.1 | 25 | 0.37 | 0.00 | 0.0 | 0.0 |
| All mapped roads | 0.25 | 105 | 0.90 | 0.00 | 0.0 | 0.0 |
| All mapped roads | 0.5 | 319 | 1.36 | 0.00 | 0.0 | 0.0 |
| All mapped roads | 1 | 804 | 1.99 | 0.00 | 0.0 | 0.0 |
| All mapped roads | 2 | 1,677 | 2.70 | 0.00 | 0.0 | 0.0 |
| All mapped roads | 5 | 4,221 | 3.78 | 0.00 | 0.0 | 0.0 |
| All mapped roads | 10 | 9,106 | 4.59 | 0.00 | 0.0 | 0.0 |
| Five road classes | 0.1 | 42 | 0.22 | 0.15 | 41.3 | 56.4 |
| Five road classes | 0.25 | 161 | 0.34 | 0.55 | 61.8 | 69.1 |
| Five road classes | 0.5 | 303 | 0.75 | 0.61 | 45.1 | 57.5 |
| Five road classes | 1 | 840 | 1.23 | 0.76 | 38.2 | 54.1 |
| Five road classes | 2 | 1,952 | 1.84 | 0.87 | 32.0 | 54.4 |
| Five road classes | 5 | 5,459 | 2.78 | 1.00 | 26.4 | 51.5 |
| Five road classes | 10 | 11,594 | 3.52 | 1.07 | 23.3 | 50.1 |
| Roads not tagged unpaved | 0.1 | 43 | 0.05 | 0.32 | 85.6 | 88.2 |
| Roads not tagged unpaved | 0.25 | 124 | 0.34 | 0.56 | 62.5 | 64.7 |
| Roads not tagged unpaved | 0.5 | 345 | 0.59 | 0.77 | 56.7 | 58.3 |
| Roads not tagged unpaved | 1 | 761 | 0.91 | 1.07 | 54.0 | 58.0 |
| Roads not tagged unpaved | 2 | 1,703 | 1.23 | 1.47 | 54.3 | 61.8 |
| Roads not tagged unpaved | 5 | 4,460 | 1.86 | 1.92 | 50.8 | 61.0 |
| Roads not tagged unpaved | 10 | 9,347 | 2.44 | 2.15 | 46.8 | 58.5 |
| Major roads | 0.1 | 124 | 0.00 | 0.37 | 100.0 | 100.0 |
| Major roads | 0.25 | 304 | 0.00 | 0.89 | 99.6 | 99.7 |
| Major roads | 0.5 | 646 | 0.09 | 1.27 | 93.0 | 96.3 |
| Major roads | 1 | 1,244 | 0.30 | 1.68 | 84.8 | 92.3 |
| Major roads | 2 | 2,302 | 0.53 | 2.18 | 80.5 | 90.4 |
| Major roads | 5 | 6,025 | 1.01 | 2.77 | 73.3 | 87.4 |
| Major roads | 10 | 12,477 | 1.50 | 3.09 | 67.2 | 82.3 |
| Major roads, ranked on all roads | 0.1 | 67 | 0.37 | 0.01 | 1.7 | 0.0 |
| Major roads, ranked on all roads | 0.25 | 199 | 0.66 | 0.24 | 26.4 | 0.0 |
| Major roads, ranked on all roads | 0.5 | 435 | 1.00 | 0.36 | 26.6 | 0.0 |
| Major roads, ranked on all roads | 1 | 861 | 1.39 | 0.60 | 30.2 | 0.0 |
| Major roads, ranked on all roads | 2 | 1,505 | 1.79 | 0.91 | 33.8 | 0.0 |
| Major roads, ranked on all roads | 5 | 3,917 | 2.15 | 1.63 | 43.2 | 0.0 |
| Major roads, ranked on all roads | 10 | 8,423 | 2.26 | 2.33 | 50.8 | 0.0 |

**Supplementary Table 5 | Isolation on GRIP4 and on the main road map.** Countries with results on both maps, for destinations of at least 50,000 inhabitants. Isolation is in million person-days a year.

| Measure | World | High income | Upper middle income | Lower middle income | Low income |
| --- | --- | --- | --- | --- | --- |
| Countries | 184 | 57 | 47 | 42 | 24 |
| Road length on the main map (million km) | 52.43 | 20.32 | 18.69 | 9.93 | 3.31 |
| Road length on GRIP4 (million km) | 19.92 | 8.35 | 7.36 | 2.90 | 1.17 |
| GRIP4 length outside the largest connected part (%) | 9.9 | 7.6 | 12.7 | 10.4 | 7.8 |
| Isolation on the main map | 9.39 | 0.43 | 2.67 | 4.50 | 1.75 |
| Isolation on GRIP4 | 19.31 | 0.72 | 11.87 | 5.58 | 1.07 |
| Isolation on GRIP4 relative to the main map | 2.06 | 1.66 | 4.44 | 1.24 | 0.61 |
| Spearman coefficient of country totals | 0.91 | 0.94 | 0.89 | 0.89 | 0.90 |
| Countries with GRIP4 over twice the main map | 89 | 25 | 26 | 23 | 8 |
| Countries with GRIP4 under half the main map | 19 | 3 | 2 | 6 | 6 |

**Supplementary Table 6 | Road length and isolation on the main road map as it stood in January 2018.** Shares of today's road length present on the 2018 map, and isolation for destinations of at least 50,000 inhabitants.

| Country | Road length today (thousand km) | On the 2018 map (%) | Major roads (%) | Secondary and tertiary (%) | Local roads (%) | Isolation today (thousand person-days) | Isolation on the 2018 map | 2018 map over today |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| India | 3,866 | 39 | 87 | 61 | 24 | 1,781 | 3,605 | 2.02 |
| Madagascar | 140 | 40 | 99 | 86 | 30 | 1,078 | 753 | 0.70 |
| Philippines | 336 | 65 | 94 | 79 | 57 | 903 | 1,820 | 2.02 |
| Nepal | 137 | 73 | 96 | 89 | 68 | 794 | 1,663 | 2.09 |
| Indonesia | 1,161 | 40 | 82 | 62 | 33 | 544 | 1,518 | 2.79 |
| Myanmar | 349 | 38 | 92 | 59 | 29 | 497 | 623 | 1.25 |
| Papua New Guinea | 50 | 43 | 97 | 62 | 27 | 494 | 246 | 0.50 |
| China | 5,070 | 47 | 73 | 54 | 24 | 449 | 4,080 | 9.09 |
| Bangladesh | 243 | 40 | 96 | 77 | 32 | 303 | 457 | 1.51 |
| Tajikistan | 51 | 60 | 95 | 86 | 49 | 202 | 346 | 1.72 |
| Ethiopia | 285 | 54 | 93 | 65 | 47 | 190 | 441 | 2.32 |
| Afghanistan | 212 | 32 | 92 | 28 | 32 | 148 | 656 | 4.44 |
| Peru | 366 | 52 | 94 | 65 | 37 | 129 | 596 | 4.62 |
| Vietnam | 596 | 32 | 71 | 61 | 21 | 123 | 454 | 3.69 |
| Yemen | 77 | 56 | 99 | 82 | 41 | 119 | 151 | 1.27 |
| Mexico | 1,337 | 56 | 97 | 84 | 45 | 114 | 588 | 5.14 |
| Pakistan | 556 | 35 | 89 | 55 | 22 | 110 | 301 | 2.75 |
| Malaysia | 234 | 60 | 94 | 85 | 49 | 81 | 83 | 1.02 |
| Colombia | 301 | 61 | 94 | 89 | 52 | 80 | 266 | 3.33 |
| Kyrgyzstan | 56 | 80 | 90 | 90 | 76 | 78 | 842 | 10.80 |
| Turkey | 767 | 74 | 89 | 90 | 59 | 74 | 170 | 2.30 |
| Liberia | 26 | 83 | 99 | 95 | 78 | 63 | 135 | 2.15 |
| Democratic Republic of the Congo | 329 | 64 | 91 | 81 | 56 | 52 | 141 | 2.68 |
| Thailand | 674 | 68 | 96 | 97 | 59 | 50 | 52 | 1.03 |

**Supplementary Table 7 | Isolation removed on the main road map when stretches are ranked on GRIP4.** Destinations of at least 50,000 inhabitants in the 184 countries with results on both maps.

| Budget (USD billion) | GRIP4 stretches funded | Median length funded (km) | Removed, ranked on the main map (million person-days) | Removed, ranked on GRIP4 (million person-days) | Cost of isolation (% of removable) |
| --- | --- | --- | --- | --- | --- |
| 0.1 | 18 | 4.8 | 0.37 | 0.001 | 99.7 |
| 0.25 | 39 | 4.3 | 0.90 | 0.007 | 99.3 |
| 0.5 | 104 | 3.5 | 1.37 | 0.018 | 98.7 |
| 1 | 201 | 3.4 | 1.98 | 0.068 | 96.6 |
| 2 | 397 | 3.5 | 2.70 | 0.222 | 91.8 |
| 5 | 911 | 4.0 | 3.76 | 0.770 | 79.5 |
| 10 | 1,984 | 4.1 | 4.56 | 1.235 | 72.9 |

**Supplementary Table 8 | Isolation removed on the main road map when stretches are ranked on the map of January 2018.** Destinations of at least 50,000 inhabitants in the 24 countries.

| Budget (USD billion) | Stretches funded on the 2018 map | Removed, ranked on the main map (million person-days) | Removed, ranked on the 2018 map (million person-days) | Cost of isolation (% of removable) |
| --- | --- | --- | --- | --- |
| 0.1 | 97 | 0.37 | 0.006 | 98.3 |
| 0.25 | 202 | 0.89 | 0.051 | 94.3 |
| 0.5 | 334 | 1.36 | 0.319 | 76.5 |
| 1 | 633 | 1.97 | 0.418 | 78.8 |
| 2 | 1,531 | 2.67 | 0.812 | 69.5 |
| 5 | 4,408 | 3.68 | 1.382 | 62.4 |
| 10 | 9,365 | 4.40 | 1.951 | 55.7 |

**Supplementary Table 9 | Isolation after random removal of secondary, tertiary and local edges.** Million person-days a year in the 37 countries that hold 95% of isolation, for destinations of at least 50,000 inhabitants.

| Scope | Countries | Edges removed (%) | Full map | Thinned map, mean | Range of three draws | Thinned over full | Residents without any route (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| World | 37 | 10 | 9.11 | 14.36 | 13.85 to 14.77 | 1.58 | 10.0 |
| World | 37 | 25 | 9.11 | 9.12 | 8.77 to 9.70 | 1.00 | 28.7 |
| World | 37 | 50 | 9.11 | 5.13 | 5.02 to 5.23 | 0.56 | 42.9 |
| High income | 4 | 10 | 0.30 | 0.25 | 0.23 to 0.26 | 0.81 | 18.7 |
| High income | 4 | 25 | 0.30 | 0.16 | 0.16 to 0.17 | 0.52 | 40.6 |
| High income | 4 | 50 | 0.30 | 0.09 | 0.08 to 0.09 | 0.29 | 51.8 |
| Upper middle income | 13 | 10 | 2.66 | 4.95 | 4.79 to 5.06 | 1.86 | 6.7 |
| Upper middle income | 13 | 25 | 2.66 | 2.73 | 2.60 to 2.82 | 1.03 | 20.2 |
| Upper middle income | 13 | 50 | 2.66 | 1.44 | 1.40 to 1.48 | 0.54 | 35.3 |
| Lower middle income | 12 | 10 | 4.43 | 7.65 | 7.06 to 8.49 | 1.73 | 9.1 |
| Lower middle income | 12 | 25 | 4.43 | 5.57 | 5.27 to 6.12 | 1.26 | 32.5 |
| Lower middle income | 12 | 50 | 4.43 | 3.28 | 3.19 to 3.41 | 0.74 | 46.7 |
| Low income | 7 | 10 | 1.68 | 1.46 | 1.20 to 1.76 | 0.87 | 22.9 |
| Low income | 7 | 25 | 1.68 | 0.63 | 0.62 to 0.65 | 0.38 | 46.4 |
| Low income | 7 | 50 | 1.68 | 0.31 | 0.28 to 0.32 | 0.18 | 58.2 |

**Supplementary Table 10 | Models of isolation across one-degree cells.** Coefficients per standard deviation with 95% intervals, with standard errors clustered by country, for 11,847 cells in 176 countries, 4,986 of them with isolation. The pseudo *R*<sup>2</sup> of the logistic model is 0.70, the *R*<sup>2</sup> of the linear model is 0.65 and the random forest explains 0.79 of the variance in held-out countries.

| Predictor | Any isolation (logistic coefficient) | Isolation where present (linear coefficient) | Loss of explained variance when shuffled |
| --- | --- | --- | --- |
| Expected closures per 100 km of road (log) | 4.07 (3.84 to 4.31) | 0.64 (0.56 to 0.72) | 1.218 |
| Share of road length with no other mapped route | 0.84 (0.69 to 1.00) | 0.54 (0.50 to 0.58) | 0.275 |
| Road length per resident (log) | 0.03 (−0.24 to 0.30) | −0.12 (−0.25 to 0.01) | 0.003 |
| Share of major roads | 0.06 (−0.04 to 0.16) | 0.06 (0.02 to 0.10) | 0.004 |
| Share tagged unpaved | −0.13 (−0.27 to 0.01) | 0.01 (−0.03 to 0.05) | 0.000 |
| Residents of the cell (log) | −0.05 (−0.36 to 0.27) | −0.26 (−0.41 to −0.11) | 0.004 |
| Income per person (log) | −0.27 (−0.49 to −0.06) | −0.09 (−0.26 to 0.08) | 0.012 |
| Government effectiveness | −0.25 (−0.48 to −0.02) | −0.09 (−0.23 to 0.05) | 0.004 |

**Supplementary Table 11 | Road test of the hazard layer against landslides dated 2019 or later.** Events matched to a major-road segment mid-point within 1 km. The probability is that an event segment outranks a random kilometer of the national major-road network, with the 95% bootstrap interval. Inventories with fewer than 30 matched events are left out.

| Inventory, country and subset | Events | Matched | Midpoints | Events at nonzero frequency (%) | Network at nonzero frequency (%) | Probability | One event per midpoint |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FraneItalia, Italy, all events | 4,426 | 1,907 | 1,831 | 67.5 | 28.0 | 0.717 (0.705 to 0.728) | 0.716 |
| FraneItalia, Italy, flagged for roads | 3,508 | 1,552 | 1,498 | 68.5 | 28.0 | 0.721 (0.708 to 0.733) | 0.722 |
| FraneItalia, Italy, other events | 918 | 355 | 344 | 63.4 | 28.0 | 0.698 (0.670 to 0.725) | 0.693 |
| FraneItalia, Italy, rainfall trigger | 2,626 | 1,133 | 1,113 | 68.8 | 28.0 | 0.721 (0.705 to 0.736) | 0.719 |
| COOLR, Philippines, all events | 3,419 | 49 | 42 | 100.0 | 43.4 | 0.918 (0.901 to 0.929) | 0.916 |
| COOLR, Vietnam, all events | 1,950 | 257 | 155 | 100.0 | 36.1 | 0.850 (0.847 to 0.853) | 0.849 |
| COOLR, Malawi, all events | 1,701 | 30 | 25 | 63.3 | 6.7 | 0.789 (0.704 to 0.874) | 0.772 |
| COOLR, South Africa, all events | 932 | 125 | 101 | 11.2 | 3.2 | 0.540 (0.516 to 0.569) | 0.524 |
| COOLR, Brazil, all events | 500 | 229 | 159 | 38.9 | 8.9 | 0.651 (0.618 to 0.682) | 0.683 |
| COOLR, China, all events | 361 | 48 | 21 | 93.8 | 21.3 | 0.848 (0.811 to 0.876) | 0.801 |
| COOLR, India, all events | 176 | 92 | 47 | 100.0 | 15.6 | 0.931 (0.928 to 0.934) | 0.934 |
| COOLR, Rwanda, all events | 156 | 99 | 65 | 85.9 | 50.0 | 0.734 (0.686 to 0.780) | 0.788 |
| BIPAD, Nepal, all events | 5,501 | 655 | 216 | 89.6 | 61.6 | 0.604 (0.587 to 0.624) | 0.624 |
| Alaska tracker, United States (Alaska), event types 0, 1 and 2 | 1,185 | 779 | 250 | 70.2 | 20.5 | 0.760 (0.743 to 0.777) | 0.726 |

**Supplementary Table 12 | Recorded landslide events on major roads against the number implied by the hazard map.** Events dated 2019 or later within 1 km of a major-road segment mid-point. Ratios divide recorded by implied events a year at capture widths of 30, 70 and 220 m.

| Inventory, country and subset | Years | Events on the network | Events per year | Implied events per year | Ratio at 30 m | Ratio at 70 m | Ratio at 220 m |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FraneItalia, Italy, all events | 6.0 | 1,907 | 317.9 | 20.2 | 36.7 | 15.7 | 5.0 |
| FraneItalia, Italy, flagged for roads | 6.0 | 1,552 | 258.7 | 20.2 | 29.9 | 12.8 | 4.1 |
| BIPAD, Nepal, all events | 7.9 | 655 | 82.5 | 14.7 | 13.1 | 5.6 | 1.8 |
| Alaska tracker, United States (Alaska), event types 0, 1 and 2 | 4.0 | 779 | 195.3 | 1.5 | 311.0 | 133.3 | 42.4 |

**Supplementary Table 13 | Published records behind the closure constants.**

| Constant | Published values | Value used |
| --- | --- | --- |
| Capture width | Implied widths of 60, 70 and 219 m in two Italian rainfall events<sup>6</sup> | 70 m |
| Closure time | Half of 296 closures in Switzerland ended within a day<sup>7</sup>, and closures of national highways in Nepal lasted 1.6 days per site and 4.2 days per event<sup>8</sup> | 3 days in every country |
| Stabilization effectiveness | Engineered slopes in Hong Kong failed 80 to 88% less often than other slopes in 2019<sup>9</sup> | 80% |
| Treatment unit cost | No published stabilization cost per kilometer by income group | Assumed (Methods) |

**Supplementary Table 14 | Settlements delineated on the population grid for 2026 at two densities.** Number of settlements by smallest population.

| Density (residents per km<sup>2</sup>) | At least 5,000 | At least 25,000 | At least 50,000 | At least 500,000 | Residents in settlements of at least 50,000 (million) | Largest settlement (million) | Database centers inside a settlement of at least 50,000 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1,500 | 64,722 | 15,796 | 8,594 | 943 | 3,234 | 42.4 | 7,437 |
| 300 | 66,151 | 14,850 | 8,109 | 1,034 | 5,517 | 981.3 | 11,238 |

**Supplementary Table 15 | Search for single points of failure against direct removal of stretches.** Residents cut off from every settlement of at least 50,000 inhabitants, summed over the stretches removed one at a time on all mapped roads, and the attachment of sampled population cells.

| Measure | Tajikistan | Nepal | Madagascar |
| --- | --- | --- | --- |
| Stretches removed one at a time | 399 | 400 | 400 |
| Residents cut off, by the search | 8,398,803 | 15,192,678 | 20,631,161 |
| Residents cut off, by direct removal | 8,398,803 | 15,192,678 | 20,631,161 |
| Largest gap for one stretch (residents) | 0.0 | 0.0 | 0.0 |
| Largest gap between two runs (person-days) | 0.0 | 0.0 | 0.0 |
| Population cells sampled | 2,000 | 2,000 | 2,000 |
| Cells within 5 km of the network as run (%) | 95.50 | 93.05 | 75.25 |
| Cells within 5 km of the nearest node (%) | 94.85 | 93.05 | 73.80 |
| Cells where the two rules differ | 13 | 2 | 33 |

## Supplementary Data

Supplementary Data 1 holds the country table: person-days of isolation a year, residents isolated at least once a year and residents with a route to a destination, on the four road maps and for the four destination sizes, with the income group of each country.

## Supplementary References

1. Arup. *The Global Landslide Hazard Map: Final Project Report* (World Bank Group & GFDRR, 2020).
2. *FraneItalia catalog of Italian landslides*, version 2 (Zenodo); https://doi.org/10.5281/zenodo.15144334
3. Alaska Department of Transportation and Public Facilities. *Geo Event Tracker* (accessed December 2026).
4. Government of Nepal. *BIPAD Portal*, landslide incidents (accessed December 2026); https://bipadportal.gov.np
5. Vershel et al. *NASA COOLR landslide event inventories, 2019 to 2023* (Figshare, 2025); https://doi.org/10.6084/m9.figshare.26972467
6. Donnini, M. et al. Impact of event landslides on road networks: a statistical analysis of two Italian case studies. *Landslides* **14**, 1521–1535 (2017).
7. Voumard, J., Derron, M.-H. & Jaboyedoff, M. Natural hazard events affecting transportation networks in Switzerland from 2012 to 2016. *Natural Hazards and Earth System Sciences* **18**, 2093–2109 (2018).
8. Japan International Cooperation Agency & Nippon Koei. *Data Collection Survey on Road Disaster Prevention in Nepal: Final Report* (JICA, 2024).
9. Geotechnical Engineering Office. *Review of Landslides in 2019* (GEO Report No. 350, Civil Engineering and Development Department, Hong Kong, 2022).
10. Lebakula, V. et al. LandScan Global 30 arcsecond annual global gridded population datasets from 2000 to 2022. *Scientific Data* **12**, 495 (2025).
11. Dijkstra, L. et al. Applying the Degree of Urbanisation to the globe: a new harmonised definition reveals a different picture of global urbanisation. *Journal of Urban Economics* **125**, 103312 (2021).
12. Melchiorri, M. et al. The multi-temporal and multi-dimensional global urban centre database to delineate and analyse world cities. *Scientific Data* **11**, 82 (2024).
13. Meijer, J. R., Huijbregts, M. A. J., Schotten, K. C. G. J. & Schipper, A. M. Global patterns of current and future road infrastructure. *Environmental Research Letters* **13**, 064006 (2018).
14. Barrington-Leigh, C. & Millard-Ball, A. The world's user-generated road map is more than 80% complete. *PLOS ONE* **12**, e0180698 (2017).
