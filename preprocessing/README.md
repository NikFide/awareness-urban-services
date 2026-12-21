# Data preparation (example code)

These scripts show **how** the raw data (check-ins, OpenStreetMap, population) are turned into the empirical paths and the potential network of a city. They are simplified examples: they do not produce the data in `demo/data/`, and they come with no outputs.

These scripts work on one city, chosen with `CITY_ID` in step 2. The lists of categories (step 1) and of OpenStreetMap tags (step 7) hold only examples: the full lists are in the Supplementary Information of the article. Run the scripts in order:

| Script | What it does |
|---|---|
| `01_select_categories.py` | keeps only the check-ins at venues of the categories under study |
| `02_clip_to_urban_centre.py` | keeps only the check-ins inside the urban center of the city, or within 500 m of it, and saves its polygon |
| `03_assign_home.py` | assigns one home to every user |
| `04_home_service_paths.py` | builds the home-to-service paths, without the users |
| `05_cut_osm_extract.py` | cuts the OpenStreetMap data on the urban center |
| `06_streets.py` | builds the street network |
| `07_buildings.py` | extracts the buildings and gives each one a class (residential or service); services of several classes in the same building, mapped as separate elements, give one point each |
| `08_link_buildings.py` | connects every building to its nearest street junction |
| `09_road_distances.py` | computes the road distance from every home junction to every service junction |
| `10_age_raster.py` | splits the population of each 1 km cell of the country into three age groups |
| `11_potential_network.py` | shares the population among the residential buildings and builds every home-to-service link with its road distance; the rules on the age groups are applied later, by the model |
| `12_empirical_paths.py` | attaches the venues to the buildings and gives each empirical path its road distance |

## Data and tools to download

Put all the data in a folder named `data/` next to the scripts.

**1. Foursquare check-ins (Yang et al., 2015)**
- Page: https://sites.google.com/site/yangdingqi/home/foursquare-dataset
- Dataset: *Global-scale Check-in Dataset with User Social Networks* (TIST2015).
- Files used: `dataset_TIST2015_Checkins.txt` and `dataset_TIST2015_POIs.txt`.
- Reference: Yang, D., Zhang, D., Chen, L. & Qu, B. NationTelescope: monitoring and visualizing large-scale collective behavior in LBSNs. *J. Netw. Comput. Appl.* **55**, 170–180 (2015).
- Read the terms of use on the page before downloading.

**2. GHS Urban Centre Database R2024A (European Commission, JRC)**
- Page: https://human-settlement.emergency.copernicus.eu/ghs_ucdb_2024.php
- File: `GHS_UCDB_GLOBE_R2024A.zip` (about 260 MB). Unzip it and copy the `.gpkg` file into `data/`.
- License: CC BY 4.0.

**3. OpenStreetMap (© OpenStreetMap contributors)**
- Page: https://download.geofabrik.de
- File: the `.osm.pbf` of the region that contains the city (a country or a smaller region).
- License: Open Database License (ODbL).

**4. osmium-tool** (command-line program used in step 5)
- Page: https://osmcode.org/osmium-tool/
- Install it with conda: `conda install -c conda-forge osmium-tool`.

**5. WorldPop population, 2025, 1 km, constrained and UN-adjusted**
- Page: https://hub.worldpop.org/geodata/listing?id=136
- File: the GeoTIFF of the country of the city, e.g. `deu_pop_2025_CN_1km_R2025A_UA_v1.tif`.
- License: CC BY 4.0.

**6. Age shares by country (World Bank, World Development Indicators)**
- Indicators: SP.POP.0014.TO.ZS (0-14), SP.POP.1564.TO.ZS (15-64), SP.POP.65UP.TO.ZS (65+).
- Page: https://data.worldbank.org/indicator/SP.POP.0014.TO.ZS (and the same for the other two).
- License: CC BY 4.0.
