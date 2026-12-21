"""
Step 11 - Build the potential network of the city.

The potential network holds every link a resident could make: from each
residential building to each service building, with the road distance
between them. Two steps:
    1. residents: the people of each population cell (1 km) are shared equally
       among the residential buildings of the cell, and split into three age
       groups in the proportions of the cell;
    2. links: every residential-service pair of buildings, with the road
       distance between their junctions (step 9); pairs closer than 100 m are
       dropped.

The article (Supplementary Note 1) describes the split of the residents of a
building as rounding each age group to the nearest integer. This script, like
the runs of the article, rounds each group down and gives the people left over
to groups chosen at random: the residents of each building are the same, and
each group differs by at most one person.

The potential network holds every pair, whatever the age groups of the home.
The rules on the age groups are applied by the model when it draws the
services (src/awareness/model.py, USERS_OF): only the residents under 15 can
draw a school, only those over 65 an eldercare service, only those 15 or older
a public office. So a home with only residents over 65 keeps its links to the
schools in the potential network, but never draws one. The article describes
this rule as a filter on the links of the potential network: the result is the
same, because a home never draws a service that no resident of the right age
can use. The empirical paths (step 12) are matched on this same network, with
no rule on the age groups, because the age of the users is not known.
"""

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.mask import mask
from rasterio.transform import rowcol

POLYGON = "data/city.geojson"
RASTER = "data/<iso3>_pop_2025_segmented.tif"   # step 10: total, under 15, 15-64, over 65
BUILDINGS = "data/city_buildings.csv"
DISTANCES = "data/city_road_distances.parquet"
BUILDINGS_OUT = "data/city_potential_buildings.csv"
PATHS_OUT = "data/city_potential_paths.parquet"

MIN_DISTANCE = 100    # metres: first edge of the distance bins
AGES = ["residents_u15", "residents_15_64", "residents_o65"]
rng = np.random.default_rng(42)


def share_cell(total, ages, n):
    """
    Shares the `total` people of a cell among `n` buildings, in three age groups.

    Each building gets total // n people; the few left over go one each to
    random buildings. Inside a building, each age group gets its share of the
    cell rounded down, and the people left over go one at a time to a random
    group. Returns an (n, 3) array of residents.
    """
    people = np.full(n, total // n)
    people[rng.choice(n, total - people.sum(), replace=False)] += 1

    groups = np.floor(people[:, None] * np.asarray(ages) / total).astype(int)
    for i in range(n):
        for _ in range(people[i] - groups[i].sum()):
            groups[i, rng.integers(3)] += 1
    return groups


# 1. Residents -----------------------------------------------------------------
buildings = pd.read_csv(BUILDINGS)
is_res = buildings["type"] == "residential"
polygon = gpd.read_file(POLYGON)

with rasterio.open(RASTER) as src:
    # the cells of the raster that fall inside the urban centre (0 outside)
    cells, transform = mask(src, polygon.to_crs(src.crs).geometry, crop=True, filled=False)
    cells = cells.filled(0).astype(int)
    xy = gpd.GeoSeries(gpd.points_from_xy(buildings["lon"], buildings["lat"]),
                       crs=4326).to_crs(src.crs)

# cell (row, column) of every residential building
res = buildings[is_res].copy()
res["row"], res["col"] = rowcol(transform, xy[is_res].x.values, xy[is_res].y.values)

buildings[AGES] = 0
for (r, c), idx in res.groupby(["row", "col"]).groups.items():
    total, ages = cells[0, r, c], cells[1:, r, c]
    if total > 0:
        buildings.loc[idx, AGES] = share_cell(total, ages, len(idx))

# a residential building with nobody in it cannot make links
empty = is_res & (buildings[AGES].sum(axis=1) == 0)
buildings = buildings[~empty]
buildings.to_csv(BUILDINGS_OUT, index=False)

# 2. Links ---------------------------------------------------------------------
is_res = buildings["type"] == "residential"
homes = buildings.loc[is_res, ["build_id", "junction"]]
services = buildings.loc[~is_res, ["build_id", "type", "junction"]]

# every home with every service (for large cities, do it in blocks of homes)
pairs = homes.merge(services, how="cross", suffixes=("_home", "_service"))

# road distance between the two junctions; pairs on the same junction or
# not connected by the streets have no distance and drop out here
distances = pd.read_parquet(DISTANCES)
pairs = pairs.merge(distances, left_on=["junction_home", "junction_service"],
                    right_on=["u", "v"])
pairs = pairs[pairs["tot_distance"] >= MIN_DISTANCE]

paths = pd.DataFrame({"source": pairs["build_id_home"],
                      "target": pairs["build_id_service"],
                      "category": pairs["type"],
                      "length_m": pairs["tot_distance"]})
paths.to_parquet(PATHS_OUT, index=False)

print(f"𖤝 residents: {buildings[AGES].to_numpy().sum():,} "
      f"in {int(is_res.sum()):,} residential buildings")
print(f"𖤝 potential links: {len(paths):,}")
