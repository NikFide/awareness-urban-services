"""
Step 12 - Move the empirical paths onto the buildings of the model.

The check-ins sit on Foursquare venues, the model on OpenStreetMap buildings.
    1. every venue is attached to the nearest building of its own class within
       100 m; venues with no building that close are dropped;
    2. a path survives when both its ends have a building and the potential
       network (step 11, with no rule on the age groups) contains the link
       between them; it then takes the road distance of that link;
    3. unique paths: one per distinct (home building, service building) link.
"""

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

PATHS = "data/paths_expanded.csv"                  # step 4
BUILDINGS = "data/city_potential_buildings.csv"    # step 11
POTENTIAL = "data/city_potential_paths.parquet"    # step 11
OUTPUT = "data/city_empirical_paths.csv"

RADIUS = 100        # metres, the same for every class
R_EARTH = 6371000.0


def to_xyz(lat, lon):
    """
    Points on the Earth as 3-D coordinates in metres. The straight-line
    distance between two such points grows with the distance along the Earth,
    so the nearest point is the same with both.
    """
    lat, lon = np.radians(lat), np.radians(lon)
    return R_EARTH * np.column_stack([np.cos(lat) * np.cos(lon),
                                      np.cos(lat) * np.sin(lon),
                                      np.sin(lat)])


def match(venues, buildings):
    """build_id of the nearest building of the same class within RADIUS (NaN if none)."""
    out = pd.Series(np.nan, index=venues.index)
    chord = 2 * R_EARTH * np.sin(RADIUS / (2 * R_EARTH)) * (1 + 1e-9)
    for cls, v in venues.groupby("category"):
        b = buildings[buildings["type"] == cls]
        if b.empty:
            continue
        tree = cKDTree(to_xyz(b["lat"], b["lon"]))
        _, j = tree.query(to_xyz(v["lat"], v["lon"]), distance_upper_bound=chord)
        found = j < len(b)
        out.loc[v.index[found]] = b["build_id"].values[j[found]]
    return out


paths = pd.read_csv(PATHS, dtype={"home_id": str, "venue_id": str})
buildings = pd.read_csv(BUILDINGS)

# 1. Venues -> buildings (homes are residential venues, the others services)
homes = (paths[["home_id", "home_lat", "home_lon"]].drop_duplicates("home_id")
         .set_axis(["venue_id", "lat", "lon"], axis=1).assign(category="residential"))
services = paths[["venue_id", "lat", "lon", "category"]].drop_duplicates("venue_id")
venues = pd.concat([homes, services], ignore_index=True)
venue_to_building = pd.Series(match(venues, buildings).values, index=venues["venue_id"])

# 2. Paths between buildings, with the road distance of the potential network
paths["source"] = paths["home_id"].map(venue_to_building)
paths["target"] = paths["venue_id"].map(venue_to_building)
potential = pd.read_parquet(POTENTIAL, columns=["source", "target", "length_m"])
expanded = (paths.dropna(subset=["source", "target"])
            .astype({"source": int, "target": int})
            .merge(potential, on=["source", "target"]))

# 3. Unique paths: of the rows that fall on the same link, keep the one with
#    the shortest straight-line distance
unique = (expanded.sort_values("distance_m", kind="mergesort")
          .drop_duplicates(["source", "target", "category"]))

unique[["source", "target", "category", "length_m"]].to_csv(OUTPUT, index=False)
print(f"𖤝 paths kept: {len(expanded):,} expanded, {len(unique):,} unique")
