"""
Step 4 - Build the home-to-service paths.

A path links the home of a user to a service venue the user checked in at:
one path per service check-in, so repeated visits repeat it. From here on a
path links two venues: the users are not saved.

The length of a path here is the straight-line (great-circle, haversine)
distance between the two venues. Its road distance along the OpenStreetMap
streets is obtained only later, in step 12, after the venues are matched to
the buildings.
"""

import numpy as np
import pandas as pd

CHECKINS = "data/checkins_city.csv"
HOMES = "data/homes.csv"
OUTPUT = "data/paths_expanded.csv"     # used in step 12


def haversine_m(lat1, lon1, lat2, lon2):
    """Great-circle distance in metres."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 2 * 6371008.8 * np.arcsin(np.sqrt(a))


checkins = pd.read_csv(CHECKINS, dtype={"user_id": str, "venue_id": str})
homes = pd.read_csv(HOMES, dtype={"user_id": str, "home_id": str})

# every service check-in of a user with a home
paths = checkins[checkins["category"] != "residential"].merge(homes, on="user_id")
paths["distance_m"] = haversine_m(paths["home_lat"], paths["home_lon"],
                                  paths["lat"], paths["lon"])

paths[["home_id", "home_lat", "home_lon", "venue_id", "lat", "lon",
       "category", "distance_m"]].to_csv(OUTPUT, index=False)
print(f"𖤝 paths: {len(paths):,}")
