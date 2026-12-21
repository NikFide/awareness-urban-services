"""
Step 8 - Connect every building to a street junction.

Every distance of the model is measured along the streets, from junction to
junction, so each building needs its junction:
    1. the nearest street is the one with a point of its shape closest to
       the building;
    2. the junction is the closer of the two ends of that street.
Residents and age groups are not needed here: they are added in step 11.
"""

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from shapely import wkt

BUILDINGS = "data/city_buildings.csv"
NODES = "data/city_nodes.csv"
EDGES = "data/city_edges.csv"

buildings = pd.read_csv(BUILDINGS)
nodes = pd.read_csv(NODES)
edges = pd.read_csv(EDGES)

# Over a city, longitude and latitude can be treated as flat coordinates,
# once longitudes are multiplied by cos(latitude) so that a degree has the
# same length in both directions
kx = np.cos(np.radians(buildings["lat"].mean()))
b_xy = np.column_stack([buildings["lon"] * kx, buildings["lat"]])

# 1. nearest street: all the points of all the street shapes, with the row
#    of the street each point belongs to
points, street = [], []
for i, shape in enumerate(edges["geometry"]):
    coords = list(wkt.loads(shape).coords)
    points.extend(coords)
    street.extend([i] * len(coords))
points = np.array(points)
points[:, 0] *= kx
_, nearest = cKDTree(points).query(b_xy)
s = np.array(street)[nearest]

# 2. nearest junction: the closer of the two ends of the street
xy = nodes.set_index("osmid")[["x", "y"]]
u, v = edges["u"].values[s], edges["v"].values[s]


def squared_distance(junctions):
    """Squared flat distance between each building and the given junctions."""
    j = xy.loc[junctions]
    return (j["x"].values * kx - b_xy[:, 0]) ** 2 + (j["y"].values - b_xy[:, 1]) ** 2


buildings["junction"] = np.where(squared_distance(u) <= squared_distance(v), u, v)
buildings.to_csv(BUILDINGS, index=False)
print(f"𖤝 buildings linked: {len(buildings):,} to {buildings['junction'].nunique():,} junctions")
