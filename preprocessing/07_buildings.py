"""
Step 7 - Extract the buildings of the city and give each one a class.

A building or place enters the study when one of its OpenStreetMap tags is in
the list TAG_MAP; the list also gives its class (residential or a service
class). Each OpenStreetMap element becomes one point, its centroid, and only
the points inside the urban center are kept.

An element with tags of several classes takes the first class of TAG_MAP that
it matches. Services of different classes in the same building, mapped as
separate elements, are all kept: they give several points, each with its own
class.
"""

import geopandas as gpd
import pandas as pd
import pyrosm

CITY_PBF = "data/city.osm.pbf"
POLYGON = "data/city.geojson"
OUTPUT = "data/city_buildings.csv"

# OpenStreetMap tag (key, value) -> class, checked in this order.
# The classes are "residential" and the service classes of the model:
# "education", "health", "eldercare", "leisure", "public office", "grocery".
# The lines below are examples taken from the list of the article, at least
# one per class: choose your own tags, or copy the full list of the
# Supplementary Information of the article.
TAG_MAP = [
    ("building", "apartments", "residential"),
    ("building", "house", "residential"),
    ("amenity", "school", "education"),
    ("amenity", "hospital", "health"),
    ("amenity", "social_facility", "eldercare"),
    ("leisure", "park", "leisure"),
    ("office", "government", "public office"),
    ("shop", "supermarket", "grocery"),
]

# pyrosm reads the "building" tags as buildings and the other tags as points
# of interest: one call for each family
osm = pyrosm.OSM(CITY_PBF)
building_values = [v for k, v, _ in TAG_MAP if k == "building"]
poi_filter = {}
for k, v, _ in TAG_MAP:
    if k != "building":
        poi_filter.setdefault(k, []).append(v)

features = pd.concat([osm.get_buildings(custom_filter={"building": building_values}),
                      osm.get_pois(custom_filter=poi_filter)], ignore_index=True)
features = gpd.GeoDataFrame(features, geometry="geometry", crs=4326)

# Class of each element: the first line of TAG_MAP that it matches
features["type"] = None
for key, value, cls in TAG_MAP:
    if key in features:
        match = features["type"].isna() & (features[key] == value)
        features.loc[match, "type"] = cls
features = features.dropna(subset=["type"])

# One point per element: its centroid, computed in meters
centroids = features.to_crs(3857).centroid.to_crs(4326)

# The extract keeps whole the buildings that cross the boundary (step 5):
# drop those whose centroid falls outside the urban center
polygon = gpd.read_file(POLYGON).geometry.iloc[0]
inside = centroids.within(polygon)

buildings = pd.DataFrame({"type": features["type"],
                          "lon": centroids.x,
                          "lat": centroids.y})[inside]
buildings.insert(0, "build_id", range(len(buildings)))
buildings.to_csv(OUTPUT, index=False)
print(f"𖤝 buildings: {len(buildings):,}")
for cls, n in buildings["type"].value_counts().items():
    print(f"܀ {cls}: {n:,}")
