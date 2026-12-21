"""
Step 2 - Keep only the check-ins inside the urban centre of the city.

The city is an urban centre of the GHS Urban Centre Database, defined in the
same way everywhere in the world. Check-ins outside the centre are dropped,
except those within 500 m of its boundary.
The polygon of the centre is saved: steps 5, 7 and 11 use it again, so that
check-ins, streets, buildings and population cover the same area.
"""

import geopandas as gpd
import pandas as pd

CITY_ID = 0                                   # ID_UC_G0 of the urban centre
INPUT = "data/checkins_selected.csv"
UCDB = "data/GHS_UCDB_GLOBE_R2024A.gpkg"
OUTPUT = "data/checkins_city.csv"
POLYGON = "data/city.geojson"

# A point just outside the boundary is kept if it is closer than this
# distance, to allow for positional errors of the check-ins and of the boundary
SNAP_M = 500

# Polygon of the urban centre (field name of release R2024A)
centres = gpd.read_file(UCDB, columns=["ID_UC_G0"])
centre = centres[centres["ID_UC_G0"] == CITY_ID].copy()

# The outlines follow a 1 km grid and can cross themselves at narrow points:
# buffer(0) rebuilds a valid polygon without moving it
centre["geometry"] = centre.buffer(0)
centre.to_crs(4326)[["geometry"]].to_file(POLYGON, driver="GeoJSON")

# Check-ins as points, in the coordinate system of the polygon (metres)
checkins = pd.read_csv(INPUT, dtype={"user_id": str, "venue_id": str})
points = gpd.GeoSeries(gpd.points_from_xy(checkins["lon"], checkins["lat"]),
                       crs="EPSG:4326").to_crs(centre.crs)

# inside the centre, or outside but closer than SNAP_M
keep = points.distance(centre.geometry.iloc[0]) <= SNAP_M
city = checkins[keep.values]

city.to_csv(OUTPUT, index=False)
print(f"𖤝 check-ins in the urban centre: {len(city):,} of {len(checkins):,}")
