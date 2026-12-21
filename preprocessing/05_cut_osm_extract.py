"""
Step 5 - Cut the OpenStreetMap data of the city.

OpenStreetMap data come as one large .osm.pbf file per region. From it we cut
the urban centre of the city, with the polygon saved in step 2.

Requires the command-line program osmium-tool.
"""

import subprocess

REGION_PBF = "data/<region>-latest.osm.pbf"     # Geofabrik file of the region of the city
POLYGON = "data/city.geojson"                   # step 2
CITY_PBF = "data/city.osm.pbf"

# "complete_ways" keeps whole every street and building that crosses the
# boundary, so none is cut in half
subprocess.run(["osmium", "extract", "--polygon", POLYGON,
                "--strategy", "complete_ways", "--overwrite",
                "--output", CITY_PBF, REGION_PBF], check=True)
print(f"𖤝 extract written: {CITY_PBF}")
