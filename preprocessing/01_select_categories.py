"""
Step 1 - Keep only the check-ins at venues of the categories under study.

Every Foursquare venue has a detailed category (e.g. "Elementary School").
We map the detailed categories to a few general classes (one residential
class and the service classes) and drop every venue left unmapped.
"""

import pandas as pd

CHECKINS_TXT = "data/dataset_TIST2015_Checkins.txt"
POIS_TXT = "data/dataset_TIST2015_POIs.txt"
OUTPUT = "data/checkins_selected.csv"

# Detailed Foursquare category -> general class.
# The classes are "residential" and the service classes of the model:
# "education", "health", "eldercare", "leisure", "public office", "grocery".
# The lines below are examples taken from the list of the article, one per
# class: choose your own categories, or copy the full list of the
# Supplementary Information of the article.
CATEGORY_MAP = {
    "Home (private)": "residential",
    "Elementary School": "education",
    "Hospital": "health",
    "Non-Profit": "eldercare",
    "Park": "leisure",
    "City Hall": "public office",
    "Grocery Store": "grocery",
}

# The raw files are tab-separated text without a header
checkins = pd.read_csv(CHECKINS_TXT, sep="\t", header=None, usecols=[0, 1],
                       names=["user_id", "venue_id"], dtype=str)
pois = pd.read_csv(POIS_TXT, sep="\t", header=None,
                   names=["venue_id", "lat", "lon", "fsq_category", "country"],
                   dtype={"venue_id": str})

# Map each venue to its general class; unmapped venues get NaN and are dropped
pois["category"] = pois["fsq_category"].map(CATEGORY_MAP)
pois = pois.dropna(subset=["category"])

# Attach coordinates and class to every check-in (inner join: check-ins at
# dropped venues disappear)
selected = checkins.merge(pois[["venue_id", "lat", "lon", "category"]], on="venue_id")

selected.to_csv(OUTPUT, index=False)
print(f"𖤝 check-ins kept: {len(selected):,} of {len(checkins):,}")
