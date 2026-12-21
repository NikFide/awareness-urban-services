"""
Step 3 - Assign one home to every user of the city.

The home is a residential venue of the user. When the user checked in at
several residential venues, the choice follows four rules in order; each rule
is applied only if the previous one leaves a tie:
    1. the residential venue with the most check-ins of the user;
    2. the one closest to the places the user visits (smallest median distance
       to the user's non-residential venues);
    3. the one shared by the fewest users of the city;
    4. the one with the smallest venue identifier.
Users without a residential check-in, or with residential check-ins only,
get no home and are dropped.
"""

import numpy as np
import pandas as pd

INPUT = "data/checkins_city.csv"
OUTPUT = "data/homes.csv"

MAX_ANCHORS = 50   # non-residential venues used per user in rule 2


def haversine_m(lat1, lon1, lat2, lon2):
    """Great-circle distance in metres."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 2 * 6371008.8 * np.arcsin(np.sqrt(a))


def choose_home(user_rows, popularity, venue_xy):
    """Applies the four rules to the check-ins of one user and returns the home venue."""
    is_res = user_rows["category"] == "residential"

    # Rule 1: most check-ins
    visits = user_rows.loc[is_res, "venue_id"].value_counts()
    candidates = visits.index[visits == visits.max()]
    if len(candidates) == 1:
        return candidates[0]

    # Rule 2: smallest median distance to the user's non-residential venues
    anchors = (user_rows.loc[~is_res]
               .drop_duplicates("venue_id")
               .sort_values("venue_id")
               .head(MAX_ANCHORS))
    median_d = pd.Series({
        v: round(np.median(haversine_m(venue_xy.at[v, "lat"], venue_xy.at[v, "lon"],
                                       anchors["lat"].values, anchors["lon"].values)), 3)
        for v in candidates})
    candidates = median_d.index[median_d == median_d.min()]
    if len(candidates) == 1:
        return candidates[0]

    # Rule 3: fewest users
    pop = popularity.reindex(candidates)
    candidates = pop.index[pop == pop.min()]
    if len(candidates) == 1:
        return candidates[0]

    # Rule 4: smallest venue identifier
    return min(candidates)


checkins = pd.read_csv(INPUT, dtype={"user_id": str, "venue_id": str})
is_res = checkins["category"] == "residential"

# keep users with both residential and non-residential check-ins
users = set(checkins.loc[is_res, "user_id"]) & set(checkins.loc[~is_res, "user_id"])
rows = checkins[checkins["user_id"].isin(users)]
is_res = rows["category"] == "residential"

# number of users per residential venue (rule 3) and venue coordinates (rule 2)
popularity = rows.loc[is_res].groupby("venue_id")["user_id"].nunique()
venue_xy = rows.drop_duplicates("venue_id").set_index("venue_id")[["lat", "lon"]]

homes = rows.groupby("user_id").apply(choose_home, popularity, venue_xy)
homes = homes.rename("home_id").reset_index()
homes[["home_lat", "home_lon"]] = venue_xy.loc[homes["home_id"]].values

homes.to_csv(OUTPUT, index=False)
print(f"𖤝 users with a home: {len(homes):,} of {checkins['user_id'].nunique():,}")
