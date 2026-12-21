"""
Step 9 - Road distance from every home junction to every service junction.

Sources are the junctions linked to at least one residential building,
targets the junctions linked to at least one service building. The distance
is the shortest path along the streets, computed with igraph on an undirected
graph (streets walkable in both directions). These distances are the base of
the potential network. They are computed for every home and every service,
with no rule on the age groups: the model applies that rule when it draws the
services (step 11 and src/awareness/model.py). The article describes the rule
as a filter on the links of the potential network; applying it when drawing
gives the same perceived network.
"""

import igraph as ig
import numpy as np
import pandas as pd

NODES = "data/city_nodes.csv"
EDGES = "data/city_edges.csv"
BUILDINGS = "data/city_buildings.csv"
OUTPUT = "data/city_road_distances.parquet"

BLOCK = 256    # sources computed together, to limit the memory used

nodes = pd.read_csv(NODES)
edges = pd.read_csv(EDGES)
buildings = pd.read_csv(BUILDINGS)

# Undirected graph: igraph numbers the junctions 0, 1, 2, ..., so `index`
# turns an OpenStreetMap junction id into its igraph number. Between two
# junctions joined by parallel streets, the shortest path takes the shorter.
index = pd.Series(np.arange(len(nodes)), index=nodes["osmid"])
graph = ig.Graph(n=len(nodes), directed=False,
                 edges=list(zip(index[edges["u"]].tolist(), index[edges["v"]].tolist())))
graph.es["length"] = edges["length"].tolist()

# Source and target junctions
is_res = buildings["type"] == "residential"
sources = np.sort(buildings.loc[is_res, "junction"].unique())
targets = np.sort(buildings.loc[~is_res, "junction"].unique())
t_idx = index[targets].values

blocks = []
for start in range(0, len(sources), BLOCK):
    src = sources[start:start + BLOCK]
    # one row per source, one column per target
    D = np.array(graph.distances(source=index[src].tolist(), target=t_idx.tolist(),
                                 weights="length"))

    # drop unreachable pairs and a junction paired with itself
    keep = np.isfinite(D) & (src[:, None] != targets[None, :])
    r, c = np.nonzero(keep)
    blocks.append(pd.DataFrame({"u": src[r], "v": targets[c],
                                "tot_distance": np.round(D[r, c], 2).astype("float32")}))

distances = pd.concat(blocks, ignore_index=True)
distances.to_parquet(OUTPUT, index=False)
print(f"𖤝 junction pairs: {len(distances):,} "
      f"({len(sources):,} home junctions x {len(targets):,} service junctions)")
