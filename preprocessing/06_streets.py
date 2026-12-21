"""
Step 6 - Build the street network of the city.

The network is a graph: the nodes are the street junctions, the edges are the
street segments between them, each with its length in metres. Two clean-ups:
    1. nodes that only join two pieces of the same street are merged, so that
       every remaining node is a real junction (lengths are summed);
    2. only the largest strongly connected part is kept, so that every junction
       can be reached from every other one.
"""

import networkx as nx
import osmnx as ox
import pyrosm

CITY_PBF = "data/city.osm.pbf"
NODES_OUT = "data/city_nodes.csv"
EDGES_OUT = "data/city_edges.csv"

# Streets open to cars, read from the extract of step 5
osm = pyrosm.OSM(CITY_PBF)
nodes, edges = osm.get_network(network_type="driving", nodes=True)
G = osm.to_graph(nodes, edges, graph_type="networkx")

# 1. merge the nodes that are not junctions
G = ox.simplify_graph(G)

# 2. keep the largest strongly connected part
G = G.subgraph(max(nx.strongly_connected_components(G), key=len)).copy()

# Save junctions (id and coordinates) and segments (ends, length, shape)
nodes, edges = ox.graph_to_gdfs(G)
nodes.reset_index()[["osmid", "x", "y"]].to_csv(NODES_OUT, index=False)
edges.reset_index()[["u", "v", "length", "geometry"]].to_csv(EDGES_OUT, index=False)
print(f"𖤝 junctions: {len(nodes):,}   street segments: {len(edges):,}")
