"""
main.py

This is the program entry point (the file you run).

It:
1) Builds a small demo city graph
2) Creates a list of delivery points
3) Simulates traffic using a random multiplier
4) Runs two routing methods:
   - baseline (straight-line nearest)
   - AI (A* + travel time)
5) Prints the results
"""

import random

from graph import Graph
from routing import route_multistop_baseline, route_multistop_ai


def build_city() -> Graph:
    """
    Builds a small example road network.
    You can expand this later with more nodes/roads to make the map more realistic.
    """
    g = Graph()

    # Add locations (nodes) — each has a name and an (x, y) position on the map.
    g.add_node("Depot", 0, 0)
    g.add_node("A", 2, 1)
    g.add_node("B", 4, 0)
    g.add_node("C", 1, 3)
    g.add_node("D", 3, 3)

    # Add roads (edges) — each road connects two nodes with:
    #   distance (km), speed limit (km/h), and road type.
    # add_undirected_edge means the road goes BOTH ways.
    g.add_undirected_edge("Depot", "A", 2, 40, "residential")
    g.add_undirected_edge("A", "B", 2, 50, "A-road")
    g.add_undirected_edge("Depot", "C", 3, 30, "residential")
    g.add_undirected_edge("C", "D", 2, 35, "B-road")
    g.add_undirected_edge("D", "B", 2, 45, "A-road")

    return g


def main() -> None:
    # Step 1: Build the city road network.
    graph = build_city()

    # Step 2: Define where deliveries need to go.
    depot = "Depot"             # the robot starts and ends here
    deliveries = ["B", "C", "D"]  # locations that need packages

    # Step 3: Simulate a random traffic level.
    # random.uniform(1.0, 2.0) gives a random float between 1.0 and 2.0.
    # 1.0 = free-flowing traffic, 2.0 = heavy congestion (roughly doubles travel time).
    traffic_multiplier = random.uniform(1.0, 2.0)

    # Step 4: Define how to calculate the cost of travelling along a road.
    # A lambda is a small one-line function.
    # Here, edge_cost(edge) calls graph.travel_time_minutes() with the
    # current traffic level to get travel time in minutes.
    def edge_cost(edge):
        return graph.travel_time_minutes(edge, traffic_multiplier)

    # Step 5: Compute both routes and print the results.
    # baseline uses straight-line distance to pick the next stop.
    # ai uses A* (real road costs + traffic) to pick the next stop.
    baseline_route = route_multistop_baseline(graph, depot, deliveries)
    ai_route = route_multistop_ai(graph, depot, deliveries, edge_cost)

    print("Traffic multiplier used:", round(traffic_multiplier, 2))
    print("Baseline Route:", baseline_route)
    print("AI Route:", ai_route)


# This block ensures main() only runs when you execute this file directly.
# It won't run if another file imports main.py as a module.
if __name__ == "__main__":
    main()
