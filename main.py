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

    # Add locations (nodes)
    g.add_node("Depot", 0, 0)
    g.add_node("A", 2, 1)
    g.add_node("B", 4, 0)
    g.add_node("C", 1, 3)
    g.add_node("D", 3, 3)

    # Add roads (edges)
    g.add_undirected_edge("Depot", "A", 2, 40, "residential")
    g.add_undirected_edge("A", "B", 2, 50, "A-road")
    g.add_undirected_edge("Depot", "C", 3, 30, "residential")
    g.add_undirected_edge("C", "D", 2, 35, "B-road")
    g.add_undirected_edge("D", "B", 2, 45, "A-road")

    return g


def main() -> None:
    graph = build_city()

    depot = "Depot"
    deliveries = ["B", "C", "D"]

    # Simulate traffic:
    # 1.0 = normal traffic
    # 2.0 = heavy traffic
    traffic_multiplier = random.uniform(1.0, 2.0)

    # Convert an edge into a travel cost (minutes)
    def edge_cost(edge):
        return graph.travel_time_minutes(edge, traffic_multiplier)

    baseline_route = route_multistop_baseline(graph, depot, deliveries)
    ai_route = route_multistop_ai(graph, depot, deliveries, edge_cost)

    print("Traffic multiplier used:", round(traffic_multiplier, 2))
    print("Baseline Route:", baseline_route)
    print("AI Route:", ai_route)


if __name__ == "__main__":
    main()