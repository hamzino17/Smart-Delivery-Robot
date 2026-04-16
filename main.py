"""
main.py
=======

This is the primary entry point for the Smart Delivery Robot simulation.
Running this file directly will execute a single demonstration of the robot
planning a delivery route through a small example city.

What this script does, step by step:
    1. Builds a small demo road network (5 nodes, 5 roads) using the Graph class.
    2. Defines a set of delivery stops the robot must visit.
    3. Simulates a random traffic level using Python's random module.
    4. Runs the BASELINE routing strategy (nearest neighbour by straight-line distance).
    5. Runs the AI routing strategy (nearest neighbour by A* travel time with traffic).
    6. Prints both routes and the traffic level to the terminal.

This file is intentionally kept small and focused on demonstrating the comparison
between the two strategies. For a more detailed statistical evaluation (running
100 trials and comparing averages), see evaluation.py. For a visual diagram of
the routes, see visualise.py. For a realistic London-inspired map, see london_map.py.
"""

import random

from graph import Graph
from routing import route_multistop_baseline, route_multistop_ai


# ---------------------------------------------------------------------------
# City graph builder
# ---------------------------------------------------------------------------

def build_city() -> Graph:
    """
    Constructs a small, five-node example road network for demonstration purposes.

    The network looks like this (roughly):

            C ------- D
           /           \\
         Depot          B
           \\           /
            A ---------

    Each node represents a named location on the map with (x, y) coordinates.
    Each road (edge) connects two nodes and carries a distance (km), a speed
    limit (km/h), and a road-class label (e.g. "residential", "A-road").

    This graph is deliberately small so that the routing results are easy to
    understand and verify by hand. In a real deployment you would replace this
    with a much larger, more detailed city graph (see london_map.py for an
    example with 22 London locations).

    Returns
    -------
    Graph
        A fully constructed Graph object ready to be used by routing functions.
    """
    g = Graph()

    # -----------------------------------------------------------------------
    # Register nodes (locations) with their map coordinates.
    # The coordinates are abstract "map units" — think of them as kilometres
    # from an arbitrary origin. They are used to compute straight-line distances
    # for the A* heuristic and for drawing the map in visualise.py.
    # -----------------------------------------------------------------------
    g.add_node("Depot", 0, 0)   # the starting and ending point for deliveries
    g.add_node("A", 2, 1)       # intermediate junction
    g.add_node("B", 4, 0)       # delivery stop — east side
    g.add_node("C", 1, 3)       # delivery stop — north side
    g.add_node("D", 3, 3)       # delivery stop — north-east

    # -----------------------------------------------------------------------
    # Register roads (edges) between nodes.
    # add_undirected_edge() creates both the A->B and B->A directions, modelling
    # a normal two-way road. Each road has:
    #   - distance_km    : physical length of the road
    #   - base_speed_kmph: normal driving speed (used for travel-time calculation)
    #   - road_class     : descriptive label (does not affect calculations here)
    # -----------------------------------------------------------------------
    g.add_undirected_edge("Depot", "A", 2, 40, "residential")  # quiet side street
    g.add_undirected_edge("A", "B", 2, 50, "A-road")           # faster main road
    g.add_undirected_edge("Depot", "C", 3, 30, "residential")  # slower residential
    g.add_undirected_edge("C", "D", 2, 35, "B-road")           # secondary road
    g.add_undirected_edge("D", "B", 2, 45, "A-road")           # faster road south

    return g


# ---------------------------------------------------------------------------
# Main simulation
# ---------------------------------------------------------------------------

def main() -> None:
    """
    Runs a single delivery simulation and prints the results.

    The function ties together all the components of the project:
    the graph (road network), the routing strategies, and the traffic model.
    It is designed to be easy to read as a walkthrough of the overall system.
    """
    # Step 1: Build the road network.
    # The Graph object holds all nodes (locations) and edges (roads).
    graph = build_city()

    # Step 2: Define the delivery scenario.
    # depot  — where the robot starts and must return to after all deliveries.
    # deliveries — the list of stops that need packages, in no particular order.
    # The routing functions will decide the best order to visit them.
    depot = "Depot"
    deliveries = ["B", "C", "D"]

    # Step 3: Simulate traffic conditions.
    # random.uniform(1.0, 2.0) returns a random floating-point number between
    # 1.0 and 2.0, representing current congestion on the roads.
    #   1.0 = completely free-flowing traffic (driving at the speed limit)
    #   2.0 = heavy congestion (effective speed roughly halved, doubling travel time)
    # Using a random value each run means the two strategies are compared under
    # the same unpredictable conditions, which is more realistic than a fixed value.
    traffic_multiplier = random.uniform(1.0, 2.0)

    # Step 4: Define the edge cost function.
    # Both routing functions need a way to evaluate the cost of travelling along
    # any given road. We define edge_cost as a regular function here (rather than
    # a lambda) to make the code easy to read. It calls graph.travel_time_minutes()
    # to convert road properties + current traffic into travel time in minutes.
    # This same function is passed to A* inside route_multistop_ai().
    def edge_cost(edge):
        return graph.travel_time_minutes(edge, traffic_multiplier)

    # Step 5: Compute both routes.
    # route_multistop_baseline uses only straight-line geometry to order stops.
    # route_multistop_ai uses A* (real road costs + traffic) to order stops.
    # Both functions return a list of node names in visit order, e.g.:
    #   ["Depot", "C", "D", "B", "Depot"]
    baseline_route = route_multistop_baseline(graph, depot, deliveries)
    ai_route = route_multistop_ai(graph, depot, deliveries, edge_cost)

    # Step 6: Display the results.
    # round() is used to show the traffic multiplier to 2 decimal places.
    print("Traffic multiplier used:", round(traffic_multiplier, 2))
    print("Baseline Route:", baseline_route)
    print("AI Route:      ", ai_route)


# ---------------------------------------------------------------------------
# Script guard
# ---------------------------------------------------------------------------

# The if __name__ == "__main__" guard ensures that main() is only called when
# this file is run directly (e.g. `python main.py`). If another module imports
# main.py (e.g. `from main import build_city`), this block is NOT executed,
# which prevents unwanted side effects during imports.
if __name__ == "__main__":
    main()
