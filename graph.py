"""
graph.py

This file defines the road network (graph) used by the Smart Delivery Robot.

- A "node" is a location (e.g., Depot, delivery points).
- An "edge" is a road from one location to another with:
  distance (km), base speed (km/h), and a road type.

The Graph also provides:
- a heuristic distance function used by A* (straight-line distance)
- a travel time function that can apply a traffic multiplier
"""

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple


# @dataclass automatically creates __init__, __repr__, etc. from the fields below.
# frozen=True makes the object immutable (like a read-only record) — an Edge
# cannot be changed after it is created, which prevents accidental bugs.
@dataclass(frozen=True)
class Edge:
    """
    Represents ONE road from a node to another node.

    Attributes:
        to: Destination node name.
        distance_km: Road length in kilometres.
        base_speed_kmph: Typical speed on this road in km/h.
        road_class: Simple label for the type of road (e.g., A-road, residential).
    """
    to: str
    distance_km: float
    base_speed_kmph: float
    road_class: str


class Graph:
    """
    Represents the whole city road network.

    nodes: stores node -> (x, y) coordinates (used for drawing + A* heuristic)
    edges: stores node -> list of outgoing Edge objects
    """

    def __init__(self) -> None:
        # A dictionary that maps each location name (string) to its (x, y) position.
        # Example: {"Depot": (0, 0), "A": (2, 1)}
        self.nodes: Dict[str, Tuple[float, float]] = {}

        # A dictionary that maps each location name to a list of roads leaving it.
        # Example: {"Depot": [Edge(to="A", ...), Edge(to="C", ...)]}
        self.edges: Dict[str, List[Edge]] = {}

    def add_node(self, name: str, x: float, y: float) -> None:
        """
        Adds a location to the graph.

        name: location name (string)
        x, y: coordinates used for heuristic calculations/visualisation
        """
        # Store the (x, y) position under the location's name.
        self.nodes[name] = (x, y)

        # setdefault: if this node doesn't yet have an edge list, create an empty one.
        # This avoids a KeyError later when we try to look up edges for a node.
        self.edges.setdefault(name, [])

    def add_edge(self, a: str, b: str, distance_km: float, base_speed_kmph: float, road_class: str) -> None:
        """
        Adds a one-way road from node a -> node b.
        """
        # Safety check: both locations must already exist in the graph.
        # If you forget to add a node first, you get a clear error message.
        if a not in self.nodes or b not in self.nodes:
            raise ValueError("You must add both nodes before adding an edge.")

        # Create a new Edge and add it to the list of roads leaving node a.
        self.edges[a].append(
            Edge(to=b, distance_km=distance_km, base_speed_kmph=base_speed_kmph, road_class=road_class)
        )

    def add_undirected_edge(self, a: str, b: str, distance_km: float, base_speed_kmph: float, road_class: str) -> None:
        """
        Adds a two-way road between a and b.
        This creates both a->b and b->a edges.
        """
        # A real road you can travel in both directions: call add_edge twice.
        self.add_edge(a, b, distance_km, base_speed_kmph, road_class)
        self.add_edge(b, a, distance_km, base_speed_kmph, road_class)

    def heuristic_km(self, n1: str, n2: str) -> float:
        """
        Straight-line distance between two nodes (Euclidean distance).
        Used as the heuristic in A*.
        """
        # Unpack the (x, y) coordinates for each node.
        x1, y1 = self.nodes[n1]
        x2, y2 = self.nodes[n2]

        # Pythagoras' theorem: distance = sqrt((x2-x1)^2 + (y2-y1)^2)
        # This gives us the "as the crow flies" distance — the shortest
        # possible distance between two points, ignoring roads.
        return math.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)

    def travel_time_minutes(self, edge: Edge, traffic_multiplier: float) -> float:
        """
        Converts an Edge into travel time (minutes) using:

        effective_speed = base_speed / traffic_multiplier

        traffic_multiplier:
            1.0  = normal traffic
            2.0  = heavy traffic (speed roughly halved)
        """
        # Guard against nonsensical input (e.g. 0 or negative multiplier).
        if traffic_multiplier <= 0:
            raise ValueError("traffic_multiplier must be > 0")

        # Heavy traffic slows the robot down.
        # If base speed is 60 km/h and multiplier is 2.0, effective speed = 30 km/h.
        effective_speed = edge.base_speed_kmph / traffic_multiplier

        # time = distance / speed  (gives hours)
        hours = edge.distance_km / effective_speed

        # Convert hours -> minutes (multiply by 60).
        return hours * 60.0
