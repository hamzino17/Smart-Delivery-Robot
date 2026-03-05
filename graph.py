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
        self.nodes: Dict[str, Tuple[float, float]] = {}
        self.edges: Dict[str, List[Edge]] = {}

    def add_node(self, name: str, x: float, y: float) -> None:
        """
        Adds a location to the graph.

        name: location name (string)
        x, y: coordinates used for heuristic calculations/visualisation
        """
        self.nodes[name] = (x, y)
        self.edges.setdefault(name, [])

    def add_edge(self, a: str, b: str, distance_km: float, base_speed_kmph: float, road_class: str) -> None:
        """
        Adds a one-way road from node a -> node b.
        """
        if a not in self.nodes or b not in self.nodes:
            raise ValueError("You must add both nodes before adding an edge.")

        self.edges[a].append(
            Edge(to=b, distance_km=distance_km, base_speed_kmph=base_speed_kmph, road_class=road_class)
        )

    def add_undirected_edge(self, a: str, b: str, distance_km: float, base_speed_kmph: float, road_class: str) -> None:
        """
        Adds a two-way road between a and b.
        This creates both a->b and b->a edges.
        """
        self.add_edge(a, b, distance_km, base_speed_kmph, road_class)
        self.add_edge(b, a, distance_km, base_speed_kmph, road_class)

    def heuristic_km(self, n1: str, n2: str) -> float:
        """
        Straight-line distance between two nodes (Euclidean distance).
        Used as the heuristic in A*.
        """
        x1, y1 = self.nodes[n1]
        x2, y2 = self.nodes[n2]
        return math.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)

    def travel_time_minutes(self, edge: Edge, traffic_multiplier: float) -> float:
        """
        Converts an Edge into travel time (minutes) using:

        effective_speed = base_speed / traffic_multiplier

        traffic_multiplier:
            1.0  = normal traffic
            2.0  = heavy traffic (speed roughly halved)
        """
        if traffic_multiplier <= 0:
            raise ValueError("traffic_multiplier must be > 0")

        effective_speed = edge.base_speed_kmph / traffic_multiplier
        hours = edge.distance_km / effective_speed
        return hours * 60.0