"""
graph.py
========

This file defines the fundamental data structures that represent the city road
network used by the Smart Delivery Robot. Everything in this project — routing,
pathfinding, visualisation — ultimately depends on the objects defined here.

The road network is modelled as a directed weighted graph, which is the standard
data structure for representing maps. A graph has two kinds of elements:

  - NODES (also called vertices): These represent locations in the city, such as
    delivery depots, street intersections, or named landmarks. Every node has a
    unique name and an (x, y) coordinate pair that records its position on the map.
    The coordinates are used both for drawing the map and for computing the
    straight-line ("crow-flies") distance between two locations — which is the
    heuristic estimate used by the A* algorithm.

  - EDGES (also called arcs): These represent roads connecting two locations. Each
    edge is directed, meaning it goes from one specific node to another. A two-way
    road is represented as two separate directed edges pointing in opposite directions.
    Every edge carries three pieces of metadata: the road's length in kilometres,
    the typical speed limit in km/h, and a road-class label (e.g. "A-road",
    "residential") for descriptive purposes.

The graph is stored using adjacency lists: for each node, we keep a list of all
the edges that leave that node. This is efficient for sparse graphs (where most
nodes are not directly connected to most other nodes), which is typical of real
road networks.
"""

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple


# ---------------------------------------------------------------------------
# Edge dataclass
# ---------------------------------------------------------------------------

# We use Python's @dataclass decorator to define the Edge class. A dataclass
# automatically generates the __init__, __repr__, and __eq__ methods from the
# class-level field annotations. This saves us writing boilerplate code and
# makes Edge objects easy to create and print.
#
# The frozen=True argument makes Edge instances immutable — once created, an
# Edge's fields cannot be changed. This is a good practice because edges
# represent physical roads: once a road exists in the network, it should not
# be silently mutated by accident. Immutability also allows Edge objects to be
# used as dictionary keys or placed in sets, though we don't currently need that.
@dataclass(frozen=True)
class Edge:
    """
    Represents a single one-way road segment between two nodes.

    An Edge is the smallest unit of the road network. It stores everything
    needed to compute how long it takes to travel along that road.

    Attributes
    ----------
    to : str
        The name of the destination node that this road leads to. Combined
        with the source node (stored as the key in Graph.edges), this fully
        describes which two locations are connected.

    distance_km : float
        The physical length of the road in kilometres. This is used both to
        compute travel time (time = distance / speed) and as the edge cost
        when running distance-based searches.

    base_speed_kmph : float
        The typical driving speed on this road under normal traffic conditions,
        measured in kilometres per hour. A-roads are generally faster than
        residential streets, which is reflected in higher values here.

    road_class : str
        A descriptive label for the type of road, e.g. "A-road", "B-road",
        or "residential". This does not affect calculations but is useful for
        understanding the network and could be used for speed-limit lookups
        in a more detailed simulation.
    """
    to: str
    distance_km: float
    base_speed_kmph: float
    road_class: str


# ---------------------------------------------------------------------------
# Graph class
# ---------------------------------------------------------------------------

class Graph:
    """
    Represents the entire city road network as a directed weighted graph.

    The Graph class holds two dictionaries:

      self.nodes  — maps each location name (string) to its (x, y) coordinates.
                    These coordinates serve two purposes: they are used by the
                    visualisation code to draw nodes in the correct positions,
                    and they are used by the A* heuristic to estimate the
                    straight-line distance between any two nodes.

      self.edges  — maps each location name to a list of Edge objects that
                    represent the roads leaving that location. This is an
                    adjacency-list representation, which is memory-efficient
                    for sparse graphs and gives O(degree) iteration over a
                    node's neighbours — exactly the operation performed by
                    Dijkstra's algorithm and A*.

    Usage pattern:
        1. Call add_node() for every location.
        2. Call add_edge() or add_undirected_edge() to add roads between them.
        3. Pass the Graph to routing or algorithm functions.
    """

    def __init__(self) -> None:
        """
        Initialises an empty graph with no nodes and no edges.

        Both self.nodes and self.edges start as empty dictionaries. Nodes
        and edges are added incrementally via the add_node() and add_edge()
        methods. The dictionaries are typed using Python's typing module to
        make the expected structure explicit for anyone reading the code.
        """
        # Maps node name -> (x, y) position on the map.
        # Example after adding a depot: {"Depot": (0.0, 0.0)}
        self.nodes: Dict[str, Tuple[float, float]] = {}

        # Maps node name -> list of outgoing Edge objects.
        # Example after adding one road: {"Depot": [Edge(to="A", ...)]}
        self.edges: Dict[str, List[Edge]] = {}

    # -----------------------------------------------------------------------
    # Node management
    # -----------------------------------------------------------------------

    def add_node(self, name: str, x: float, y: float) -> None:
        """
        Registers a new location in the graph.

        Every location that will be used as a start point, end point, or
        intermediate stop must be registered before any roads leading to or
        from it can be added. Trying to add an edge to an unknown node will
        raise a ValueError (see add_edge).

        The (x, y) coordinates do not need to correspond to real-world GPS
        values — they are just used internally for the heuristic calculation
        and for drawing. In the demo city they are small integers; in the
        London map they are scaled kilometre offsets.

        Parameters
        ----------
        name : str
            A unique identifier for the location (e.g. "Depot", "A", "Waterloo").
        x : float
            The location's horizontal position on the map (east-west axis).
        y : float
            The location's vertical position on the map (south-north axis).
        """
        # Store the (x, y) pair so other methods (heuristic_km, visualisation)
        # can look up a node's position by its name.
        self.nodes[name] = (x, y)

        # setdefault() adds the key with an empty list only if the key is not
        # already present. This guarantees that graph.edges[name] is always a
        # valid (possibly empty) list, preventing KeyError exceptions when we
        # iterate over a node's edges in the search algorithms.
        self.edges.setdefault(name, [])

    # -----------------------------------------------------------------------
    # Edge management
    # -----------------------------------------------------------------------

    def add_edge(self, a: str, b: str, distance_km: float, base_speed_kmph: float, road_class: str) -> None:
        """
        Adds a one-way road leading from node a to node b.

        This is the low-level method for adding edges. For real roads that
        can be driven in both directions, use add_undirected_edge() instead,
        which calls this method twice.

        The method first validates that both nodes exist. This is a defensive
        programming technique: if you accidentally misspell a node name, the
        program raises a clear error immediately rather than silently creating
        a broken graph that would only fail later during a pathfinding search.

        Parameters
        ----------
        a : str
            The name of the source node (where the road starts).
        b : str
            The name of the destination node (where the road ends).
        distance_km : float
            Length of the road in kilometres.
        base_speed_kmph : float
            Normal driving speed on this road in km/h (used to compute travel time).
        road_class : str
            Descriptive road type (e.g. "A-road", "residential").

        Raises
        ------
        ValueError
            If either node a or node b has not been added to the graph yet.
        """
        # Guard clause: both endpoints must already be registered nodes.
        # Without this check, a typo in a node name would silently create
        # an edge referencing a non-existent location.
        if a not in self.nodes or b not in self.nodes:
            raise ValueError(
                f"Cannot add edge '{a}' -> '{b}': both nodes must be added first. "
                f"Known nodes: {list(self.nodes.keys())}"
            )

        # Construct the Edge object and append it to the outgoing edge list
        # for node a. We do NOT add a reverse edge here — that is only done
        # by add_undirected_edge(). Keeping directed edges as the primitive
        # operation allows the graph to represent one-way streets if needed.
        self.edges[a].append(
            Edge(to=b, distance_km=distance_km, base_speed_kmph=base_speed_kmph, road_class=road_class)
        )

    def add_undirected_edge(self, a: str, b: str, distance_km: float, base_speed_kmph: float, road_class: str) -> None:
        """
        Adds a two-way road between nodes a and b.

        Most real roads can be driven in either direction, so this is the
        method you will use most often. It simply calls add_edge() twice —
        once for a -> b and once for b -> a — creating two directed edges
        with identical metadata (same distance, speed, and road class).

        Parameters
        ----------
        a, b : str
            The two endpoints of the road. Order does not matter for the
            resulting graph since both directions are added.
        distance_km, base_speed_kmph, road_class :
            Same semantics as in add_edge().
        """
        # Create the road going from a to b.
        self.add_edge(a, b, distance_km, base_speed_kmph, road_class)

        # Create the road going in the opposite direction, from b to a.
        # Both edges share the same distance, speed, and road class.
        self.add_edge(b, a, distance_km, base_speed_kmph, road_class)

    # -----------------------------------------------------------------------
    # Heuristic: straight-line distance (used by A*)
    # -----------------------------------------------------------------------

    def heuristic_km(self, n1: str, n2: str) -> float:
        """
        Computes the straight-line ("crow-flies") distance between two nodes.

        This is the admissible heuristic function used by the A* algorithm.
        An admissible heuristic must never overestimate the true cost to reach
        the goal from any node. Because a straight line is always the shortest
        possible path between two points (no road can be shorter than a straight
        line), this Euclidean distance guarantee is satisfied.

        The formula used is Pythagoras' theorem:
            distance = sqrt((x2 - x1)^2 + (y2 - y1)^2)

        Note: this gives a distance in "map units". If node coordinates are
        in kilometres, the result is in kilometres. Mixing units with the
        travel-time edge cost would produce a meaningless comparison, so when
        A* is used with travel-time costs, the heuristic result is treated only
        as a relative ordering guide (it's still admissible because a faster
        road could always make the straight-line trip faster than any detour).

        Parameters
        ----------
        n1, n2 : str
            Names of the two nodes to measure between.

        Returns
        -------
        float
            Euclidean distance in the same units as the node coordinates.
        """
        # Look up the (x, y) positions of both nodes from the nodes dictionary.
        x1, y1 = self.nodes[n1]
        x2, y2 = self.nodes[n2]

        # Apply Pythagoras' theorem to get the straight-line distance.
        # math.sqrt() computes the square root; ** is the power operator.
        return math.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)

    # -----------------------------------------------------------------------
    # Travel time calculation (accounts for traffic)
    # -----------------------------------------------------------------------

    def travel_time_minutes(self, edge: Edge, traffic_multiplier: float) -> float:
        """
        Calculates how many minutes it takes to drive along a given road,
        taking into account the current level of traffic congestion.

        The traffic model is simple but effective: traffic slows you down by
        dividing the road's base speed by the traffic multiplier. A multiplier
        of 1.0 means free-flowing traffic (you drive at the posted speed limit).
        A multiplier of 2.0 means heavy congestion, cutting your effective speed
        in half and therefore doubling your travel time. Values between 1.0 and
        2.5 cover the realistic range from light to very heavy urban congestion.

        The calculation follows the basic physics formula:
            time = distance / speed
        where time is in hours, distance is in km, and speed is in km/h.
        We then multiply by 60 to convert hours to minutes.

        Parameters
        ----------
        edge : Edge
            The road segment to travel. Contains distance_km and base_speed_kmph.
        traffic_multiplier : float
            How congested the roads are. Must be strictly greater than zero.
            Typical values: 1.0 (free flow) to 2.5 (heavy congestion).

        Returns
        -------
        float
            Estimated travel time in minutes.

        Raises
        ------
        ValueError
            If traffic_multiplier is zero or negative, which would imply
            infinite or negative speed — both physically impossible.
        """
        # Validate the multiplier before performing any arithmetic. A zero or
        # negative multiplier would cause a division-by-zero or a nonsensical
        # negative travel time, so we catch that here with a clear message.
        if traffic_multiplier <= 0:
            raise ValueError(
                f"traffic_multiplier must be greater than 0, got {traffic_multiplier}."
            )

        # Compute the effective speed after accounting for congestion.
        # Example: base_speed = 60 km/h, traffic_multiplier = 1.5
        #          => effective_speed = 60 / 1.5 = 40 km/h
        effective_speed = edge.base_speed_kmph / traffic_multiplier

        # Compute travel time in hours: time = distance / speed.
        # Example: 10 km at 40 km/h => 10 / 40 = 0.25 hours.
        hours = edge.distance_km / effective_speed

        # Convert hours to minutes by multiplying by 60.
        # Example: 0.25 hours * 60 = 15 minutes.
        return hours * 60.0
