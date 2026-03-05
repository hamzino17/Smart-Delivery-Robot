"""
test_algorithms.py

Unit tests for A* and Dijkstra's algorithms (algorithms.py).

Tests cover:
  - Correct path returned for known networks
  - Correct cost returned
  - Start == goal edge case
  - Unreachable node handling
  - Path optimality (should prefer cheaper route)
"""

import sys
import os
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from graph import Graph
from algorithms import dijkstra, a_star, reconstruct_path


# ---------------------------------------------------------------------------
# Helper: build a simple test graph
# ---------------------------------------------------------------------------

def build_test_graph() -> Graph:
    """
    Simple graph for testing:

        A --2-- B --2-- C
        |               |
        3               1
        |               |
        D ------3------ E

    All edges are undirected.
    Cheapest path A -> C: A->B->C = cost 4
    Cheaper than A->D->E->C = cost 3+3+1 = 7
    """
    g = Graph()
    g.add_node("A", 0, 0)
    g.add_node("B", 2, 0)
    g.add_node("C", 4, 0)
    g.add_node("D", 0, -3)
    g.add_node("E", 4, -3)

    g.add_undirected_edge("A", "B", 2, 60, "A-road")
    g.add_undirected_edge("B", "C", 2, 60, "A-road")
    g.add_undirected_edge("A", "D", 3, 30, "residential")
    g.add_undirected_edge("D", "E", 3, 30, "residential")
    g.add_undirected_edge("E", "C", 1, 60, "A-road")
    return g


def uniform_cost(edge):
    """Edge cost = 1 for every edge (tests path structure regardless of distance)."""
    return 1.0


def distance_cost(edge):
    """Edge cost = edge distance in km."""
    return edge.distance_km


def heuristic(graph):
    """Returns a heuristic function using the graph's Euclidean distance."""
    return lambda a, b: graph.heuristic_km(a, b)


# ---------------------------------------------------------------------------
# Tests for reconstruct_path
# ---------------------------------------------------------------------------

class TestReconstructPath(unittest.TestCase):

    def test_start_equals_goal(self):
        prev = {}
        result = reconstruct_path(prev, "A", "A")
        self.assertEqual(result, ["A"])

    def test_simple_path(self):
        prev = {"B": "A", "C": "B"}
        result = reconstruct_path(prev, "A", "C")
        self.assertEqual(result, ["A", "B", "C"])

    def test_unreachable_node(self):
        prev = {}
        result = reconstruct_path(prev, "A", "Z")
        self.assertEqual(result, [])


# ---------------------------------------------------------------------------
# Tests for Dijkstra
# ---------------------------------------------------------------------------

class TestDijkstra(unittest.TestCase):

    def setUp(self):
        self.graph = build_test_graph()

    def test_direct_shortest_path(self):
        path, cost = dijkstra(self.graph, "A", "C", distance_cost)
        self.assertEqual(path, ["A", "B", "C"])
        self.assertAlmostEqual(cost, 4.0)

    def test_start_equals_goal(self):
        path, cost = dijkstra(self.graph, "A", "A", distance_cost)
        self.assertEqual(path, ["A"])
        self.assertAlmostEqual(cost, 0.0)

    def test_path_starts_at_start(self):
        path, _ = dijkstra(self.graph, "A", "E", distance_cost)
        self.assertEqual(path[0], "A")

    def test_path_ends_at_goal(self):
        path, _ = dijkstra(self.graph, "A", "E", distance_cost)
        self.assertEqual(path[-1], "E")

    def test_path_is_connected(self):
        path, _ = dijkstra(self.graph, "A", "C", distance_cost)
        for i in range(len(path) - 1):
            neighbours = [e.to for e in self.graph.edges[path[i]]]
            self.assertIn(path[i + 1], neighbours)

    def test_cost_non_negative(self):
        _, cost = dijkstra(self.graph, "A", "D", distance_cost)
        self.assertGreaterEqual(cost, 0)


# ---------------------------------------------------------------------------
# Tests for A*
# ---------------------------------------------------------------------------

class TestAStar(unittest.TestCase):

    def setUp(self):
        self.graph = build_test_graph()
        self.h = heuristic(self.graph)

    def test_direct_shortest_path(self):
        path, cost = a_star(self.graph, "A", "C", distance_cost, self.h)
        self.assertEqual(path, ["A", "B", "C"])
        self.assertAlmostEqual(cost, 4.0)

    def test_start_equals_goal(self):
        path, cost = a_star(self.graph, "A", "A", distance_cost, self.h)
        self.assertEqual(path, ["A"])
        self.assertAlmostEqual(cost, 0.0)

    def test_path_starts_at_start(self):
        path, _ = a_star(self.graph, "A", "E", distance_cost, self.h)
        self.assertEqual(path[0], "A")

    def test_path_ends_at_goal(self):
        path, _ = a_star(self.graph, "A", "E", distance_cost, self.h)
        self.assertEqual(path[-1], "E")

    def test_path_is_connected(self):
        path, _ = a_star(self.graph, "A", "C", distance_cost, self.h)
        for i in range(len(path) - 1):
            neighbours = [e.to for e in self.graph.edges[path[i]]]
            self.assertIn(path[i + 1], neighbours)

    def test_astar_matches_dijkstra_cost(self):
        """A* and Dijkstra should return the same optimal cost."""
        _, d_cost = dijkstra(self.graph, "A", "E", distance_cost)
        _, a_cost = a_star(self.graph, "A", "E", distance_cost, self.h)
        self.assertAlmostEqual(d_cost, a_cost)

    def test_astar_cost_non_negative(self):
        _, cost = a_star(self.graph, "A", "D", distance_cost, self.h)
        self.assertGreaterEqual(cost, 0)


# ---------------------------------------------------------------------------
# Tests comparing A* vs Dijkstra on travel-time cost
# ---------------------------------------------------------------------------

class TestAlgorithmsWithTraffic(unittest.TestCase):

    def setUp(self):
        self.graph = build_test_graph()
        self.h = heuristic(self.graph)
        self.traffic = 1.5
        self.cost_fn = lambda edge: self.graph.travel_time_minutes(edge, self.traffic)

    def test_travel_time_paths_agree(self):
        """Both algorithms should find the same optimal cost."""
        _, d_cost = dijkstra(self.graph, "A", "C", self.cost_fn)
        _, a_cost = a_star(self.graph, "A", "C", self.cost_fn, self.h)
        self.assertAlmostEqual(d_cost, a_cost, places=5)

    def test_travel_time_cost_is_positive(self):
        _, cost = a_star(self.graph, "A", "E", self.cost_fn, self.h)
        self.assertGreater(cost, 0)


if __name__ == "__main__":
    unittest.main()
