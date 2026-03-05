"""
test_graph.py

Unit tests for the Graph class and Edge dataclass (graph.py).

Tests cover:
  - Adding nodes and edges
  - Preventing invalid edge additions
  - Heuristic distance calculation
  - Travel time calculation with traffic multiplier
  - Undirected edge creation (both directions)
"""

import math
import sys
import os
import unittest

# Allow importing from parent directory
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from graph import Graph, Edge


class TestGraphNodes(unittest.TestCase):
    """Tests for adding and retrieving nodes."""

    def setUp(self):
        self.graph = Graph()

    def test_add_single_node(self):
        self.graph.add_node("A", 0, 0)
        self.assertIn("A", self.graph.nodes)

    def test_node_coordinates_stored(self):
        self.graph.add_node("B", 3.5, 7.2)
        self.assertEqual(self.graph.nodes["B"], (3.5, 7.2))

    def test_multiple_nodes(self):
        self.graph.add_node("X", 0, 0)
        self.graph.add_node("Y", 1, 1)
        self.graph.add_node("Z", 2, 2)
        self.assertEqual(len(self.graph.nodes), 3)

    def test_add_node_creates_empty_edge_list(self):
        self.graph.add_node("A", 0, 0)
        self.assertEqual(self.graph.edges["A"], [])


class TestGraphEdges(unittest.TestCase):
    """Tests for adding directed and undirected edges."""

    def setUp(self):
        self.graph = Graph()
        self.graph.add_node("A", 0, 0)
        self.graph.add_node("B", 3, 4)

    def test_add_directed_edge(self):
        self.graph.add_edge("A", "B", 5.0, 50, "A-road")
        self.assertEqual(len(self.graph.edges["A"]), 1)
        self.assertEqual(len(self.graph.edges["B"]), 0)

    def test_add_undirected_edge_creates_both_directions(self):
        self.graph.add_undirected_edge("A", "B", 5.0, 50, "A-road")
        self.assertEqual(len(self.graph.edges["A"]), 1)
        self.assertEqual(len(self.graph.edges["B"]), 1)

    def test_edge_attributes(self):
        self.graph.add_edge("A", "B", 2.5, 40, "residential")
        edge = self.graph.edges["A"][0]
        self.assertEqual(edge.to, "B")
        self.assertAlmostEqual(edge.distance_km, 2.5)
        self.assertAlmostEqual(edge.base_speed_kmph, 40)
        self.assertEqual(edge.road_class, "residential")

    def test_add_edge_invalid_node_raises(self):
        with self.assertRaises(ValueError):
            self.graph.add_edge("A", "NonExistent", 1, 30, "residential")

    def test_add_edge_invalid_source_raises(self):
        with self.assertRaises(ValueError):
            self.graph.add_edge("NonExistent", "B", 1, 30, "residential")


class TestHeuristic(unittest.TestCase):
    """Tests for the A* heuristic (Euclidean distance)."""

    def setUp(self):
        self.graph = Graph()
        self.graph.add_node("Origin", 0, 0)
        self.graph.add_node("East", 3, 0)
        self.graph.add_node("Diagonal", 3, 4)

    def test_heuristic_same_node(self):
        result = self.graph.heuristic_km("Origin", "Origin")
        self.assertAlmostEqual(result, 0.0)

    def test_heuristic_horizontal(self):
        result = self.graph.heuristic_km("Origin", "East")
        self.assertAlmostEqual(result, 3.0)

    def test_heuristic_pythagorean(self):
        # 3-4-5 triangle
        result = self.graph.heuristic_km("Origin", "Diagonal")
        self.assertAlmostEqual(result, 5.0)

    def test_heuristic_is_symmetric(self):
        d1 = self.graph.heuristic_km("Origin", "Diagonal")
        d2 = self.graph.heuristic_km("Diagonal", "Origin")
        self.assertAlmostEqual(d1, d2)


class TestTravelTime(unittest.TestCase):
    """Tests for travel time calculation."""

    def setUp(self):
        self.graph = Graph()
        self.graph.add_node("A", 0, 0)
        self.graph.add_node("B", 1, 0)
        self.graph.add_edge("A", "B", distance_km=10, base_speed_kmph=60, road_class="A-road")
        self.edge = self.graph.edges["A"][0]

    def test_travel_time_no_traffic(self):
        # 10 km at 60 km/h = 10 min
        result = self.graph.travel_time_minutes(self.edge, traffic_multiplier=1.0)
        self.assertAlmostEqual(result, 10.0)

    def test_travel_time_double_traffic(self):
        # Traffic doubles → effective speed = 30 km/h → 20 min
        result = self.graph.travel_time_minutes(self.edge, traffic_multiplier=2.0)
        self.assertAlmostEqual(result, 20.0)

    def test_travel_time_invalid_multiplier(self):
        with self.assertRaises(ValueError):
            self.graph.travel_time_minutes(self.edge, traffic_multiplier=0)

    def test_travel_time_increases_with_traffic(self):
        t1 = self.graph.travel_time_minutes(self.edge, 1.0)
        t2 = self.graph.travel_time_minutes(self.edge, 1.5)
        self.assertGreater(t2, t1)


if __name__ == "__main__":
    unittest.main()
