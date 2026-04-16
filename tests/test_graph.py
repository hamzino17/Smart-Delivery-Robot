"""
test_graph.py
=============

Unit tests for the Graph class and the Edge dataclass defined in graph.py.

What is unit testing?
---------------------
A unit test is a small, isolated check that verifies one specific behaviour of
a function or class. Each test creates a known input, runs the code under test,
and asserts that the output matches what we expect. If a test fails, the
assertion error tells us exactly which behaviour broke and where to look.

Python's built-in unittest module provides the TestCase class, which organises
related tests into groups (test classes) and provides assertion methods such as:
    assertEqual()        — checks two values are equal
    assertAlmostEqual()  — checks two floats are equal within a small tolerance
                           (important because floating-point arithmetic is not
                           perfectly precise)
    assertIn()           — checks an item is in a collection
    assertRaises()       — checks that a specific exception is raised

Why separate test classes?
--------------------------
Splitting tests into classes (TestGraphNodes, TestGraphEdges, etc.) groups
related tests together and makes it easy to run only one category at a time.
Each class has a setUp() method that creates fresh objects before every test,
ensuring each test starts with a clean state and cannot be affected by what
a previous test did.

How to run these tests:
    python -m pytest tests/test_graph.py -v
    — or —
    python tests/test_graph.py
"""

import math
import sys
import os
import unittest

# -----------------------------------------------------------------------
# Path setup: allow Python to find the project modules (graph.py, etc.)
# that live in the parent directory of the tests/ folder.
# os.path.abspath(__file__) gets the absolute path of this test file.
# os.path.dirname() strips the filename to get the tests/ directory.
# Another os.path.dirname() moves up one level to the project root.
# sys.path.insert(0, ...) prepends the project root to the module search
# path so that "from graph import Graph" works correctly.
# -----------------------------------------------------------------------
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from graph import Graph, Edge


# ===========================================================================
# Tests for Graph.add_node()
# ===========================================================================

class TestGraphNodes(unittest.TestCase):
    """
    Tests that verify the behaviour of add_node() and the state of the graph
    after nodes are added.

    Each test uses self.graph, which is a fresh empty Graph created in setUp()
    before every test method runs. This ensures tests are independent.
    """

    def setUp(self):
        """Creates a fresh empty Graph before each test."""
        self.graph = Graph()

    def test_add_single_node(self):
        """
        Verifies that after calling add_node(), the node name appears in
        graph.nodes. This is the most basic sanity check: does adding a node
        actually register it?
        """
        self.graph.add_node("A", 0, 0)
        self.assertIn("A", self.graph.nodes)

    def test_node_coordinates_stored(self):
        """
        Verifies that the (x, y) coordinates passed to add_node() are stored
        correctly and can be retrieved later. Algorithms and visualisation code
        depend on these coordinates being accurate.
        """
        self.graph.add_node("B", 3.5, 7.2)
        self.assertEqual(self.graph.nodes["B"], (3.5, 7.2))

    def test_multiple_nodes(self):
        """
        Verifies that adding several nodes all succeed and that the total
        count of nodes is as expected. Confirms the graph scales correctly.
        """
        self.graph.add_node("X", 0, 0)
        self.graph.add_node("Y", 1, 1)
        self.graph.add_node("Z", 2, 2)
        self.assertEqual(len(self.graph.nodes), 3)

    def test_add_node_creates_empty_edge_list(self):
        """
        Verifies that add_node() also initialises an empty edge list for the
        new node in graph.edges. This is important because the pathfinding
        algorithms iterate over graph.edges[node] — if the key was missing,
        a KeyError would crash the search.
        """
        self.graph.add_node("A", 0, 0)
        self.assertEqual(self.graph.edges["A"], [])


# ===========================================================================
# Tests for Graph.add_edge() and Graph.add_undirected_edge()
# ===========================================================================

class TestGraphEdges(unittest.TestCase):
    """
    Tests that verify the correct creation of directed and undirected edges,
    the attributes stored on those edges, and the error raised when edges
    reference non-existent nodes.
    """

    def setUp(self):
        """Creates a graph with two nodes ready for edge tests."""
        self.graph = Graph()
        self.graph.add_node("A", 0, 0)
        self.graph.add_node("B", 3, 4)

    def test_add_directed_edge(self):
        """
        Verifies that add_edge() creates exactly one edge leaving the source
        node (A) and no edge leaving the destination (B). A directed edge is
        one-way, so B should have no outgoing edges to A after this call.
        """
        self.graph.add_edge("A", "B", 5.0, 50, "A-road")
        self.assertEqual(len(self.graph.edges["A"]), 1)
        self.assertEqual(len(self.graph.edges["B"]), 0)

    def test_add_undirected_edge_creates_both_directions(self):
        """
        Verifies that add_undirected_edge() creates edges in BOTH directions.
        After calling it, both A and B should each have exactly one outgoing
        edge (A->B and B->A respectively). This is essential for modelling
        two-way roads.
        """
        self.graph.add_undirected_edge("A", "B", 5.0, 50, "A-road")
        self.assertEqual(len(self.graph.edges["A"]), 1)
        self.assertEqual(len(self.graph.edges["B"]), 1)

    def test_edge_attributes(self):
        """
        Verifies that the Edge object created by add_edge() stores all three
        road attributes (distance, speed, class) correctly. If any attribute
        were wrong, travel time calculations would silently produce bad results.
        """
        self.graph.add_edge("A", "B", 2.5, 40, "residential")
        edge = self.graph.edges["A"][0]

        self.assertEqual(edge.to, "B")
        self.assertAlmostEqual(edge.distance_km, 2.5)
        self.assertAlmostEqual(edge.base_speed_kmph, 40)
        self.assertEqual(edge.road_class, "residential")

    def test_add_edge_invalid_destination_raises(self):
        """
        Verifies that attempting to add an edge to a node that does not exist
        in the graph raises a ValueError. This defensive check catches typos
        in node names before they cause confusing failures deep in the code.
        """
        with self.assertRaises(ValueError):
            self.graph.add_edge("A", "NonExistent", 1, 30, "residential")

    def test_add_edge_invalid_source_raises(self):
        """
        Verifies the same ValueError is raised when the SOURCE node does not
        exist, not just the destination. Both endpoints must be registered.
        """
        with self.assertRaises(ValueError):
            self.graph.add_edge("NonExistent", "B", 1, 30, "residential")


# ===========================================================================
# Tests for Graph.heuristic_km()
# ===========================================================================

class TestHeuristic(unittest.TestCase):
    """
    Tests for the Euclidean (straight-line) distance heuristic used by A*.

    The heuristic must be:
      1. Correct: it should match the Euclidean distance formula.
      2. Zero when a node is compared to itself.
      3. Symmetric: distance(A, B) == distance(B, A) for any A and B.

    These properties are required for A* to find optimal paths.
    """

    def setUp(self):
        """Creates a graph with three nodes at known positions for easy hand-calculation."""
        self.graph = Graph()
        self.graph.add_node("Origin",   0, 0)
        self.graph.add_node("East",     3, 0)
        self.graph.add_node("Diagonal", 3, 4)

    def test_heuristic_same_node(self):
        """
        The distance from a node to itself must be exactly 0. If it were any
        other value, A* would overestimate the cost to reach the goal when
        the robot is already at the goal, which would be incorrect.
        """
        result = self.graph.heuristic_km("Origin", "Origin")
        self.assertAlmostEqual(result, 0.0)

    def test_heuristic_horizontal(self):
        """
        Two nodes on the same horizontal line (same y) should have a distance
        equal to the difference in their x coordinates. This tests the
        horizontal component of the Euclidean formula in isolation.
        """
        result = self.graph.heuristic_km("Origin", "East")
        self.assertAlmostEqual(result, 3.0)

    def test_heuristic_pythagorean(self):
        """
        Verifies the full Euclidean formula using a classic 3-4-5 right triangle.
        Origin is at (0,0), Diagonal is at (3,4). The hypotenuse is sqrt(9+16) = 5.
        This test confirms both x and y components contribute correctly.
        """
        result = self.graph.heuristic_km("Origin", "Diagonal")
        self.assertAlmostEqual(result, 5.0)

    def test_heuristic_is_symmetric(self):
        """
        The straight-line distance from A to B must equal the distance from B to A.
        Since roads can be one-way, A* might query the heuristic in either direction,
        so the result must be symmetric.
        """
        d1 = self.graph.heuristic_km("Origin", "Diagonal")
        d2 = self.graph.heuristic_km("Diagonal", "Origin")
        self.assertAlmostEqual(d1, d2)


# ===========================================================================
# Tests for Graph.travel_time_minutes()
# ===========================================================================

class TestTravelTime(unittest.TestCase):
    """
    Tests for the travel time calculation that converts road distance and
    speed into minutes, factoring in a traffic multiplier.

    The formula being tested is:
        effective_speed = base_speed_kmph / traffic_multiplier
        travel_time_min = (distance_km / effective_speed) * 60
    """

    def setUp(self):
        """
        Creates a graph with a single 10km A-road at 60 km/h. With no traffic
        (multiplier = 1.0) this road takes exactly 10 minutes, which makes
        it easy to verify expected values by hand.
        """
        self.graph = Graph()
        self.graph.add_node("A", 0, 0)
        self.graph.add_node("B", 1, 0)
        self.graph.add_edge("A", "B", distance_km=10, base_speed_kmph=60, road_class="A-road")
        self.edge = self.graph.edges["A"][0]

    def test_travel_time_no_traffic(self):
        """
        With multiplier = 1.0 (free flow), travel time should equal
        (distance / speed) * 60 = (10 / 60) * 60 = 10.0 minutes exactly.
        This is the baseline: normal traffic conditions.
        """
        result = self.graph.travel_time_minutes(self.edge, traffic_multiplier=1.0)
        self.assertAlmostEqual(result, 10.0)

    def test_travel_time_double_traffic(self):
        """
        With multiplier = 2.0 (heavy traffic), the effective speed is halved
        (60 / 2 = 30 km/h), so the journey takes twice as long: 20 minutes.
        This verifies that the multiplier correctly doubles the travel time.
        """
        result = self.graph.travel_time_minutes(self.edge, traffic_multiplier=2.0)
        self.assertAlmostEqual(result, 20.0)

    def test_travel_time_invalid_multiplier(self):
        """
        A traffic multiplier of 0 would cause division by zero (speed = 60/0),
        so the function must raise a ValueError when it receives an invalid
        non-positive multiplier. This prevents silent crashes in the algorithms.
        """
        with self.assertRaises(ValueError):
            self.graph.travel_time_minutes(self.edge, traffic_multiplier=0)

    def test_travel_time_increases_with_traffic(self):
        """
        Verifies the fundamental property that more congestion = longer journey.
        A trip at multiplier 1.5 should take longer than the same trip at 1.0.
        This test does not check exact values — it checks the direction of change.
        """
        t1 = self.graph.travel_time_minutes(self.edge, 1.0)
        t2 = self.graph.travel_time_minutes(self.edge, 1.5)
        self.assertGreater(t2, t1)


# ===========================================================================
# Test runner
# ===========================================================================

if __name__ == "__main__":
    # unittest.main() discovers and runs all TestCase subclasses in this file.
    # This makes the file directly executable: python tests/test_graph.py
    unittest.main()
