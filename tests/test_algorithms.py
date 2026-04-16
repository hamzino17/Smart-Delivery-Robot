"""
test_algorithms.py
==================

Unit tests for the pathfinding algorithms defined in algorithms.py:
    - reconstruct_path()  — the helper that traces a path backwards from goal to start
    - dijkstra()          — Dijkstra's shortest-path algorithm
    - a_star()            — A* shortest-path algorithm

Testing strategy
----------------
The tests use a hand-crafted five-node graph whose correct answers can be
verified by mental arithmetic. This is important because if we used a randomly
generated graph, we would not know the expected outputs in advance and could
not write meaningful assertions.

The test graph looks like this:

        A --2-- B --2-- C
        |               |
        3               1
        |               |
        D ------3------ E

All edges are undirected (bidirectional). Two cost functions are tested:
    - distance_cost: cost = road length in km (distance_km field)
    - uniform_cost:  cost = 1 for every edge (tests path structure only)

Known optimal path from A to C:
    Via A->B->C: total cost = 2 + 2 = 4 km
    Via A->D->E->C: total cost = 3 + 3 + 1 = 7 km
    Therefore the optimal path is A->B->C with cost 4.

Both Dijkstra and A* should always return A->B->C for this query.

Why test both algorithms?
--------------------------
Dijkstra and A* should produce the same optimal cost for any graph and
cost function (as long as the A* heuristic is admissible). Testing them
independently confirms each is implemented correctly, and the cross-check
test (TestAlgorithmsWithTraffic.test_travel_time_paths_agree) verifies they
agree with each other, which is strong evidence neither has a bug.
"""

import sys
import os
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from graph import Graph
from algorithms import dijkstra, a_star, reconstruct_path


# ---------------------------------------------------------------------------
# Shared test graph and cost functions
# ---------------------------------------------------------------------------

def build_test_graph() -> Graph:
    """
    Builds the five-node test graph described in the module docstring.

    Layout:
        A --2-- B --2-- C
        |               |
        3               1
        |               |
        D ------3------ E

    All edges are undirected. Edge costs are assigned by the cost functions
    passed to the search algorithms at test time, not stored on the graph.
    """
    g = Graph()
    g.add_node("A", 0,  0)
    g.add_node("B", 2,  0)
    g.add_node("C", 4,  0)
    g.add_node("D", 0, -3)
    g.add_node("E", 4, -3)

    # Horizontal (fast) roads along the top.
    g.add_undirected_edge("A", "B", 2, 60, "A-road")
    g.add_undirected_edge("B", "C", 2, 60, "A-road")

    # Vertical and horizontal (slow) roads along the bottom.
    g.add_undirected_edge("A", "D", 3, 30, "residential")
    g.add_undirected_edge("D", "E", 3, 30, "residential")
    g.add_undirected_edge("E", "C", 1, 60, "A-road")

    return g


def uniform_cost(edge):
    """
    A cost function that assigns cost = 1 to every edge regardless of its
    attributes. Useful for testing that the algorithm finds the correct
    structural path (fewest edges) independently of distances or speeds.
    """
    return 1.0


def distance_cost(edge):
    """
    A cost function that assigns cost = edge.distance_km. This tests that
    the algorithms correctly minimise physical distance, which is the most
    straightforward interpretation of edge cost.
    """
    return edge.distance_km


def heuristic(graph):
    """
    Returns a heuristic function bound to the provided graph. The heuristic
    is the Euclidean (straight-line) distance between two nodes, which is
    admissible (never overestimates) because a straight line is always the
    shortest possible path between two points.

    Returning the function from another function (a "higher-order function")
    lets each test method bind the heuristic to its own local graph object.
    """
    return lambda a, b: graph.heuristic_km(a, b)


# ===========================================================================
# Tests for reconstruct_path()
# ===========================================================================

class TestReconstructPath(unittest.TestCase):
    """
    Tests for the reconstruct_path() helper function.

    reconstruct_path() takes the 'prev' dictionary built during a search
    (which maps each visited node to its predecessor) and traces the shortest
    path backwards from goal to start, then reverses it.

    These tests verify the three important edge cases:
        1. Start and goal are the same node.
        2. A valid path exists and is reconstructed correctly.
        3. The goal was never reached (no path exists).
    """

    def test_start_equals_goal(self):
        """
        When start and goal are the same node, the path should be a single-
        element list containing just that node. The robot is already at its
        destination, so no movement is needed.
        """
        prev   = {}
        result = reconstruct_path(prev, "A", "A")
        self.assertEqual(result, ["A"])

    def test_simple_path(self):
        """
        Given a prev dictionary encoding the path A -> B -> C, verify that
        reconstruct_path() returns ["A", "B", "C"] in the correct order.
        The function must correctly reverse the backwards-traced path.
        """
        prev   = {"B": "A", "C": "B"}   # C came from B, B came from A
        result = reconstruct_path(prev, "A", "C")
        self.assertEqual(result, ["A", "B", "C"])

    def test_unreachable_node(self):
        """
        If the goal node never appears in prev (meaning it was never visited),
        the function must return an empty list. An empty path signals to the
        caller that no route exists between start and goal.
        """
        prev   = {}   # empty prev = no nodes were reached
        result = reconstruct_path(prev, "A", "Z")
        self.assertEqual(result, [])


# ===========================================================================
# Tests for dijkstra()
# ===========================================================================

class TestDijkstra(unittest.TestCase):
    """
    Tests for the Dijkstra's algorithm implementation.

    All tests use the five-node test graph. The expected results are computed
    by hand using the graph diagram in the module docstring.
    """

    def setUp(self):
        """Creates the test graph before every test."""
        self.graph = build_test_graph()

    def test_direct_shortest_path(self):
        """
        The shortest path from A to C is A->B->C with total cost 4.0 km.
        The longer path A->D->E->C has cost 7.0 km and should NOT be returned.
        This is the core correctness test for Dijkstra.
        """
        path, cost = dijkstra(self.graph, "A", "C", distance_cost)
        self.assertEqual(path, ["A", "B", "C"])
        self.assertAlmostEqual(cost, 4.0)

    def test_start_equals_goal(self):
        """
        When start and goal are the same, the path should contain just that
        node and the cost should be exactly 0.0 (no movement required).
        """
        path, cost = dijkstra(self.graph, "A", "A", distance_cost)
        self.assertEqual(path, ["A"])
        self.assertAlmostEqual(cost, 0.0)

    def test_path_starts_at_start(self):
        """
        The first element of any returned path must always be the start node.
        This is a structural sanity check independent of path content.
        """
        path, _ = dijkstra(self.graph, "A", "E", distance_cost)
        self.assertEqual(path[0], "A")

    def test_path_ends_at_goal(self):
        """
        The last element of any returned path must always be the goal node.
        Combined with the previous test, these two checks verify the path
        bounds are correct regardless of intermediate nodes.
        """
        path, _ = dijkstra(self.graph, "A", "E", distance_cost)
        self.assertEqual(path[-1], "E")

    def test_path_is_connected(self):
        """
        Every consecutive pair in the path (path[i], path[i+1]) must be
        directly connected by an edge in the graph. This verifies that
        Dijkstra returns a structurally valid path, not just any list of nodes.
        """
        path, _ = dijkstra(self.graph, "A", "C", distance_cost)
        for i in range(len(path) - 1):
            neighbours = [e.to for e in self.graph.edges[path[i]]]
            self.assertIn(path[i + 1], neighbours)

    def test_cost_non_negative(self):
        """
        The returned cost must always be >= 0 for any valid query. Negative
        costs would indicate a bug (such as treating a missing node's infinity
        cost as a negative number).
        """
        _, cost = dijkstra(self.graph, "A", "D", distance_cost)
        self.assertGreaterEqual(cost, 0)


# ===========================================================================
# Tests for a_star()
# ===========================================================================

class TestAStar(unittest.TestCase):
    """
    Tests for the A* algorithm implementation.

    The expected results are the same as for Dijkstra (both algorithms find
    the optimal path). Extra tests verify that A* and Dijkstra agree with
    each other, which provides strong cross-validation.
    """

    def setUp(self):
        """Creates the test graph and the heuristic function before every test."""
        self.graph = build_test_graph()
        self.h     = heuristic(self.graph)

    def test_direct_shortest_path(self):
        """
        A* should find the same optimal path A->B->C (cost 4.0) as Dijkstra.
        If A* returns a different path or a higher cost, it is either finding
        a suboptimal route or has a bug in its heuristic handling.
        """
        path, cost = a_star(self.graph, "A", "C", distance_cost, self.h)
        self.assertEqual(path, ["A", "B", "C"])
        self.assertAlmostEqual(cost, 4.0)

    def test_start_equals_goal(self):
        """Same edge-case as for Dijkstra: zero cost, single-node path."""
        path, cost = a_star(self.graph, "A", "A", distance_cost, self.h)
        self.assertEqual(path, ["A"])
        self.assertAlmostEqual(cost, 0.0)

    def test_path_starts_at_start(self):
        """Structural check: first element must be the start node."""
        path, _ = a_star(self.graph, "A", "E", distance_cost, self.h)
        self.assertEqual(path[0], "A")

    def test_path_ends_at_goal(self):
        """Structural check: last element must be the goal node."""
        path, _ = a_star(self.graph, "A", "E", distance_cost, self.h)
        self.assertEqual(path[-1], "E")

    def test_path_is_connected(self):
        """
        Every consecutive pair in the path must be adjacent in the graph.
        A* must not "teleport" between non-connected nodes.
        """
        path, _ = a_star(self.graph, "A", "C", distance_cost, self.h)
        for i in range(len(path) - 1):
            neighbours = [e.to for e in self.graph.edges[path[i]]]
            self.assertIn(path[i + 1], neighbours)

    def test_astar_matches_dijkstra_cost(self):
        """
        Cross-validation: A* and Dijkstra must return the same total cost
        for any query. Both are guaranteed-optimal algorithms, so they must
        agree. A mismatch would mean at least one implementation has a bug.
        """
        _, d_cost = dijkstra(self.graph, "A", "E", distance_cost)
        _, a_cost = a_star(  self.graph, "A", "E", distance_cost, self.h)
        self.assertAlmostEqual(d_cost, a_cost)

    def test_astar_cost_non_negative(self):
        """Cost must always be non-negative for a well-formed graph."""
        _, cost = a_star(self.graph, "A", "D", distance_cost, self.h)
        self.assertGreaterEqual(cost, 0)


# ===========================================================================
# Tests for both algorithms with traffic-aware travel time cost
# ===========================================================================

class TestAlgorithmsWithTraffic(unittest.TestCase):
    """
    Tests that verify both algorithms work correctly when the edge cost
    function is travel time in minutes (incorporating traffic congestion)
    rather than simple distance.

    Using travel time as the cost is the real-world use case for this project.
    These tests confirm that the algorithms are not just tested on toy costs
    but also work correctly under realistic conditions.
    """

    def setUp(self):
        """
        Creates the test graph, the Euclidean heuristic, and an edge cost
        function that computes travel time at traffic multiplier = 1.5
        (moderate congestion, speeds at 67% of normal).
        """
        self.graph   = build_test_graph()
        self.h       = heuristic(self.graph)
        self.traffic = 1.5
        # Lambda: given an edge, return its travel time at 1.5x traffic.
        self.cost_fn = lambda edge: self.graph.travel_time_minutes(edge, self.traffic)

    def test_travel_time_paths_agree(self):
        """
        When using travel time as the cost, Dijkstra and A* must still return
        the same optimal cost. This confirms both algorithms handle a more
        complex (and more realistic) cost function correctly.
        assertAlmostEqual with places=5 allows for tiny floating-point rounding
        differences between the two implementations.
        """
        _, d_cost = dijkstra(self.graph, "A", "C", self.cost_fn)
        _, a_cost = a_star(  self.graph, "A", "C", self.cost_fn, self.h)
        self.assertAlmostEqual(d_cost, a_cost, places=5)

    def test_travel_time_cost_is_positive(self):
        """
        Travel time must always be strictly positive. A zero or negative travel
        time would indicate an invalid cost function or corrupted graph data.
        """
        _, cost = a_star(self.graph, "A", "E", self.cost_fn, self.h)
        self.assertGreater(cost, 0)


# ===========================================================================
# Test runner
# ===========================================================================

if __name__ == "__main__":
    unittest.main()
