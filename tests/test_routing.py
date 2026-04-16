"""
test_routing.py
===============

Unit tests for the multi-stop routing functions defined in routing.py:
    - route_multistop_baseline()  — greedy nearest-neighbour by straight-line distance
    - route_multistop_ai()        — greedy nearest-neighbour by A* travel time

What a "tour" is
----------------
Both routing functions return a "tour" — an ordered list of node names that
starts at the depot, visits every delivery stop exactly once, and ends back at
the depot. For example:
    ["Depot", "A", "B", "D", "Depot"]

A valid tour must satisfy three structural requirements:
    1. It starts at the depot.
    2. It ends at the depot.
    3. Every delivery stop appears in the tour exactly once.

These are the core properties verified by the tests in TestBaselineRouting and
TestAIRouting.

The comparison test
-------------------
TestRoutingComparison checks that the AI method's tour costs no more than the
baseline. On a well-connected grid graph, a nearest-neighbour A* strategy
should always find a tour that is at least as good as a nearest-neighbour
geometric strategy, because it uses more accurate information. The test uses
a small tolerance (1e-6) to handle floating-point rounding.

The test graph
--------------
A 7-node grid:

    Depot -- A -- B
      |      |    |
      C -- D -- E -- F

All edges are bidirectional, 2 km long, 50 km/h ("A-road").
This is more connected than the 5-node demo graph, giving the routing
strategies more genuine choices about which path to take between stops.
"""

import sys
import os
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from graph import Graph
from routing import route_multistop_baseline, route_multistop_ai
from algorithms import a_star


# ---------------------------------------------------------------------------
# Shared test graph
# ---------------------------------------------------------------------------

def build_routing_test_graph() -> Graph:
    """
    Builds a 7-node grid graph for routing tests.

    Layout:
        Depot -- A -- B
          |      |    |
          C -- D -- E -- F

    All edges are undirected at 50 km/h. The grid structure ensures there are
    multiple paths between most pairs of nodes, making the routing decision
    non-trivial. The delivery stops used in tests (B, D, F) are spread across
    the grid to require a cross-network tour.

    Returns
    -------
    Graph
        The routing test graph.
    """
    g = Graph()
    g.add_node("Depot", 0, 0)
    g.add_node("A",     2, 0)
    g.add_node("B",     4, 0)
    g.add_node("C",     0, 2)
    g.add_node("D",     2, 2)
    g.add_node("E",     4, 2)
    g.add_node("F",     6, 2)

    # All roads are uniform: 2 km, 50 km/h, A-road class.
    edges = [
        ("Depot", "A", 2, 50),
        ("A",     "B", 2, 50),
        ("Depot", "C", 2, 50),
        ("A",     "D", 2, 50),
        ("B",     "E", 2, 50),
        ("C",     "D", 2, 50),
        ("D",     "E", 2, 50),
        ("E",     "F", 2, 50),
    ]
    for a, b, dist, speed in edges:
        g.add_undirected_edge(a, b, dist, speed, "A-road")
    return g


# ===========================================================================
# Tests for route_multistop_baseline()
# ===========================================================================

class TestBaselineRouting(unittest.TestCase):
    """
    Tests that verify the structural correctness of the baseline routing method.

    The baseline method uses straight-line (Euclidean) distance to decide
    which unvisited stop to visit next. We do not test whether its ordering
    is optimal — only that the returned tour has the correct structure.
    """

    def setUp(self):
        """Creates the test graph and a standard delivery set before each test."""
        self.graph     = build_routing_test_graph()
        self.depot     = "Depot"
        self.deliveries = ["B", "D", "F"]

    def test_tour_starts_at_depot(self):
        """
        The robot must always begin its journey at the depot. If the tour
        starts anywhere else, the vehicle would be teleported to a wrong
        starting location. This is the first structural guarantee.
        """
        tour = route_multistop_baseline(self.graph, self.depot, self.deliveries)
        self.assertEqual(tour[0], self.depot)

    def test_tour_ends_at_depot(self):
        """
        After completing all deliveries, the robot must return to the depot.
        This ensures a round-trip tour rather than a one-way journey. It is
        required by the delivery scenario modelling.
        """
        tour = route_multistop_baseline(self.graph, self.depot, self.deliveries)
        self.assertEqual(tour[-1], self.depot)

    def test_all_deliveries_visited(self):
        """
        Every stop in the deliveries list must appear somewhere in the tour.
        If any stop is missing, a package would never be delivered.
        """
        tour = route_multistop_baseline(self.graph, self.depot, self.deliveries)
        for stop in self.deliveries:
            self.assertIn(stop, tour)

    def test_each_delivery_visited_once(self):
        """
        Each delivery stop must appear EXACTLY once in the tour (not zero times,
        not two times). Appearing twice would mean visiting a stop redundantly;
        appearing zero times means a delivery was skipped. The depot is allowed
        to appear twice (start and end), but delivery stops should not.
        """
        tour = route_multistop_baseline(self.graph, self.depot, self.deliveries)
        for stop in self.deliveries:
            self.assertEqual(tour.count(stop), 1)

    def test_tour_length_correct(self):
        """
        The total number of entries in the tour must be:
            1 (depot start) + N (deliveries) + 1 (depot end) = N + 2.
        For 3 deliveries, the tour should have exactly 5 elements.
        This verifies both that no stops are skipped and no extras are added.
        """
        tour         = route_multistop_baseline(self.graph, self.depot, self.deliveries)
        expected_len = 1 + len(self.deliveries) + 1   # depot + stops + depot
        self.assertEqual(len(tour), expected_len)

    def test_single_delivery(self):
        """
        Edge case: a single delivery stop. The tour must be exactly:
        [depot, stop, depot]. There is only one possible order, so this
        also confirms the function handles a one-element delivery list.
        """
        tour = route_multistop_baseline(self.graph, self.depot, ["B"])
        self.assertEqual(tour, [self.depot, "B", self.depot])

    def test_empty_deliveries(self):
        """
        Edge case: no deliveries at all. The robot starts at the depot and
        immediately returns, so the tour should be just [depot, depot].
        This tests that the function handles an empty input without crashing.
        """
        tour = route_multistop_baseline(self.graph, self.depot, [])
        self.assertEqual(tour, [self.depot, self.depot])


# ===========================================================================
# Tests for route_multistop_ai()
# ===========================================================================

class TestAIRouting(unittest.TestCase):
    """
    Tests that verify the structural correctness of the AI routing method.

    The AI method uses A* travel time to select the next delivery stop.
    The same structural requirements apply as for the baseline: valid start
    and end at the depot, all stops visited exactly once, correct tour length.
    """

    def setUp(self):
        """Creates the test graph, delivery set, and edge cost function."""
        self.graph      = build_routing_test_graph()
        self.depot      = "Depot"
        self.deliveries = ["B", "D", "F"]
        self.traffic    = 1.5
        # Edge cost = travel time in minutes at traffic multiplier 1.5.
        self.cost_fn    = lambda edge: self.graph.travel_time_minutes(edge, self.traffic)

    def test_tour_starts_at_depot(self):
        """The tour must begin at the depot."""
        tour = route_multistop_ai(self.graph, self.depot, self.deliveries, self.cost_fn)
        self.assertEqual(tour[0], self.depot)

    def test_tour_ends_at_depot(self):
        """The tour must end at the depot after all deliveries."""
        tour = route_multistop_ai(self.graph, self.depot, self.deliveries, self.cost_fn)
        self.assertEqual(tour[-1], self.depot)

    def test_all_deliveries_visited(self):
        """Every delivery stop must appear in the AI tour."""
        tour = route_multistop_ai(self.graph, self.depot, self.deliveries, self.cost_fn)
        for stop in self.deliveries:
            self.assertIn(stop, tour)

    def test_each_delivery_visited_once(self):
        """No delivery stop should be visited more than once."""
        tour = route_multistop_ai(self.graph, self.depot, self.deliveries, self.cost_fn)
        for stop in self.deliveries:
            self.assertEqual(tour.count(stop), 1)

    def test_tour_length_correct(self):
        """Tour length must be exactly 1 + N + 1 where N is the number of deliveries."""
        tour         = route_multistop_ai(self.graph, self.depot, self.deliveries, self.cost_fn)
        expected_len = 1 + len(self.deliveries) + 1
        self.assertEqual(len(tour), expected_len)

    def test_single_delivery(self):
        """
        With a single delivery to F, the only possible tour is:
        [Depot, F, Depot]. The AI method should return this trivially.
        """
        tour = route_multistop_ai(self.graph, self.depot, ["F"], self.cost_fn)
        self.assertEqual(tour, [self.depot, "F", self.depot])

    def test_empty_deliveries(self):
        """
        With no deliveries, the AI tour should be [Depot, Depot].
        The while loop in route_multistop_ai immediately exits when
        the 'remaining' set is empty, and only the depot is added twice.
        """
        tour = route_multistop_ai(self.graph, self.depot, [], self.cost_fn)
        self.assertEqual(tour, [self.depot, self.depot])


# ===========================================================================
# Comparative tests: AI cost should not exceed baseline cost
# ===========================================================================

class TestRoutingComparison(unittest.TestCase):
    """
    Tests that compare the ACTUAL COST of tours planned by both methods.

    The AI method selects the next stop using real travel time (A*), which is
    more accurate information than the baseline's straight-line distance. On a
    well-connected graph, this should mean the AI tour costs no more than the
    baseline. The test uses a 1e-6 tolerance to allow for floating-point noise.

    Note: on certain degenerate graphs, a greedy strategy can be "tricked"
    into a suboptimal choice. This test uses the well-connected routing test
    graph where the AI should reliably match or beat the baseline.
    """

    def setUp(self):
        """Creates a larger delivery set for a more meaningful comparison."""
        self.graph      = build_routing_test_graph()
        self.depot      = "Depot"
        # Four delivery stops spread across the grid.
        self.deliveries = ["B", "E", "F", "C"]

    def _tour_cost(self, tour, cost_fn):
        """
        Helper method: computes the total A* travel cost for a given tour.

        For each consecutive pair of stops in the tour, we run A* to find
        the cheapest path and add its cost to the running total. This ensures
        we measure the true cost of the tour, not just a rough estimate.

        Parameters
        ----------
        tour : list of str
            Ordered node-name list for a delivery tour.
        cost_fn : callable
            Edge cost function (e.g. travel time in minutes).

        Returns
        -------
        float
            Total travel time in minutes for the complete tour.
        """
        total = 0.0
        h = lambda a, b: self.graph.heuristic_km(a, b)
        for i in range(len(tour) - 1):
            _, cost = a_star(self.graph, tour[i], tour[i + 1], cost_fn, h)
            total  += cost
        return total

    def test_ai_cost_not_worse_than_baseline(self):
        """
        Verifies that the AI method's total travel time is <= the baseline's
        total travel time on this graph.

        The AI method uses A* to evaluate the real road cost to each candidate
        stop before choosing, so it has strictly better information than the
        baseline (which only uses straight-line distance). On a connected grid
        with uniform edge lengths, this means the AI should find a tour at
        least as good as the baseline.

        The 1e-6 tolerance handles floating-point imprecision: if both methods
        happen to choose the same tour, their costs will be essentially equal
        but may differ by a tiny rounding error.
        """
        traffic  = 1.8
        cost_fn  = lambda edge: self.graph.travel_time_minutes(edge, traffic)

        baseline_tour = route_multistop_baseline(self.graph, self.depot, self.deliveries)
        ai_tour       = route_multistop_ai(      self.graph, self.depot, self.deliveries, cost_fn)

        b_cost = self._tour_cost(baseline_tour, cost_fn)
        a_cost = self._tour_cost(ai_tour, cost_fn)

        # AI cost must be <= baseline cost (allowing tiny float tolerance).
        self.assertLessEqual(a_cost, b_cost + 1e-6)


# ===========================================================================
# Test runner
# ===========================================================================

if __name__ == "__main__":
    unittest.main()
