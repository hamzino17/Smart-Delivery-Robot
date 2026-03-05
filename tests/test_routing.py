"""
test_routing.py

Unit tests for the multi-stop routing functions (routing.py).

Tests cover:
  - Baseline route starts and ends at depot
  - AI route starts and ends at depot
  - All deliveries are visited exactly once
  - Both methods return valid tours on the demo graph
  - AI route cost is less than or equal to baseline on traffic-heavy scenarios
"""

import sys
import os
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from graph import Graph
from routing import route_multistop_baseline, route_multistop_ai
from algorithms import a_star


# ---------------------------------------------------------------------------
# Helper: build a connected city for routing tests
# ---------------------------------------------------------------------------

def build_routing_test_graph() -> Graph:
    """
    Grid graph for routing tests.

        Depot -- A -- B
          |      |    |
          C -- D -- E -- F

    All edges are undirected with speed 50 km/h.
    """
    g = Graph()
    g.add_node("Depot", 0, 0)
    g.add_node("A",     2, 0)
    g.add_node("B",     4, 0)
    g.add_node("C",     0, 2)
    g.add_node("D",     2, 2)
    g.add_node("E",     4, 2)
    g.add_node("F",     6, 2)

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


# ---------------------------------------------------------------------------
# Tests for baseline routing
# ---------------------------------------------------------------------------

class TestBaselineRouting(unittest.TestCase):

    def setUp(self):
        self.graph = build_routing_test_graph()
        self.depot = "Depot"
        self.deliveries = ["B", "D", "F"]

    def test_tour_starts_at_depot(self):
        tour = route_multistop_baseline(self.graph, self.depot, self.deliveries)
        self.assertEqual(tour[0], self.depot)

    def test_tour_ends_at_depot(self):
        tour = route_multistop_baseline(self.graph, self.depot, self.deliveries)
        self.assertEqual(tour[-1], self.depot)

    def test_all_deliveries_visited(self):
        tour = route_multistop_baseline(self.graph, self.depot, self.deliveries)
        for stop in self.deliveries:
            self.assertIn(stop, tour)

    def test_each_delivery_visited_once(self):
        tour = route_multistop_baseline(self.graph, self.depot, self.deliveries)
        # Depot appears at start and end; others should appear exactly once
        for stop in self.deliveries:
            self.assertEqual(tour.count(stop), 1)

    def test_tour_length_correct(self):
        tour = route_multistop_baseline(self.graph, self.depot, self.deliveries)
        # depot + N deliveries + return to depot
        expected_len = 1 + len(self.deliveries) + 1
        self.assertEqual(len(tour), expected_len)

    def test_single_delivery(self):
        tour = route_multistop_baseline(self.graph, self.depot, ["B"])
        self.assertEqual(tour, [self.depot, "B", self.depot])

    def test_empty_deliveries(self):
        tour = route_multistop_baseline(self.graph, self.depot, [])
        self.assertEqual(tour, [self.depot, self.depot])


# ---------------------------------------------------------------------------
# Tests for AI routing
# ---------------------------------------------------------------------------

class TestAIRouting(unittest.TestCase):

    def setUp(self):
        self.graph = build_routing_test_graph()
        self.depot = "Depot"
        self.deliveries = ["B", "D", "F"]
        self.traffic = 1.5
        self.cost_fn = lambda edge: self.graph.travel_time_minutes(edge, self.traffic)

    def test_tour_starts_at_depot(self):
        tour = route_multistop_ai(self.graph, self.depot, self.deliveries, self.cost_fn)
        self.assertEqual(tour[0], self.depot)

    def test_tour_ends_at_depot(self):
        tour = route_multistop_ai(self.graph, self.depot, self.deliveries, self.cost_fn)
        self.assertEqual(tour[-1], self.depot)

    def test_all_deliveries_visited(self):
        tour = route_multistop_ai(self.graph, self.depot, self.deliveries, self.cost_fn)
        for stop in self.deliveries:
            self.assertIn(stop, tour)

    def test_each_delivery_visited_once(self):
        tour = route_multistop_ai(self.graph, self.depot, self.deliveries, self.cost_fn)
        for stop in self.deliveries:
            self.assertEqual(tour.count(stop), 1)

    def test_tour_length_correct(self):
        tour = route_multistop_ai(self.graph, self.depot, self.deliveries, self.cost_fn)
        expected_len = 1 + len(self.deliveries) + 1
        self.assertEqual(len(tour), expected_len)

    def test_single_delivery(self):
        tour = route_multistop_ai(self.graph, self.depot, ["F"], self.cost_fn)
        self.assertEqual(tour, [self.depot, "F", self.depot])

    def test_empty_deliveries(self):
        tour = route_multistop_ai(self.graph, self.depot, [], self.cost_fn)
        self.assertEqual(tour, [self.depot, self.depot])


# ---------------------------------------------------------------------------
# Comparative tests: AI should produce a cost <= baseline in most cases
# ---------------------------------------------------------------------------

class TestRoutingComparison(unittest.TestCase):

    def setUp(self):
        self.graph = build_routing_test_graph()
        self.depot = "Depot"
        self.deliveries = ["B", "E", "F", "C"]

    def _tour_cost(self, tour, cost_fn):
        total = 0.0
        h = lambda a, b: self.graph.heuristic_km(a, b)
        for i in range(len(tour) - 1):
            _, cost = a_star(self.graph, tour[i], tour[i + 1], cost_fn, h)
            total += cost
        return total

    def test_ai_cost_not_worse_than_baseline(self):
        """
        On a fully connected grid the AI A*-greedy approach should find a
        route with cost <= the naive nearest-neighbour baseline.
        (If equal, both found the same optimal tour — that is also valid.)
        """
        traffic = 1.8
        cost_fn = lambda edge: self.graph.travel_time_minutes(edge, traffic)

        baseline_tour = route_multistop_baseline(self.graph, self.depot, self.deliveries)
        ai_tour = route_multistop_ai(self.graph, self.depot, self.deliveries, cost_fn)

        b_cost = self._tour_cost(baseline_tour, cost_fn)
        a_cost = self._tour_cost(ai_tour, cost_fn)

        self.assertLessEqual(a_cost, b_cost + 1e-6)  # allow tiny float tolerance


if __name__ == "__main__":
    unittest.main()
