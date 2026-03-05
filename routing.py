"""
routing.py

This file decides the ORDER of multiple deliveries (multi-stop routing).

We implement two approaches:

1) route_multistop_baseline:
   - Simple "nearest by straight-line distance" choice.
   - Ignores traffic and road speeds.
   - Represents a basic non-smart planning method.

2) route_multistop_ai:
   - Chooses next stop based on the cheapest real travel cost using A*.
   - Uses the edge_cost function (e.g., travel time with traffic).
   - Represents the smarter AI-based route selection.
"""

from typing import Callable, List

from graph import Graph, Edge
from algorithms import a_star


def route_multistop_baseline(graph: Graph, depot: str, deliveries: List[str]) -> List[str]:
    """
    Baseline route:
    - Start at depot
    - Always pick next delivery that is closest by straight-line distance
    - Return to depot at the end
    """
    remaining = set(deliveries)
    tour = [depot]
    current = depot

    while remaining:
        next_stop = min(remaining, key=lambda n: graph.heuristic_km(current, n))
        tour.append(next_stop)
        remaining.remove(next_stop)
        current = next_stop

    tour.append(depot)
    return tour


def route_multistop_ai(
    graph: Graph,
    depot: str,
    deliveries: List[str],
    edge_cost_fn: Callable[[Edge], float]
) -> List[str]:
    """
    AI route:
    - Start at depot
    - For each step, test each remaining delivery
    - Use A* to estimate the real travel cost to each candidate
    - Pick the candidate with the smallest travel cost
    - Return to depot at the end
    """
    remaining = set(deliveries)
    tour = [depot]
    current = depot

    while remaining:
        best_stop = None
        best_cost = float("inf")

        for candidate in remaining:
            _, cost = a_star(
                graph=graph,
                start=current,
                goal=candidate,
                edge_cost_fn=edge_cost_fn,
                heuristic_fn=lambda a, b: graph.heuristic_km(a, b)
            )

            if cost < best_cost:
                best_cost = cost
                best_stop = candidate

        tour.append(best_stop)
        remaining.remove(best_stop)
        current = best_stop

    tour.append(depot)
    return tour