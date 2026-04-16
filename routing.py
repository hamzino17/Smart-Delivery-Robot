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
    # remaining is the set of stops we still need to visit.
    # Using a set makes it easy to remove a stop once it's been visited.
    remaining = set(deliveries)

    # tour is the ordered list of places we visit, starting at the depot.
    tour = [depot]
    current = depot  # we start our journey at the depot

    # Keep choosing the next stop until every delivery has been made.
    while remaining:
        # Pick the unvisited stop that is closest to our current position
        # using straight-line (crow-flies) distance.
        # min(..., key=...) returns the item with the smallest key value.
        next_stop = min(remaining, key=lambda n: graph.heuristic_km(current, n))

        tour.append(next_stop)       # add it to our route
        remaining.remove(next_stop)  # mark it as done
        current = next_stop          # move to that location

    # After all deliveries, return to the depot.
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
    # Same setup as the baseline: track unvisited stops and build a tour list.
    remaining = set(deliveries)
    tour = [depot]
    current = depot

    # Keep going until all deliveries are done.
    while remaining:
        best_stop = None          # the best next stop found so far
        best_cost = float("inf")  # infinity means "no best yet"

        # Try every unvisited stop and see which one is cheapest to reach with A*.
        for candidate in remaining:
            # Run A* from our current position to this candidate stop.
            # edge_cost_fn factors in real road speeds and current traffic.
            _, cost = a_star(
                graph=graph,
                start=current,
                goal=candidate,
                edge_cost_fn=edge_cost_fn,
                heuristic_fn=lambda a, b: graph.heuristic_km(a, b)
            )

            # If this candidate is cheaper than the best we've seen, update.
            if cost < best_cost:
                best_cost = cost
                best_stop = candidate

        # Go to the cheapest candidate next.
        tour.append(best_stop)
        remaining.remove(best_stop)
        current = best_stop  # we are now at best_stop

    # Return to base after all deliveries.
    tour.append(depot)
    return tour
