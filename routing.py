"""
routing.py
==========

This file solves the multi-stop delivery ordering problem: given a starting
depot and a list of delivery locations, in what order should the robot visit
them to minimise total travel cost?

This is a simplified version of the famous Travelling Salesman Problem (TSP),
which in general is NP-hard — no efficient algorithm is known that guarantees
finding the absolute optimal order for large numbers of stops. Instead, we use
greedy heuristics that make a locally good choice at each step. These do not
always find the globally optimal order, but they are fast and produce good
results in practice.

Two strategies are implemented and compared:

1. BASELINE — Nearest Neighbour by Straight-Line Distance
   At each step, pick the unvisited delivery stop that is geometrically closest
   to the current location, measured by Euclidean distance (straight line on the
   map, ignoring all roads). This is the simplest possible greedy strategy. It
   is easy to compute, requires no pathfinding, and gives a reasonable result in
   most cases. However, it ignores road structure, speed limits, and traffic —
   a stop that looks close on the map might actually require a slow, winding
   detour through residential streets.

2. AI ROUTING — Nearest Neighbour by A* Travel Time
   At each step, run A* from the current location to every remaining unvisited
   stop, computing the real road-network travel time (including current traffic
   congestion). Then choose the stop with the lowest actual travel time. This is
   a greedy strategy guided by real road costs rather than straight-line geometry,
   so it naturally accounts for road speed, route complexity, and traffic levels.

Both strategies are "greedy nearest-neighbour" algorithms: they never backtrack
or reconsider past choices. The difference lies in what "nearest" means:
geometry (baseline) vs. road-network travel time (AI).

Note: the full optimal multi-stop order would require trying all permutations
(n! possibilities), which is impractical for more than ~10 stops. A real-world
system would use more advanced techniques like dynamic programming (Held-Karp
algorithm), branch-and-bound, or meta-heuristics like simulated annealing.
"""

from typing import Callable, List

from graph import Graph, Edge
from algorithms import a_star


# ---------------------------------------------------------------------------
# Baseline routing: greedy by straight-line distance
# ---------------------------------------------------------------------------

def route_multistop_baseline(graph: Graph, depot: str, deliveries: List[str]) -> List[str]:
    """
    Plans a delivery tour using the simplest greedy strategy: always go next
    to whichever unvisited stop is geometrically closest to the current position.

    The algorithm works as follows:
        1. Start at the depot.
        2. Among all unvisited delivery stops, find the one with the smallest
           straight-line distance from the current position (using graph.heuristic_km).
        3. Move to that stop, mark it as visited, and repeat from step 2.
        4. After all stops are visited, return to the depot.

    Straight-line distance is used as a proxy for "closeness". This is fast
    to compute (just a square-root calculation) but can lead to suboptimal
    routes when roads are not direct — for example, two locations that are
    geometrically close might be separated by a river or motorway, requiring
    a long detour.

    Parameters
    ----------
    graph : Graph
        The road network (used for its heuristic_km method to measure distance).
    depot : str
        The name of the starting and ending location (e.g. "Depot", "Waterloo").
    deliveries : List[str]
        The list of node names that need to be visited (in any order).

    Returns
    -------
    List[str]
        An ordered list of node names representing the full tour, starting and
        ending at the depot. The depot appears as both the first and last element.
        Example: ["Depot", "A", "C", "B", "Depot"]
    """
    # remaining is a set of delivery stops we still need to visit. We use a
    # set (rather than a list) because removing an item from a set is O(1),
    # while removing from a list is O(n). At each step we remove the chosen
    # stop to mark it as done.
    remaining = set(deliveries)

    # tour holds the ordered sequence of locations the robot will visit.
    # We start at the depot, so it is the first element.
    tour = [depot]

    # current tracks where the robot is right now. It starts at the depot and
    # updates to the most recently visited stop after each delivery.
    current = depot

    # Keep looping until every delivery stop has been visited.
    while remaining:
        # min() finds the element of 'remaining' that minimises the key function.
        # The key function is a lambda: for each candidate stop n, return its
        # straight-line distance from the current position.
        # So next_stop will be whichever unvisited stop is geometrically closest.
        next_stop = min(remaining, key=lambda n: graph.heuristic_km(current, n))

        # Add the chosen stop to our route and mark it as delivered.
        tour.append(next_stop)
        remaining.remove(next_stop)

        # Update current position: the robot has now moved to next_stop.
        current = next_stop

    # All deliveries are done. The robot must return to the depot to complete
    # the round trip. Append the depot as the final destination.
    tour.append(depot)
    return tour


# ---------------------------------------------------------------------------
# AI routing: greedy by A* travel time
# ---------------------------------------------------------------------------

def route_multistop_ai(
    graph: Graph,
    depot: str,
    deliveries: List[str],
    edge_cost_fn: Callable[[Edge], float]
) -> List[str]:
    """
    Plans a delivery tour using a smarter greedy strategy: always go next to
    whichever unvisited stop can be reached in the least time via real roads,
    as computed by the A* shortest-path algorithm.

    The algorithm works as follows:
        1. Start at the depot.
        2. Run A* from the current position to EVERY unvisited delivery stop,
           computing the real travel time (including road speeds and traffic).
        3. Choose the stop with the lowest A* cost (shortest travel time).
        4. Move to that stop, mark it as visited, and repeat from step 2.
        5. After all stops are visited, return to the depot.

    This is computationally more expensive than the baseline because it runs
    A* once for each remaining stop at every decision point (O(n^2) A* calls
    in total for n delivery stops). However, it makes far better decisions
    because it considers the actual road network rather than straight-line
    proximity. Two locations that are geometrically close but separated by
    heavy traffic or slow residential streets will be correctly penalised.

    Parameters
    ----------
    graph : Graph
        The road network to search (provides nodes, edges, and heuristic_km).
    depot : str
        The name of the starting and ending location.
    deliveries : List[str]
        The list of node names that need to be visited (in any order).
    edge_cost_fn : Callable[[Edge], float]
        A function that returns the cost of traversing a given edge. Typically
        this computes travel time in minutes, factoring in traffic congestion.

    Returns
    -------
    List[str]
        An ordered list of node names representing the full tour, starting and
        ending at the depot.
        Example: ["Depot", "C", "A", "B", "Depot"]
    """
    # Same setup as the baseline: a set of remaining stops and a growing tour list.
    remaining = set(deliveries)
    tour = [depot]
    current = depot

    # Continue selecting stops until all deliveries are complete.
    while remaining:
        # We will try every remaining stop as a candidate for the next visit
        # and remember which one was cheapest to reach.
        best_stop = None            # name of the cheapest candidate found so far
        best_cost = float("inf")   # cost of reaching best_stop (starts at infinity)

        # Evaluate each unvisited stop by running a full A* search to it.
        for candidate in remaining:
            # Run A* from the current position to this candidate stop.
            # edge_cost_fn encodes the travel time including current traffic.
            # heuristic_fn uses the straight-line distance as an admissible
            # lower-bound estimate to guide the search efficiently.
            _, cost = a_star(
                graph=graph,
                start=current,
                goal=candidate,
                edge_cost_fn=edge_cost_fn,
                heuristic_fn=lambda a, b: graph.heuristic_km(a, b)
            )

            # If this candidate is cheaper to reach than any we have seen so
            # far this round, update our best choice.
            if cost < best_cost:
                best_cost = cost
                best_stop = candidate

        # best_stop is now the unvisited stop reachable in the least time.
        # Visit it next and mark it as delivered.
        tour.append(best_stop)
        remaining.remove(best_stop)

        # Move the robot's current position to the stop just visited.
        current = best_stop

    # All deliveries complete. Return to the depot to finish the tour.
    tour.append(depot)
    return tour
