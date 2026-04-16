"""
algorithms.py

This file contains path-finding algorithms used by the Smart Delivery Robot:

- Dijkstra: Finds shortest path using only known costs (no heuristic).
- A*: Finds shortest path using known costs + a heuristic estimate to guide search.

Both functions return:
- the path (list of node names from start to goal)
- the cost (total cost using the provided edge_cost_fn)
"""

# heapq is Python's built-in priority queue (min-heap).
# It always lets you efficiently pick the item with the SMALLEST value.
# We use it so the algorithm always explores the cheapest route first.
import heapq
from typing import Callable, Dict, List, Tuple

from graph import Graph, Edge


def reconstruct_path(prev: Dict[str, str], start: str, goal: str) -> List[str]:
    """
    Rebuilds the final route after a search algorithm finishes.

    prev stores: prev[node] = node_that_came_before_it
    We walk backwards from goal -> start, then reverse the list.
    """
    # Edge case: if start and goal are the same location, the path is just that one node.
    if start == goal:
        return [start]

    # If the goal was never reached (no path exists), return an empty list.
    if goal not in prev:
        return []

    path = []
    current = goal

    # Walk backwards: "how did we get to current?" until we reach the start.
    while current != start:
        path.append(current)
        current = prev[current]  # move to the node that led us here

    # Don't forget to include the starting node at the end (before reversing).
    path.append(start)

    # We built the path backwards (goal -> start), so flip it to get start -> goal.
    path.reverse()
    return path


def dijkstra(
    graph: Graph,
    start: str,
    goal: str,
    edge_cost_fn: Callable[[Edge], float]
) -> Tuple[List[str], float]:
    """
    Dijkstra's algorithm:
    - Always expands the next cheapest known node.
    - Guaranteed shortest path when all edge costs are non-negative.

    edge_cost_fn(edge) returns the "cost" of taking that edge.
    In our project, cost is usually travel time in minutes.
    """
    # Start every node with an "infinite" cost — meaning we haven't found a
    # path to it yet.  float("inf") is Python's way of saying "no known cost".
    distances: Dict[str, float] = {node: float("inf") for node in graph.nodes}

    # The cost to reach the starting node is 0 (we're already here).
    distances[start] = 0.0

    # prev tracks "which node did we come from?" so we can rebuild the path later.
    prev: Dict[str, str] = {}

    # The priority queue starts with just the starting node at cost 0.
    # Each entry is (cost, node_name).  heapq always pops the lowest cost first.
    pq: List[Tuple[float, str]] = [(0.0, start)]

    while pq:
        # Pop the node with the lowest known cost so far.
        current_cost, current_node = heapq.heappop(pq)

        # We may have added the same node to the queue multiple times with
        # different costs.  If the entry we just popped is outdated (a better
        # path was already found), skip it.
        if current_cost != distances[current_node]:
            continue

        # If we've reached the goal, we're done — no need to explore further.
        if current_node == goal:
            break

        # Look at every road leaving the current node.
        for edge in graph.edges[current_node]:
            # Calculate the total cost to reach edge.to via current_node.
            new_cost = current_cost + edge_cost_fn(edge)

            # Only update if this new route is cheaper than anything found before.
            if new_cost < distances[edge.to]:
                distances[edge.to] = new_cost
                prev[edge.to] = current_node  # remember we came from current_node
                heapq.heappush(pq, (new_cost, edge.to))

    # Return both the path (list of node names) and the total cost to reach goal.
    return reconstruct_path(prev, start, goal), distances[goal]


def a_star(
    graph: Graph,
    start: str,
    goal: str,
    edge_cost_fn: Callable[[Edge], float],
    heuristic_fn: Callable[[str, str], float],
) -> Tuple[List[str], float]:
    """
    A* algorithm:
    - g_score = real cost from start to a node
    - f_score = g_score + heuristic estimate to goal

    heuristic_fn(node, goal) should estimate remaining cost (e.g., straight-line distance).
    """
    # g_score is the actual travel cost we've found so far from start -> this node.
    # Initialise everything to infinity because we haven't explored anything yet.
    g_score: Dict[str, float] = {node: float("inf") for node in graph.nodes}
    g_score[start] = 0.0  # cost to reach the starting node is 0

    # f_score = g_score + heuristic.
    # It combines "how much have we spent?" with "how far do we still have to go?".
    # A* uses f_score to decide which node to explore next, steering the search
    # towards the goal faster than plain Dijkstra.
    f_score: Dict[str, float] = {node: float("inf") for node in graph.nodes}
    f_score[start] = heuristic_fn(start, goal)  # at start: only the estimate matters

    # prev tracks "which node did we come from?" — same as in Dijkstra.
    prev: Dict[str, str] = {}

    # Priority queue sorted by f_score (lowest estimated total cost first).
    pq: List[Tuple[float, str]] = [(f_score[start], start)]

    while pq:
        # Pop the node that looks cheapest when combining real cost + estimate.
        # We use _ for the f_score value because we don't need it here.
        _, current = heapq.heappop(pq)

        # We've arrived at the goal — stop searching.
        if current == goal:
            break

        # Explore every road leaving the current node.
        for edge in graph.edges[current]:
            # tentative_g = "what would the cost be if we go through current?"
            tentative_g = g_score[current] + edge_cost_fn(edge)

            # Only update if this path is better than anything we've seen before.
            if tentative_g < g_score[edge.to]:
                prev[edge.to] = current  # record how we got here
                g_score[edge.to] = tentative_g

                # Update f_score: real cost so far + estimated cost remaining.
                f_score[edge.to] = tentative_g + heuristic_fn(edge.to, goal)

                # Push the updated estimate onto the priority queue.
                heapq.heappush(pq, (f_score[edge.to], edge.to))

    # Return the path and the actual (not estimated) total cost.
    return reconstruct_path(prev, start, goal), g_score[goal]
