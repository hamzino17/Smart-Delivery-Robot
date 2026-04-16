"""
algorithms.py
=============

This file contains the two shortest-path algorithms used by the Smart Delivery
Robot to find the cheapest route between any two locations in the road network:

  1. Dijkstra's Algorithm
     Invented by Dutch computer scientist Edsger Dijkstra in 1956, this algorithm
     guarantees finding the minimum-cost path between a start node and every other
     reachable node in the graph, provided all edge costs are non-negative.
     It works by systematically expanding the cheapest frontier node until the
     goal is reached.

  2. A* (A-Star) Algorithm
     A* is an informed extension of Dijkstra's algorithm. Where Dijkstra explores
     nodes purely based on their known cost from the start, A* combines the known
     cost (called g_score) with a heuristic estimate of the remaining cost to the
     goal (called h_score). The combined value f_score = g_score + h_score guides
     the search towards the goal more directly, often exploring far fewer nodes
     than Dijkstra while still guaranteeing an optimal result — as long as the
     heuristic never overestimates the true remaining cost (i.e. it is "admissible").

In this project:
  - The edge cost function computes travel time in minutes for each road segment,
    taking into account road length, speed limit, and current traffic congestion.
  - The heuristic function uses the straight-line (Euclidean) distance between
    two nodes, which is always an admissible underestimate of road travel time.

Both algorithms return:
  - path  : a list of node names from start to goal (inclusive)
  - cost  : the total accumulated cost along that path

Key data structure — the min-heap priority queue:
    Python's heapq module provides a min-heap, which is a binary tree where the
    smallest value always sits at the root. heapq.heappush() inserts a new item
    in O(log n) time, and heapq.heappop() removes and returns the smallest item
    in O(log n) time. We use the priority queue to always process the node with
    the lowest known cost (Dijkstra) or lowest estimated total cost (A*) next,
    which is what makes these algorithms guarantee optimality.
"""

import heapq
from typing import Callable, Dict, List, Tuple

from graph import Graph, Edge


# ---------------------------------------------------------------------------
# Path reconstruction helper
# ---------------------------------------------------------------------------

def reconstruct_path(prev: Dict[str, str], start: str, goal: str) -> List[str]:
    """
    Rebuilds the sequence of node names that forms the shortest path from
    start to goal, using the 'previous node' map recorded during the search.

    During Dijkstra and A*, every time we find a cheaper way to reach a node,
    we record which node we came from in the 'prev' dictionary:
        prev[node] = the_node_we_came_from_to_reach_node

    After the search finishes, we can trace the path backwards from the goal
    to the start by repeatedly looking up prev[current], then reverse the
    resulting list to get the correct start-to-goal order.

    Parameters
    ----------
    prev : dict
        Maps each visited node to the node that preceded it on the cheapest
        path found so far. Built up during the main search loop.
    start : str
        The node where the journey begins.
    goal : str
        The node we are trying to reach.

    Returns
    -------
    list of str
        The nodes visited in order from start to goal (both inclusive).
        Returns [start] if start == goal.
        Returns [] if the goal was never reached (disconnected graph).
    """
    # Special case: if the start and goal are the same location, the robot
    # is already at its destination. Return a one-element list immediately.
    if start == goal:
        return [start]

    # If the goal does not appear in prev, it was never visited during the
    # search. This means there is no path from start to goal in the graph
    # (the graph is disconnected, or the goal is unreachable). Return empty.
    if goal not in prev:
        return []

    # Trace backwards from the goal to the start. We start at the goal and
    # repeatedly ask "which node did we come from to reach here?" until we
    # arrive back at the start node.
    path = []
    current = goal

    while current != start:
        path.append(current)
        current = prev[current]   # move one step closer to the start

    # Add the start node itself (the while loop stops before appending it).
    path.append(start)

    # The list was built in reverse order (goal -> start), so flip it to get
    # the correct chronological order (start -> goal).
    path.reverse()
    return path


# ---------------------------------------------------------------------------
# Dijkstra's Algorithm
# ---------------------------------------------------------------------------

def dijkstra(
    graph: Graph,
    start: str,
    goal: str,
    edge_cost_fn: Callable[[Edge], float]
) -> Tuple[List[str], float]:
    """
    Finds the lowest-cost path from start to goal using Dijkstra's algorithm.

    How Dijkstra's algorithm works
    --------------------------------
    Dijkstra maintains a table of the best-known cost to reach every node
    (initialised to infinity) and a priority queue of nodes to explore next,
    sorted by their best-known cost. The algorithm repeatedly:

        1. Pops the node with the lowest known cost from the priority queue.
        2. If that node is the goal, we are done.
        3. Otherwise, examines every road leaving that node. For each
           neighbouring node, computes the cost of reaching it via the
           current node. If this cost is lower than whatever was previously
           recorded, it updates the table and adds the neighbour to the queue.

    Because we always process the cheapest node next (guaranteed by the
    priority queue), the first time we pop the goal from the queue, we have
    already found the cheapest possible path to it.

    Guaranteed optimality: Dijkstra is guaranteed to find the optimal path as
    long as all edge costs are non-negative. If any edge had a negative cost,
    the algorithm could fail because it assumes that once a node is settled its
    cost cannot decrease further.

    Parameters
    ----------
    graph : Graph
        The road network to search.
    start : str
        The node name where the search begins.
    goal : str
        The node name we want to reach.
    edge_cost_fn : Callable[[Edge], float]
        A function that takes an Edge and returns its numeric cost.
        In this project, cost is typically travel time in minutes.

    Returns
    -------
    (path, cost) : (List[str], float)
        path  — the ordered list of node names from start to goal.
        cost  — the total accumulated cost of that path.
                Returns float("inf") if goal is unreachable.
    """
    # Initialise every node's best-known cost to positive infinity, meaning
    # we have not yet found any path to any of them. We will update these
    # values as cheaper routes are discovered.
    distances: Dict[str, float] = {node: float("inf") for node in graph.nodes}

    # The cost to reach the starting node is zero — we are already there.
    distances[start] = 0.0

    # prev records the predecessor of each node on the cheapest path found
    # so far. Used by reconstruct_path() to trace the route at the end.
    prev: Dict[str, str] = {}

    # The priority queue begins with just the start node at cost 0.
    # Each entry is a (cost, node_name) tuple. heapq compares tuples
    # element-by-element, so the entry with the smallest cost is popped first.
    pq: List[Tuple[float, str]] = [(0.0, start)]

    while pq:
        # Pop the entry with the lowest cost from the priority queue.
        # current_cost is the best-known cost to reach current_node.
        current_cost, current_node = heapq.heappop(pq)

        # Lazy deletion: when we discover a cheaper path to a node, we push
        # the new cost onto the queue WITHOUT removing the old entry. This
        # means the queue may contain outdated entries with higher costs.
        # We detect this by comparing the popped cost to the current best:
        # if they differ, this entry is stale and we skip it.
        if current_cost != distances[current_node]:
            continue

        # If we just popped the goal, the shortest path to it is now known.
        # Because the priority queue always pops the lowest cost first, the
        # very first time we pop the goal is guaranteed to be its optimal cost.
        if current_node == goal:
            break

        # Explore every road leaving the current node.
        for edge in graph.edges[current_node]:
            # Compute the total cost of reaching edge.to by going through
            # current_node: add the cost of the edge we are about to traverse
            # to the cost we already paid to get to current_node.
            new_cost = current_cost + edge_cost_fn(edge)

            # Only update if this newly discovered route is strictly cheaper
            # than whatever we had previously recorded for this neighbour.
            if new_cost < distances[edge.to]:
                distances[edge.to] = new_cost

                # Record that the cheapest way to reach edge.to is via current_node.
                prev[edge.to] = current_node

                # Push the neighbour with its updated (lower) cost onto the queue.
                # The old entry for edge.to (if any) will be discarded by the
                # lazy deletion check above when it is eventually popped.
                heapq.heappush(pq, (new_cost, edge.to))

    # Reconstruct and return the path from start to goal, along with the total cost.
    # If goal was unreachable, distances[goal] is still float("inf").
    return reconstruct_path(prev, start, goal), distances[goal]


# ---------------------------------------------------------------------------
# A* Algorithm
# ---------------------------------------------------------------------------

def a_star(
    graph: Graph,
    start: str,
    goal: str,
    edge_cost_fn: Callable[[Edge], float],
    heuristic_fn: Callable[[str, str], float],
) -> Tuple[List[str], float]:
    """
    Finds the lowest-cost path from start to goal using the A* algorithm.

    How A* improves on Dijkstra
    ----------------------------
    Dijkstra expands nodes in pure order of their known cost from the start.
    This means it explores in all directions equally, like a flood filling
    outward from the start point. On a large graph, this wastes time exploring
    nodes that are in completely the wrong direction.

    A* adds a heuristic estimate h(node) that guesses how far node is from
    the goal. By combining the real cost so far (g_score) with this estimate
    (h_score), we get a priority score f_score = g_score + h_score that
    steers the search towards the goal. Nodes that are already expensive AND
    seem far from the goal get deprioritised; nodes that are cheap AND seem
    close to the goal get explored first.

    The key requirement is that h(node) must be ADMISSIBLE — it must never
    overestimate the true remaining cost. In this project, the heuristic is
    the straight-line (Euclidean) distance, which is always less than or equal
    to any real road distance. This guarantees A* finds the optimal path.

    Score definitions
    -----------------
    g_score[node] = actual cost paid so far to reach 'node' from 'start'.
    h_score(node) = heuristic estimate of remaining cost from 'node' to 'goal'.
    f_score[node] = g_score[node] + h_score(node).
                    Nodes with low f_score are explored first (cheapest+closest).

    Parameters
    ----------
    graph : Graph
        The road network to search.
    start : str
        The node name where the search begins.
    goal : str
        The node name we want to reach.
    edge_cost_fn : Callable[[Edge], float]
        A function that returns the cost of traversing a given edge.
    heuristic_fn : Callable[[str, str], float]
        A function that estimates the remaining cost from any node to the goal.
        Must be admissible (never overestimate the true cost).

    Returns
    -------
    (path, cost) : (List[str], float)
        path  — the ordered list of node names from start to goal.
        cost  — the total real (g_score) cost of that path.
                Returns float("inf") if goal is unreachable.
    """
    # g_score stores the best-known REAL cost from start to each node.
    # Initialised to infinity; updated as cheaper paths are discovered.
    g_score: Dict[str, float] = {node: float("inf") for node in graph.nodes}
    g_score[start] = 0.0   # it costs nothing to be at the start

    # f_score = g_score + heuristic. This is the value the priority queue sorts by.
    # At the start node: f = 0 + heuristic(start, goal).
    # For all other nodes: f = infinity (not yet discovered).
    f_score: Dict[str, float] = {node: float("inf") for node in graph.nodes}
    f_score[start] = heuristic_fn(start, goal)

    # prev records the predecessor of each node on the cheapest path so far.
    # Same role as in Dijkstra; used by reconstruct_path() at the end.
    prev: Dict[str, str] = {}

    # Priority queue sorted by f_score (lowest f_score explored first).
    # Each entry: (f_score_value, node_name).
    pq: List[Tuple[float, str]] = [(f_score[start], start)]

    while pq:
        # Pop the node with the lowest f_score — the most promising candidate
        # (both cheapest real cost AND closest heuristic estimate to the goal).
        # We use _ to discard the f_score value; we only need the node name.
        _, current = heapq.heappop(pq)

        # If we just popped the goal, the optimal path has been found.
        # Return immediately — no need to explore any further.
        if current == goal:
            break

        # Examine every road leaving the current node.
        for edge in graph.edges[current]:
            # tentative_g is the g_score we would get for edge.to if we
            # travel from 'current' along this edge. It is the accumulated
            # real cost to reach current, plus the cost of this specific edge.
            tentative_g = g_score[current] + edge_cost_fn(edge)

            # Only update if this newly found path to edge.to is cheaper than
            # any previously discovered path to it. This ensures g_score always
            # holds the best (lowest) real cost we have found so far.
            if tentative_g < g_score[edge.to]:
                # Record that the cheapest way to reach edge.to is via 'current'.
                prev[edge.to] = current

                # Update the real cost for edge.to.
                g_score[edge.to] = tentative_g

                # Update the estimated total cost: real cost so far + heuristic.
                # This is what drives the search towards the goal efficiently.
                f_score[edge.to] = tentative_g + heuristic_fn(edge.to, goal)

                # Push the updated estimate onto the priority queue.
                # If edge.to was already in the queue with a higher f_score,
                # this new entry will be processed first and the old one
                # will naturally be ignored (since g_score won't improve further).
                heapq.heappush(pq, (f_score[edge.to], edge.to))

    # Return the reconstructed path and the REAL cost (g_score), not the estimate.
    # g_score[goal] is float("inf") if the goal was never reached.
    return reconstruct_path(prev, start, goal), g_score[goal]
