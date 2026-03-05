"""
algorithms.py

This file contains path-finding algorithms used by the Smart Delivery Robot:

- Dijkstra: Finds shortest path using only known costs (no heuristic).
- A*: Finds shortest path using known costs + a heuristic estimate to guide search.

Both functions return:
- the path (list of node names from start to goal)
- the cost (total cost using the provided edge_cost_fn)
"""

import heapq
from typing import Callable, Dict, List, Tuple

from graph import Graph, Edge


def reconstruct_path(prev: Dict[str, str], start: str, goal: str) -> List[str]:
    """
    Rebuilds the final route after a search algorithm finishes.

    prev stores: prev[node] = node_that_came_before_it
    We walk backwards from goal -> start, then reverse the list.
    """
    if start == goal:
        return [start]
    if goal not in prev:
        return []

    path = []
    current = goal
    while current != start:
        path.append(current)
        current = prev[current]
    path.append(start)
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
    distances: Dict[str, float] = {node: float("inf") for node in graph.nodes}
    distances[start] = 0.0

    prev: Dict[str, str] = {}
    pq: List[Tuple[float, str]] = [(0.0, start)]  # (cost, node)

    while pq:
        current_cost, current_node = heapq.heappop(pq)

        # Skip old queue entries (common technique)
        if current_cost != distances[current_node]:
            continue

        if current_node == goal:
            break

        for edge in graph.edges[current_node]:
            new_cost = current_cost + edge_cost_fn(edge)
            if new_cost < distances[edge.to]:
                distances[edge.to] = new_cost
                prev[edge.to] = current_node
                heapq.heappush(pq, (new_cost, edge.to))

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
    g_score: Dict[str, float] = {node: float("inf") for node in graph.nodes}
    g_score[start] = 0.0

    f_score: Dict[str, float] = {node: float("inf") for node in graph.nodes}
    f_score[start] = heuristic_fn(start, goal)

    prev: Dict[str, str] = {}
    pq: List[Tuple[float, str]] = [(f_score[start], start)]  # (estimated_total_cost, node)

    while pq:
        _, current = heapq.heappop(pq)

        if current == goal:
            break

        for edge in graph.edges[current]:
            tentative_g = g_score[current] + edge_cost_fn(edge)

            if tentative_g < g_score[edge.to]:
                prev[edge.to] = current
                g_score[edge.to] = tentative_g
                f_score[edge.to] = tentative_g + heuristic_fn(edge.to, goal)
                heapq.heappush(pq, (f_score[edge.to], edge.to))

    return reconstruct_path(prev, start, goal), g_score[goal]