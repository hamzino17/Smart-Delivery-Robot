"""
evaluation.py

Evaluation module for the Smart Delivery Robot.

Runs a series of trials comparing:
  - Baseline routing (straight-line nearest-neighbour)
  - AI routing (A* with traffic-aware travel time)

Outputs a summary table of results including:
  - Average total travel time
  - Time saved by AI vs baseline
  - Percentage improvement
  - Number of trials where AI was faster

This module addresses the project objective of measuring and comparing
route efficiency between the two approaches.
"""

import random
import statistics  # Python's built-in module for mean, stdev, etc.

from graph import Graph
from routing import route_multistop_baseline, route_multistop_ai
from algorithms import a_star


# ---------------------------------------------------------------------------
# Helper: cost of a full tour
# ---------------------------------------------------------------------------

def compute_tour_cost(
    graph: Graph,
    tour: list,
    edge_cost_fn
) -> float:
    """
    Computes the total cost (travel time in minutes) for a given tour.

    The tour is a list of node names in visit order, e.g.:
        ["Depot", "A", "C", "B", "Depot"]

    For each consecutive pair (from_node, to_node), the cheapest path cost
    found by A* is used.
    """
    total = 0.0

    # Lambda shorthand: heuristic_fn(a, b) returns the straight-line distance.
    heuristic_fn = lambda a, b: graph.heuristic_km(a, b)

    # Loop through each consecutive pair of stops in the tour.
    # range(len(tour) - 1) gives indices 0, 1, 2, ... up to the second-to-last.
    for i in range(len(tour) - 1):
        start = tour[i]
        goal = tour[i + 1]

        # Use A* to find the cheapest actual path between these two stops.
        # We only care about the cost (second return value), not the path itself.
        _, cost = a_star(
            graph=graph,
            start=start,
            goal=goal,
            edge_cost_fn=edge_cost_fn,
            heuristic_fn=heuristic_fn,
        )
        total += cost  # add this leg's cost to the running total

    return total


# ---------------------------------------------------------------------------
# Build evaluation city (expanded compared to the demo)
# ---------------------------------------------------------------------------

def build_evaluation_city() -> Graph:
    """
    Builds a more detailed city graph for evaluation purposes.
    This uses a grid-like layout representative of an urban delivery area.
    """
    g = Graph()

    # Nodes arranged roughly in a 4x3 grid.
    # Each tuple is (name, x_position, y_position).
    locations = [
        ("Depot", 0, 0),
        ("A",     2, 0),
        ("B",     4, 0),
        ("C",     6, 0),
        ("D",     0, 2),
        ("E",     2, 2),
        ("F",     4, 2),
        ("G",     6, 2),
        ("H",     0, 4),
        ("I",     2, 4),
        ("J",     4, 4),
        ("K",     6, 4),
    ]
    for name, x, y in locations:
        g.add_node(name, x, y)

    # Horizontal roads (left-right connections along the same row).
    roads_h = [
        ("Depot", "A", 2, 40, "residential"),
        ("A",     "B", 2, 50, "A-road"),
        ("B",     "C", 2, 50, "A-road"),
        ("D",     "E", 2, 35, "B-road"),
        ("E",     "F", 2, 45, "B-road"),
        ("F",     "G", 2, 40, "B-road"),
        ("H",     "I", 2, 30, "residential"),
        ("I",     "J", 2, 40, "residential"),
        ("J",     "K", 2, 40, "residential"),
    ]

    # Vertical roads (up-down connections along the same column).
    roads_v = [
        ("Depot", "D", 2, 35, "residential"),
        ("D",     "H", 2, 30, "residential"),
        ("A",     "E", 2, 40, "B-road"),
        ("E",     "I", 2, 35, "B-road"),
        ("B",     "F", 2, 50, "A-road"),
        ("F",     "J", 2, 45, "A-road"),
        ("C",     "G", 2, 50, "A-road"),
        ("G",     "K", 2, 45, "A-road"),
    ]

    # Add both horizontal and vertical roads to the graph.
    # roads_h + roads_v combines the two lists into one before looping.
    for a, b, dist, speed, rtype in roads_h + roads_v:
        g.add_undirected_edge(a, b, dist, speed, rtype)

    return g


# ---------------------------------------------------------------------------
# Run a single trial
# ---------------------------------------------------------------------------

def run_trial(graph: Graph, depot: str, deliveries: list, traffic: float):
    """
    Runs one trial with a given traffic multiplier.
    Returns (baseline_cost, ai_cost).
    """
    # Create an edge cost function for this trial's traffic level.
    # Lambda makes a quick inline function: given an edge, return travel time.
    edge_cost_fn = lambda edge: graph.travel_time_minutes(edge, traffic)

    # Compute the delivery order for each method.
    baseline_tour = route_multistop_baseline(graph, depot, deliveries)
    ai_tour = route_multistop_ai(graph, depot, deliveries, edge_cost_fn)

    # Calculate the total travel time (in minutes) for each tour.
    baseline_cost = compute_tour_cost(graph, baseline_tour, edge_cost_fn)
    ai_cost = compute_tour_cost(graph, ai_tour, edge_cost_fn)

    return baseline_cost, ai_cost


# ---------------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------------

def run_evaluation(num_trials: int = 100, seed: int = 42) -> None:
    """
    Runs the full evaluation comparing baseline vs AI routing.

    Parameters:
        num_trials: number of independent simulation runs
        seed: random seed for reproducibility
    """
    # Setting the random seed means every run of this function produces the
    # exact same sequence of random numbers — useful for reproducible results.
    random.seed(seed)

    graph = build_evaluation_city()
    depot = "Depot"
    deliveries = ["C", "G", "I", "K", "F"]  # the stops to visit in each trial

    # Lists to collect the total cost of each trial for both methods.
    baseline_costs = []
    ai_costs = []
    ai_wins = 0  # count how many trials the AI method was faster

    print("=" * 60)
    print("  Smart Delivery Robot - Evaluation Report")
    print("=" * 60)
    print(f"  Delivery stops: {deliveries}")
    print(f"  Number of trials: {num_trials}")
    print(f"  Traffic range: 1.0 (free flow) to 2.5 (heavy)")
    print("=" * 60)

    # Run the simulation num_trials times, each with a different random traffic level.
    for trial in range(num_trials):
        traffic = random.uniform(1.0, 2.5)  # random traffic between light and heavy
        b_cost, a_cost = run_trial(graph, depot, deliveries, traffic)

        baseline_costs.append(b_cost)
        ai_costs.append(a_cost)

        # Record a win for AI if it completed the deliveries faster.
        if a_cost < b_cost:
            ai_wins += 1

    # Compute summary statistics across all trials.
    avg_baseline = statistics.mean(baseline_costs)   # average baseline time
    avg_ai = statistics.mean(ai_costs)               # average AI time
    avg_saving = avg_baseline - avg_ai               # how much time AI saved on average
    pct_improvement = (avg_saving / avg_baseline) * 100  # express saving as a percentage

    # Print the results table.
    print(f"\n  Results over {num_trials} trials:")
    print(f"  {'Metric':<35} {'Baseline':>12} {'AI (A*)':>12}")
    print("  " + "-" * 60)
    print(f"  {'Average total time (min)':<35} {avg_baseline:>12.2f} {avg_ai:>12.2f}")
    print(f"  {'Min total time (min)':<35} {min(baseline_costs):>12.2f} {min(ai_costs):>12.2f}")
    print(f"  {'Max total time (min)':<35} {max(baseline_costs):>12.2f} {max(ai_costs):>12.2f}")
    print(f"  {'Std deviation (min)':<35} {statistics.stdev(baseline_costs):>12.2f} {statistics.stdev(ai_costs):>12.2f}")
    print()
    print(f"  Average time saved by AI:   {avg_saving:.2f} min ({pct_improvement:.1f}% improvement)")
    print(f"  Trials where AI was faster: {ai_wins} / {num_trials} ({ai_wins / num_trials * 100:.1f}%)")
    print("=" * 60)

    # Show a concrete example with a fixed traffic level so the reader can
    # see exactly what difference the two methods make in practice.
    print("\n  Sample run (traffic = 1.8):")
    traffic = 1.8
    edge_cost_fn = lambda edge: graph.travel_time_minutes(edge, traffic)
    b_tour = route_multistop_baseline(graph, depot, deliveries)
    a_tour = route_multistop_ai(graph, depot, deliveries, edge_cost_fn)
    b_cost = compute_tour_cost(graph, b_tour, edge_cost_fn)
    a_cost = compute_tour_cost(graph, a_tour, edge_cost_fn)

    print(f"  Baseline tour: {' -> '.join(b_tour)}")
    print(f"  Baseline time: {b_cost:.2f} min")
    print(f"  AI tour:       {' -> '.join(a_tour)}")
    print(f"  AI time:       {a_cost:.2f} min")
    saving = b_cost - a_cost
    print(f"  Time saved:    {saving:.2f} min")
    print("=" * 60)


if __name__ == "__main__":
    run_evaluation(num_trials=100)
