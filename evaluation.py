"""
evaluation.py
=============

This module runs a rigorous statistical evaluation comparing the two routing
strategies implemented in routing.py:

  - BASELINE: Nearest-neighbour ordering by straight-line (Euclidean) distance.
  - AI (A*):  Nearest-neighbour ordering by real road travel time with traffic.

Why run multiple trials?
------------------------
A single comparison between the two strategies would not be a fair test. The
performance of both methods depends on the traffic level: with very light
traffic, road travel times closely mirror geometric distances, so the two
strategies often produce identical results. With heavier congestion on slower
roads, A* has more opportunity to outperform the baseline by routing around
bottlenecks. By running 100 trials with randomly sampled traffic levels, we get
a statistical picture of how the two methods compare across a realistic range of
conditions.

What this module measures
--------------------------
For each trial:
    1. Draw a random traffic level between 1.0 (free flow) and 2.5 (heavy).
    2. Both strategies compute a delivery tour for the same set of stops.
    3. The actual total travel time for each tour is computed using A* for each
       leg — this ensures a fair comparison because we measure the REAL cost of
       the tour, not just what the routing strategy estimated.
    4. Record both costs and note whether the AI method was faster.

After all trials:
    - Average, minimum, maximum, and standard deviation of total time are reported.
    - Average time saved by AI vs. baseline is shown in minutes and as a percentage.
    - A single concrete example run (traffic = 1.8) is printed to illustrate
      exactly what tours each method produces and how much time AI saves.

The evaluation city
--------------------
A larger 12-node grid graph is used here (rather than the 5-node demo city from
main.py) to make the routing decision more meaningful. With only 5 nodes and 3
deliveries, there are only a few possible orderings and the two strategies often
agree. The 12-node grid gives the strategies more room to diverge.
"""

import random
import statistics    # Python's built-in module for descriptive statistics (mean, stdev, etc.)

from graph import Graph
from routing import route_multistop_baseline, route_multistop_ai
from algorithms import a_star


# ---------------------------------------------------------------------------
# Helper: compute the actual total cost of a tour
# ---------------------------------------------------------------------------

def compute_tour_cost(
    graph: Graph,
    tour: list,
    edge_cost_fn
) -> float:
    """
    Calculates the true total cost (travel time in minutes) of a complete
    delivery tour by running A* for each consecutive pair of stops.

    A tour is an ordered list of node names like:
        ["Depot", "F", "C", "G", "I", "K", "Depot"]

    The total cost is the sum of the shortest-path travel times for each
    "leg" of the journey:
        cost(Depot -> F) + cost(F -> C) + cost(C -> G) + ...

    We use A* to find the cheapest path for each leg rather than assuming a
    direct edge exists. This is important because the routing functions only
    decide the ORDER of stops — they do not guarantee that consecutive stops
    are directly connected by a single road. In a real city, you might need to
    pass through intermediate junctions to travel between two delivery points.

    Parameters
    ----------
    graph : Graph
        The road network.
    tour : list of str
        Ordered node names representing the route, including the depot at
        the start and end.
    edge_cost_fn : callable
        Function that returns the cost of traversing a given Edge object.

    Returns
    -------
    float
        Total travel time in minutes for the complete tour.
    """
    total = 0.0

    # The heuristic function for A* — straight-line distance between two nodes.
    # Defined here as a lambda for conciseness; this is the same function used
    # throughout the project as the admissible A* heuristic.
    heuristic_fn = lambda a, b: graph.heuristic_km(a, b)

    # Iterate over consecutive pairs in the tour.
    # range(len(tour) - 1) produces indices 0, 1, 2, ..., len(tour)-2, so
    # tour[i] and tour[i+1] give us each adjacent pair of stops.
    for i in range(len(tour) - 1):
        start = tour[i]
        goal  = tour[i + 1]

        # Run A* to find the cheapest path from this stop to the next.
        # We only need the cost (second return value), not the path itself.
        _, cost = a_star(
            graph=graph,
            start=start,
            goal=goal,
            edge_cost_fn=edge_cost_fn,
            heuristic_fn=heuristic_fn,
        )

        # Add this leg's cost to the running total for the whole tour.
        total += cost

    return total


# ---------------------------------------------------------------------------
# Build the evaluation city graph
# ---------------------------------------------------------------------------

def build_evaluation_city() -> Graph:
    """
    Builds a 12-node grid road network used for the evaluation trials.

    The network is arranged in a 4-column by 3-row grid, giving 12 locations
    (Depot, A through K). Horizontal roads connect adjacent locations in the
    same row; vertical roads connect adjacent locations in the same column.
    All roads are bidirectional.

    Using a grid layout makes the network more interesting for multi-stop
    routing: there are many possible paths between any two nodes, and A*
    can genuinely pick faster routes over slower residential ones. The
    variety of speed limits (30–50 km/h) across road classes means that
    under heavy traffic the choice of route matters more, giving the AI
    strategy more opportunity to outperform the simple baseline.

    Returns
    -------
    Graph
        A fully constructed 12-node evaluation graph.
    """
    g = Graph()

    # -----------------------------------------------------------------------
    # Nodes arranged in a 4x3 grid.
    # Row 0 (y=0): Depot, A, B, C  (bottom row)
    # Row 1 (y=2): D, E, F, G      (middle row)
    # Row 2 (y=4): H, I, J, K      (top row)
    # -----------------------------------------------------------------------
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

    # -----------------------------------------------------------------------
    # Horizontal roads — connect locations left-to-right within each row.
    # Road speeds vary by class: A-roads (50 km/h) are faster than B-roads
    # (35–45 km/h), which are faster than residential streets (30–40 km/h).
    # -----------------------------------------------------------------------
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

    # -----------------------------------------------------------------------
    # Vertical roads — connect locations top-to-bottom within each column.
    # A-roads in the eastern columns are faster than residential roads in
    # the western columns, reflecting a typical urban road hierarchy.
    # -----------------------------------------------------------------------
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

    # Add every road as a two-way connection. Concatenating roads_h and roads_v
    # into one list before looping keeps the code concise.
    for a, b, dist, speed, rtype in roads_h + roads_v:
        g.add_undirected_edge(a, b, dist, speed, rtype)

    return g


# ---------------------------------------------------------------------------
# Single trial
# ---------------------------------------------------------------------------

def run_trial(graph: Graph, depot: str, deliveries: list, traffic: float):
    """
    Runs one evaluation trial with a fixed traffic level and returns the
    total travel time for both the baseline and AI routing methods.

    A "trial" is one complete delivery simulation:
        - Both methods plan a route for the same set of deliveries.
        - The actual total travel time for each tour is computed using A*.
        - The two costs are returned for comparison.

    Parameters
    ----------
    graph : Graph
        The road network.
    depot : str
        The starting and ending location.
    deliveries : list of str
        The delivery stops to visit.
    traffic : float
        The traffic multiplier for this trial (1.0 = free flow, 2.5 = heavy).

    Returns
    -------
    (baseline_cost, ai_cost) : (float, float)
        Total travel time in minutes for the baseline and AI tours respectively.
    """
    # Build the edge cost function for this trial's specific traffic level.
    # travel_time_minutes() divides the road's base speed by the multiplier,
    # so a multiplier of 2.0 effectively halves all speeds and doubles all times.
    edge_cost_fn = lambda edge: graph.travel_time_minutes(edge, traffic)

    # Compute the visit order for each routing strategy.
    # Neither function actually drives the robot — they just decide the ORDER
    # in which stops will be visited.
    baseline_tour = route_multistop_baseline(graph, depot, deliveries)
    ai_tour       = route_multistop_ai(graph, depot, deliveries, edge_cost_fn)

    # Compute the real total travel time for each planned tour using A*
    # to find the actual road-network cost for every leg.
    baseline_cost = compute_tour_cost(graph, baseline_tour, edge_cost_fn)
    ai_cost       = compute_tour_cost(graph, ai_tour, edge_cost_fn)

    return baseline_cost, ai_cost


# ---------------------------------------------------------------------------
# Full evaluation
# ---------------------------------------------------------------------------

def run_evaluation(num_trials: int = 100, seed: int = 42) -> None:
    """
    Runs the complete comparative evaluation and prints a formatted report.

    The function runs `num_trials` independent simulations, each with a
    randomly chosen traffic level. It then computes summary statistics
    (mean, min, max, standard deviation) for both routing methods and prints
    a formatted comparison table along with a concrete example run.

    Parameters
    ----------
    num_trials : int
        How many independent trials to run. More trials give more reliable
        statistics at the cost of longer runtime. Default is 100.
    seed : int
        The random seed for reproducibility. Setting a fixed seed ensures that
        every time this function is run with the same arguments, it produces
        exactly the same sequence of random traffic levels and therefore the
        same results. This is essential for scientific reproducibility.
        Default is 42 (a common convention in software testing).
    """
    # Fix the random seed so results are reproducible. Anyone running this
    # script with the same seed will get the same 100 traffic values and
    # therefore the same statistical results.
    random.seed(seed)

    graph     = build_evaluation_city()
    depot     = "Depot"

    # The delivery stops chosen for all trials. These are spread across the
    # grid to create a non-trivial routing problem where the order matters.
    deliveries = ["C", "G", "I", "K", "F"]

    # Accumulators for results. We collect the cost of every trial for both
    # methods so we can compute descriptive statistics at the end.
    baseline_costs = []
    ai_costs       = []
    ai_wins        = 0    # number of trials where AI was strictly faster

    # Print the evaluation header.
    print("=" * 60)
    print("  Smart Delivery Robot - Evaluation Report")
    print("=" * 60)
    print(f"  Delivery stops: {deliveries}")
    print(f"  Number of trials: {num_trials}")
    print(f"  Traffic range: 1.0 (free flow) to 2.5 (heavy)")
    print("=" * 60)

    # Run the simulation num_trials times, each with a fresh random traffic level.
    for trial in range(num_trials):
        # random.uniform(1.0, 2.5) returns a float uniformly distributed
        # between 1.0 and 2.5, representing the congestion multiplier for
        # this trial. Light traffic (1.0) means roads run at their posted
        # speed; heavy traffic (2.5) means effective speeds are 40% of normal.
        traffic = random.uniform(1.0, 2.5)

        b_cost, a_cost = run_trial(graph, depot, deliveries, traffic)

        baseline_costs.append(b_cost)
        ai_costs.append(a_cost)

        # Record a win for AI whenever it finishes the tour faster.
        if a_cost < b_cost:
            ai_wins += 1

    # -----------------------------------------------------------------------
    # Compute summary statistics using Python's statistics module.
    # statistics.mean()  = arithmetic average
    # statistics.stdev() = sample standard deviation (spread around the mean)
    # min() / max()      = best and worst single trial
    # -----------------------------------------------------------------------
    avg_baseline    = statistics.mean(baseline_costs)
    avg_ai          = statistics.mean(ai_costs)
    avg_saving      = avg_baseline - avg_ai                     # absolute time saved
    pct_improvement = (avg_saving / avg_baseline) * 100         # relative improvement

    # Print the results table using f-string formatting.
    # The :<35 and :>12 format specifiers left-align and right-align the columns
    # to make the table easy to read.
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

    # -----------------------------------------------------------------------
    # Concrete example run
    # Print a single example so the reader can see what tours each method
    # produces and exactly how much time the AI strategy saves at traffic = 1.8.
    # -----------------------------------------------------------------------
    print("\n  Sample run (traffic = 1.8):")
    traffic      = 1.8
    edge_cost_fn = lambda edge: graph.travel_time_minutes(edge, traffic)

    b_tour = route_multistop_baseline(graph, depot, deliveries)
    a_tour = route_multistop_ai(graph, depot, deliveries, edge_cost_fn)

    b_cost = compute_tour_cost(graph, b_tour, edge_cost_fn)
    a_cost = compute_tour_cost(graph, a_tour, edge_cost_fn)

    print(f"  Baseline tour: {' -> '.join(b_tour)}")
    print(f"  Baseline time: {b_cost:.2f} min")
    print(f"  AI tour:       {' -> '.join(a_tour)}")
    print(f"  AI time:       {a_cost:.2f} min")

    # Positive saving = AI was faster; negative saving = baseline happened to be faster.
    saving = b_cost - a_cost
    print(f"  Time saved:    {saving:.2f} min")
    print("=" * 60)


# ---------------------------------------------------------------------------
# Script guard
# ---------------------------------------------------------------------------

# Run the evaluation only when this file is executed directly, not when it
# is imported by another module (e.g. by the test suite).
if __name__ == "__main__":
    run_evaluation(num_trials=100)
