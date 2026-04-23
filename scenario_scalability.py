"""
scenario_scalability.py
=======================

This scenario tests how both routing methods perform as the number of delivery
stops increases from 2 to 10.

Two things are measured for each stop count:

  1. Route quality — the total travel time (minutes) for a complete tour.
     A* should always find an equal or better tour than the baseline, but
     we want to know: does the gap between them grow as more stops are added?

  2. Computation time — how long each method takes to plan the route.
     The baseline is fast: at each step it just calculates straight-line
     distances (simple maths). The AI is slower: at each step it runs A*
     from the current position to every remaining stop — that is n A* searches
     per step, and there are n steps, giving roughly n-squared A* searches
     in total. We expect the AI's planning time to grow much faster than
     the baseline's as n increases.

This reveals a real-world trade-off: the AI finds better routes, but it costs
more to compute. For a deployment decision you'd need to know whether the time
saved during delivery justifies the extra planning time.

This scenario uses:
  - build_evaluation_city()  from evaluation.py  — the 12-node grid road network
  - compute_tour_cost()      from evaluation.py  — measures the actual tour cost
  - route_multistop_baseline() from routing.py   — the baseline routing method
  - route_multistop_ai()       from routing.py   — the AI routing method
  - time.perf_counter()        from stdlib        — high-resolution timing
"""

import random
import statistics
import time   # Python's standard library module for high-resolution timing

import matplotlib.pyplot as plt

from evaluation import build_evaluation_city, compute_tour_cost
from routing import route_multistop_baseline, route_multistop_ai


# ---------------------------------------------------------------------------
# All possible delivery stops in the evaluation city
# ---------------------------------------------------------------------------

# The evaluation city has nodes: Depot, A, B, C, D, E, F, G, H, I, J, K.
# We exclude Depot because it is always the start and end of the tour.
# All other nodes are available as potential delivery stops.
ALL_STOPS = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K"]


# ---------------------------------------------------------------------------
# Helper: reproducibly select n stops from the pool
# ---------------------------------------------------------------------------

def select_stops(all_stops, n, seed):
    """
    Picks exactly n stops from all_stops in a reproducible way.

    Using a fixed seed guarantees the same stops are chosen every time
    this function is called with the same n and seed. This is important
    for scientific reproducibility — if you re-run the scenario, you get
    the exact same experiment.

    We save and restore the global random state so that calling this
    function does not disturb the random sequence used in the main loop.

    Parameters
    ----------
    all_stops : list of str — the full pool of available stops
    n         : int         — how many stops to select (must be <= len(all_stops))
    seed      : int         — random seed for reproducibility

    Returns
    -------
    list of str — the selected n stops (order is randomised but fixed)
    """
    # Save the current global random state before we change the seed.
    # This prevents our seed change from affecting the calling code's
    # random number sequence.
    saved_state = random.getstate()

    # Set the seed and pick n unique stops from the pool.
    # random.sample() guarantees no duplicates in the selection.
    random.seed(seed)
    chosen = random.sample(all_stops, n)

    # Restore the random state so the outer code is unaffected.
    random.setstate(saved_state)

    return chosen


# ---------------------------------------------------------------------------
# Helper: run a routing function and measure how long it takes
# ---------------------------------------------------------------------------

def time_routing(routing_fn, *args):
    """
    Calls a routing function, measures the elapsed wall-clock time, and
    returns both the planned tour and the time taken.

    time.perf_counter() is Python's most accurate timer — it measures
    elapsed wall-clock time in seconds and is ideal for benchmarking short
    operations like route planning.

    Parameters
    ----------
    routing_fn : callable — the routing function to call (baseline or AI)
    *args      : any      — arguments to pass through to routing_fn

    Returns
    -------
    (tour, elapsed_seconds) : tuple
        tour            — the list of stops returned by routing_fn
        elapsed_seconds — how long the function took to run, in seconds
    """
    # Record the time immediately before the function is called.
    start_time = time.perf_counter()

    # Call the routing function with whatever arguments were passed in.
    tour = routing_fn(*args)

    # Record the time immediately after the function returns.
    end_time = time.perf_counter()

    # Subtract to get the elapsed time in seconds.
    elapsed_seconds = end_time - start_time

    return tour, elapsed_seconds


# ---------------------------------------------------------------------------
# Main experiment: loop over stop counts 2 to max_stops
# ---------------------------------------------------------------------------

def run_scalability_scenario(max_stops=10, num_trials=50, seed=42, traffic=1.5):
    """
    Runs the full scalability experiment for stop counts from 2 up to max_stops.

    For each stop count n, the experiment:
      1. Selects n delivery stops (same every time, using a fixed seed).
      2. Runs num_trials simulation trials, each timing both routing methods.
      3. Computes the average route quality and average compute time.

    A fixed traffic multiplier (default 1.5x) is used throughout. Fixing traffic
    isolates the effect of stop count from the effect of congestion variation —
    we want to see how n affects performance, not traffic variation.

    Parameters
    ----------
    max_stops  : int   — the largest stop count to test (default 10)
    num_trials : int   — number of trials per stop count (default 50)
    seed       : int   — base random seed for reproducibility (default 42)
    traffic    : float — fixed traffic multiplier for all trials (default 1.5)

    Returns
    -------
    list of dicts, one per stop count. Each dict has keys:
        "n"                : int   — the number of stops for this entry
        "stops"            : list  — the specific stops used
        "baseline_times"   : list  — total travel time per trial (baseline), minutes
        "ai_times"         : list  — total travel time per trial (AI), minutes
        "baseline_compute" : list  — planning time per trial (baseline), seconds
        "ai_compute"       : list  — planning time per trial (AI), seconds
    """
    # Build the 12-node evaluation city graph once and reuse it for all stop counts.
    # The same road network is used throughout so we isolate the variable we care
    # about: the number of stops.
    graph = build_evaluation_city()
    depot = "Depot"

    # The edge cost function uses a fixed traffic multiplier.
    # lambda creates a small anonymous function that takes an edge and returns
    # its travel time in minutes under the given traffic level.
    edge_cost_fn = lambda edge: graph.travel_time_minutes(edge, traffic)

    # Print the scenario header.
    print("=" * 70)
    print("  Scenario B: Scalability vs. Delivery Stop Count")
    print("  Evaluation City — 12-node grid")
    print("=" * 70)
    print(f"  Stop counts tested    : 2 to {max_stops}")
    print(f"  Trials per stop count : {num_trials}")
    print(f"  Fixed traffic level   : {traffic}x  (1.0 = free flow, 2.0 = heavy)")
    print()
    print(f"  {'n':>3}  {'Avg Baseline':>13}  {'Avg AI':>8}  {'Saving':>8}  "
          f"{'Base compute':>13}  {'AI compute':>11}")
    print("  " + "-" * 66)

    all_results = []   # collect one dict per stop count

    for n in range(2, max_stops + 1):
        # Select the n stops for this experiment.
        # We vary the seed by n so different stop counts use different subsets
        # (otherwise n=2 would always be the first two stops of n=3, etc.)
        stops = select_stops(ALL_STOPS, n, seed=seed + n)

        # Accumulators — we collect one value per trial, then average at the end.
        baseline_times   = []   # total delivery time in minutes (route quality)
        ai_times         = []
        baseline_compute = []   # planning time in seconds (algorithm speed)
        ai_compute       = []

        for _ in range(num_trials):
            # --- Plan the route with the baseline method and time it ---
            # time_routing() wraps the routing call with perf_counter timers.
            baseline_tour, b_elapsed = time_routing(
                route_multistop_baseline, graph, depot, stops
            )

            # --- Plan the route with the AI method and time it ---
            ai_tour, a_elapsed = time_routing(
                route_multistop_ai, graph, depot, stops, edge_cost_fn
            )

            # --- Measure the actual total travel time for each tour ---
            # compute_tour_cost() runs A* for each consecutive pair of stops
            # and sums the travel times. This gives a fair, route-independent
            # measure of how long the robot would actually take.
            baseline_cost = compute_tour_cost(graph, baseline_tour, edge_cost_fn)
            ai_cost       = compute_tour_cost(graph, ai_tour,       edge_cost_fn)

            # Store the measurements for this trial.
            baseline_times.append(baseline_cost)
            ai_times.append(ai_cost)
            baseline_compute.append(b_elapsed)
            ai_compute.append(a_elapsed)

        # Store all results for this stop count.
        all_results.append({
            "n":                n,
            "stops":            stops,
            "baseline_times":   baseline_times,
            "ai_times":         ai_times,
            "baseline_compute": baseline_compute,
            "ai_compute":       ai_compute,
        })

        # Print a one-line summary for this stop count.
        avg_b      = statistics.mean(baseline_times)
        avg_a      = statistics.mean(ai_times)
        saving_pct = ((avg_b - avg_a) / avg_b * 100) if avg_b > 0 else 0

        # Convert compute times from seconds to milliseconds for readability.
        avg_b_ms = statistics.mean(baseline_compute) * 1000
        avg_a_ms = statistics.mean(ai_compute) * 1000

        print(
            f"  {n:>3}  {avg_b:>11.2f}m  {avg_a:>6.2f}m  {saving_pct:>7.1f}%  "
            f"{avg_b_ms:>10.3f}ms  {avg_a_ms:>8.3f}ms"
        )

    print("=" * 70)
    print()
    print("  Interpretation:")
    print("  The 'AI compute' column should grow faster than 'Base compute' as n")
    print("  increases. This reflects the O(n²) cost of AI routing: at each step")
    print("  it runs A* to every remaining stop, so the total number of A* searches")
    print("  grows roughly as n². The baseline only does n distance lookups.")
    print()

    return all_results


# ---------------------------------------------------------------------------
# Plot: two-panel figure showing quality and compute time vs stop count
# ---------------------------------------------------------------------------

def plot_scalability_curves(all_results):
    """
    Produces a two-panel figure from the scalability results:

      Top panel:    Route quality — average total delivery time (minutes) vs n.
                    Both methods are plotted as lines. The gap between them
                    shows how much time the AI method saves. A shaded area
                    highlights this gap visually.

      Bottom panel: Computation time — average planning time (milliseconds) vs n.
                    This shows how much longer the AI takes to plan a route
                    compared to the baseline as the number of stops grows.

    Parameters
    ----------
    all_results : list of dicts — the output of run_scalability_scenario()
    """
    # Extract the stop counts and compute the average for each metric.
    stop_counts    = [r["n"] for r in all_results]
    baseline_means = [statistics.mean(r["baseline_times"]) for r in all_results]
    ai_means       = [statistics.mean(r["ai_times"])       for r in all_results]

    # Convert compute times from seconds to milliseconds — easier to read.
    # A value like 0.00023 seconds becomes 0.23 ms, which is more meaningful.
    baseline_ms = [statistics.mean(r["baseline_compute"]) * 1000 for r in all_results]
    ai_ms       = [statistics.mean(r["ai_compute"])       * 1000 for r in all_results]

    # Create a figure with two vertically stacked sub-plots sharing the x-axis.
    fig, (ax_quality, ax_compute) = plt.subplots(
        2, 1,
        figsize=(10, 10),
        sharex=True,    # both panels share the same x-axis ticks and scale
    )

    # Overall figure title describing what the experiment tests.
    fig.suptitle(
        "Smart Delivery Robot — Scenario B: Scalability\n"
        "Route Quality and Planning Time vs Number of Delivery Stops",
        fontsize=13,
    )

    # -----------------------------------------------------------------------
    # Top panel: route quality (lower = faster total delivery)
    # -----------------------------------------------------------------------

    # Draw a line for each routing method.
    ax_quality.plot(stop_counts, baseline_means,
                    marker="o", color="#e8340a",
                    label="Baseline (nearest neighbour)",
                    linewidth=2.2)
    ax_quality.plot(stop_counts, ai_means,
                    marker="s", color="#1db954",
                    label="AI (A* with traffic)",
                    linewidth=2.2)

    # Shade the area between the two lines to make the AI advantage visible.
    # The green shaded region shows how many minutes the AI saves per run.
    ax_quality.fill_between(
        stop_counts, baseline_means, ai_means,
        alpha=0.12,
        color="#1db954",
        label="AI time saving (shaded)",
    )

    ax_quality.set_ylabel("Average Total Delivery Time (minutes)", fontsize=12)
    ax_quality.set_title(
        "Route Quality: Does AI save more time as stops increase?",
        fontsize=11,
    )
    ax_quality.legend(fontsize=10)
    ax_quality.grid(alpha=0.4)

    # -----------------------------------------------------------------------
    # Bottom panel: computation time (how long each method takes to plan)
    # -----------------------------------------------------------------------

    ax_compute.plot(stop_counts, baseline_ms,
                    marker="o", color="#e8340a",
                    label="Baseline planning time",
                    linewidth=2.2)
    ax_compute.plot(stop_counts, ai_ms,
                    marker="s", color="#1db954",
                    label="AI planning time",
                    linewidth=2.2)

    ax_compute.set_xlabel("Number of Delivery Stops", fontsize=12)
    ax_compute.set_ylabel("Average Planning Time (milliseconds)", fontsize=12)
    ax_compute.set_title(
        "Computation Time: How much longer does AI take to plan a route?",
        fontsize=11,
    )
    ax_compute.legend(fontsize=10)
    ax_compute.grid(alpha=0.4)

    # Show a tick mark for every stop count tested so the x-axis is readable.
    ax_compute.set_xticks(stop_counts)

    # Save and display the figure.
    plt.tight_layout()
    plt.savefig("scenario_scalability.png", dpi=150, bbox_inches="tight")
    print("  Chart saved to: scenario_scalability.png")
    plt.show()


# ---------------------------------------------------------------------------
# Script entry point
# ---------------------------------------------------------------------------

# This block only executes when the script is run directly
# (e.g. `python scenario_scalability.py`), not when imported by another module.
if __name__ == "__main__":
    # Step 1: Run the experiment for 2 to 10 stops, 50 trials each.
    results = run_scalability_scenario(max_stops=10, num_trials=50, seed=42, traffic=1.5)

    # Step 2: Generate and save the two-panel quality and compute-time chart.
    plot_scalability_curves(results)
