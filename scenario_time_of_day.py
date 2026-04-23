"""
scenario_time_of_day.py
=======================

This scenario tests how the performance gap between the two routing methods
changes depending on the time of day — specifically, whether road congestion
is light (off-peak), moderate (shoulder), or heavy (rush hour).

Why does time of day matter?
-----------------------------
Traffic congestion changes throughout the day. At 2am roads are nearly empty,
but at 8am the same roads may run at 40% of their posted speed. The baseline
routing method (nearest neighbour by straight-line distance) ignores congestion
entirely — it picks stops purely by how close they look on a map. The AI method
(A* with traffic) accounts for actual road travel times, including congestion.

Our hypothesis: when congestion is heavy, more roads become slow, which creates
bigger differences between road options. A* can exploit those differences to find
a faster route, so we expect the AI's advantage over the baseline to grow as
traffic gets worse.

Three traffic regimes are tested:
  - Off-peak  (traffic multiplier 1.0–1.3x): early morning / late evening
  - Shoulder  (traffic multiplier 1.3–1.7x): mid-morning / afternoon
  - Rush hour (traffic multiplier 1.7–2.5x): 8–9am / 5–6pm peak periods

For each regime, 100 trials are run with randomly sampled traffic levels within
that range. The results are printed as a table and saved as a bar chart.

This scenario uses:
  - build_london_map()  from london_map.py   — the 22-node London road network
  - run_trial()         from evaluation.py   — one simulation with given traffic
"""

import random
import statistics

import matplotlib.pyplot as plt

from london_map import build_london_map
from evaluation import run_trial


# ---------------------------------------------------------------------------
# Traffic regime definitions
# ---------------------------------------------------------------------------

# Each entry is a tuple: (descriptive name, min multiplier, max multiplier).
# A traffic multiplier of 1.0 means roads run at their full posted speed.
# A multiplier of 2.5 means effective speeds are only 40% of normal (very slow).
REGIMES = [
    ("Off-peak",  1.0, 1.3),   # Light traffic — early morning or late evening
    ("Shoulder",  1.3, 1.7),   # Moderate traffic — mid-morning / mid-afternoon
    ("Rush hour", 1.7, 2.5),   # Heavy congestion — morning/evening peak hours
]


# ---------------------------------------------------------------------------
# Run trials for one traffic regime
# ---------------------------------------------------------------------------

def run_regime_trials(graph, depot, deliveries, low, high, num_trials, seed):
    """
    Runs a fixed number of simulation trials for one traffic regime.

    Each trial draws a random traffic multiplier from the range [low, high],
    then simulates both routing methods and records their total travel times.

    Parameters
    ----------
    graph      : Graph  — the road network to use for all trials
    depot      : str    — the starting and ending location (e.g. "Waterloo")
    deliveries : list   — the delivery stop names to visit
    low        : float  — minimum traffic multiplier for this regime
    high       : float  — maximum traffic multiplier for this regime
    num_trials : int    — how many trials to run
    seed       : int    — random seed so results are reproducible

    Returns
    -------
    dict with three keys:
        "baseline_costs" : list of float — total travel time (min) per trial, baseline
        "ai_costs"       : list of float — total travel time (min) per trial, AI
        "ai_wins"        : int — number of trials where AI was faster than baseline
    """
    # Fix the random seed so this regime's results are fully reproducible.
    # A different seed is passed for each regime so their random sequences
    # are independent of one another.
    random.seed(seed)

    # Lists to store each trial's result.
    baseline_costs = []
    ai_costs       = []
    ai_wins        = 0   # count of trials where AI was strictly faster

    for _ in range(num_trials):
        # Draw a random traffic multiplier within this regime's range.
        # For rush hour this might be 2.13; for off-peak it might be 1.08.
        traffic = random.uniform(low, high)

        # run_trial() plans a tour for both routing methods and returns
        # the true total travel time for each (measured in minutes).
        # It uses A* to compute the actual road-network cost for every leg.
        baseline_cost, ai_cost = run_trial(graph, depot, deliveries, traffic)

        # Store the results for this trial.
        baseline_costs.append(baseline_cost)
        ai_costs.append(ai_cost)

        # Record a win for AI whenever it completes the tour faster.
        if ai_cost < baseline_cost:
            ai_wins += 1

    return {
        "baseline_costs": baseline_costs,
        "ai_costs":       ai_costs,
        "ai_wins":        ai_wins,
    }


# ---------------------------------------------------------------------------
# Run all three regimes and print the results table
# ---------------------------------------------------------------------------

def run_time_of_day_scenario(num_trials=100, seed=42):
    """
    Runs all three traffic regimes in sequence and prints a comparison table.

    For each regime the table shows:
      - Average total delivery time for baseline and AI (minutes)
      - Standard deviation — how much results vary trial to trial
      - Average time saved by AI (minutes and as a percentage)
      - How many out of 100 trials AI was faster (win rate)

    Parameters
    ----------
    num_trials : int — number of trials per regime (default 100)
    seed       : int — base random seed for reproducibility (default 42)

    Returns
    -------
    dict mapping each regime name (str) to its results dict
    """
    # Build the London map once and share it across all three regimes.
    # Rebuilding the graph three times would produce identical results
    # but waste time, so we reuse the same object.
    graph      = build_london_map()
    depot      = "Waterloo"
    deliveries = ["Peckham", "Kings_Cross", "Whitechapel", "Soho", "Bermondsey"]

    # Print the scenario header so the output is clear.
    print("=" * 70)
    print("  Scenario A: Time-of-Day Traffic Regimes")
    print("  London Delivery Zone — 22 nodes, 5 delivery stops")
    print("=" * 70)
    print(f"  Trials per regime : {num_trials}")
    print(f"  Depot             : {depot}")
    print(f"  Deliveries        : {deliveries}")
    print()

    # Store results for every regime so we can use them in the plot later.
    all_results = {}

    # Loop through each regime using enumerate() to get the index as well.
    # The index is used to offset the random seed so each regime's traffic
    # sequence is independent (they don't share the same random numbers).
    for idx, (name, low, high) in enumerate(REGIMES):
        print(f"  Running '{name}' regime  (traffic {low:.1f}–{high:.1f}x) ...",
              end="  ", flush=True)

        # Each regime gets a different seed to avoid sharing random traffic values.
        # Multiplying by 1000 gives plenty of separation between seeds.
        regime_seed = seed + idx * 1000

        results = run_regime_trials(
            graph, depot, deliveries, low, high, num_trials, regime_seed
        )

        all_results[name] = results
        print("Done.")

    # -----------------------------------------------------------------------
    # Print the summary table.
    # One row per regime; columns show key statistics for both methods.
    # -----------------------------------------------------------------------
    print()
    print("=" * 76)
    header = (
        f"  {'Regime':<12}  {'Avg Baseline':>13}  {'Avg AI':>8}  "
        f"{'Saved (min)':>11}  {'Saved (%)':>9}  {'AI Wins':>8}"
    )
    print(header)
    print("  " + "-" * 72)

    for name, low, high in REGIMES:
        r = all_results[name]

        # Compute descriptive statistics for this regime.
        avg_baseline = statistics.mean(r["baseline_costs"])
        avg_ai       = statistics.mean(r["ai_costs"])
        avg_saved    = avg_baseline - avg_ai   # positive = AI was faster on average

        # Percentage improvement: how much time did AI save relative to baseline?
        pct_saved = (avg_saved / avg_baseline * 100) if avg_baseline > 0 else 0

        ai_wins = r["ai_wins"]

        # Print one row of the table, right-aligning numbers for readability.
        print(
            f"  {name:<12}  {avg_baseline:>11.2f}m  {avg_ai:>6.2f}m  "
            f"{avg_saved:>9.2f}m  {pct_saved:>8.1f}%  "
            f"{ai_wins:>5}/{num_trials}"
        )

    print("=" * 76)
    print()
    print("  Interpretation:")
    print("  As traffic intensity increases (off-peak → rush hour), the AI method")
    print("  should save progressively more time. This is because heavier congestion")
    print("  creates bigger speed differences between road types, giving A* more")
    print("  opportunity to route around slow arterial roads. The baseline is blind")
    print("  to these differences and makes the same geometric choices regardless.")
    print()

    return all_results


# ---------------------------------------------------------------------------
# Plot: grouped bar chart comparing all three regimes
# ---------------------------------------------------------------------------

def plot_regime_comparison(all_results, num_trials=100):
    """
    Creates and saves a grouped bar chart comparing baseline vs AI routing
    across all three traffic regimes.

    Each regime appears as a group of two side-by-side bars:
      Red bar  = baseline (nearest neighbour)
      Green bar = AI (A* with traffic)

    Error bars show the standard deviation — a measure of how much the results
    varied from trial to trial. A shorter error bar means more consistent results.

    Parameters
    ----------
    all_results : dict — output from run_time_of_day_scenario()
    num_trials  : int  — used in the chart title to show number of trials
    """
    # Extract regime names in the same order as REGIMES (off-peak, shoulder, rush).
    regime_names = [name for name, _, _ in REGIMES]

    # Compute the mean and standard deviation for each regime and method.
    baseline_means = [statistics.mean(all_results[n]["baseline_costs"]) for n in regime_names]
    ai_means       = [statistics.mean(all_results[n]["ai_costs"])       for n in regime_names]
    baseline_stds  = [statistics.stdev(all_results[n]["baseline_costs"]) for n in regime_names]
    ai_stds        = [statistics.stdev(all_results[n]["ai_costs"])       for n in regime_names]

    # Create the figure.
    fig, ax = plt.subplots(figsize=(10, 6))

    # x positions for each regime group (0, 1, 2).
    # We use plain integers instead of numpy to keep the code simple.
    x = list(range(len(regime_names)))

    # Width of each bar. Two bars per group, so each sits half a bar-width
    # to the left or right of the group's centre position.
    bar_width = 0.35

    # Compute the left edge of each bar by shifting from the group centre.
    baseline_positions = [xi - bar_width / 2 for xi in x]
    ai_positions       = [xi + bar_width / 2 for xi in x]

    # Draw the baseline bars in red with error bars showing standard deviation.
    ax.bar(
        baseline_positions,
        baseline_means,
        width=bar_width,
        label="Baseline (nearest neighbour)",
        color="#e8340a",
        alpha=0.85,
        yerr=baseline_stds,   # error bars extend one std-dev above and below
        capsize=6,            # horizontal cap on the error bar ends
    )

    # Draw the AI bars in green with error bars.
    ax.bar(
        ai_positions,
        ai_means,
        width=bar_width,
        label="AI (A* with traffic)",
        color="#1db954",
        alpha=0.85,
        yerr=ai_stds,
        capsize=6,
    )

    # Set the x-axis tick positions and label them with regime names.
    ax.set_xticks(x)
    ax.set_xticklabels(regime_names, fontsize=12)

    # Axis labels and title.
    ax.set_xlabel("Traffic Regime", fontsize=12)
    ax.set_ylabel("Average Total Delivery Time (minutes)", fontsize=12)
    ax.set_title(
        f"Smart Delivery Robot — Scenario A: Time-of-Day\n"
        f"Baseline vs AI Routing Across Traffic Regimes  ({num_trials} trials each)",
        fontsize=13,
    )

    # Add a legend and horizontal grid lines for readability.
    ax.legend(fontsize=11)
    ax.grid(axis="y", alpha=0.4)

    # Save the chart and open the display window.
    plt.tight_layout()
    plt.savefig("scenario_tod_comparison.png", dpi=150, bbox_inches="tight")
    print("  Chart saved to: scenario_tod_comparison.png")
    plt.show()


# ---------------------------------------------------------------------------
# Script entry point
# ---------------------------------------------------------------------------

# This block runs only when the file is executed directly
# (e.g. `python scenario_time_of_day.py`), not when imported by another module.
if __name__ == "__main__":
    # Step 1: Run all three regimes and print the results table.
    results = run_time_of_day_scenario(num_trials=100, seed=42)

    # Step 2: Generate and save the grouped bar chart.
    plot_regime_comparison(results, num_trials=100)
