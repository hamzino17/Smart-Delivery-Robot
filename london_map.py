"""
london_map.py

A realistic road network inspired by inner London delivery zones.

Locations are approximate grid representations of real London areas,
scaled for simulation purposes. Road types and speed limits are based
on typical UK road classifications.

This module:
  1. Builds the London-inspired road network
  2. Runs both baseline and AI routing
  3. Prints a detailed comparison report
  4. Saves a visualisation if matplotlib is available

Delivery scenario:
  - Depot: Waterloo (central hub, common for London delivery depots)
  - Deliveries spread across different boroughs to reflect real urban routing
"""

import random

try:
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False

from graph import Graph
from routing import route_multistop_baseline, route_multistop_ai
from algorithms import a_star


# ---------------------------------------------------------------------------
# Build London-inspired city graph
# ---------------------------------------------------------------------------

def build_london_map() -> Graph:
    """
    Builds a graph representing a simplified inner London delivery zone.

    Coordinates are approximate (not exact GPS) and scaled to km units
    to match the simulation's travel time calculations.

    Road classes follow UK convention:
      - Motorway/A-road: high speed, major routes
      - B-road: medium speed, secondary routes
      - residential: low speed, quiet streets
    """
    g = Graph()

    # -----------------------------------------------------------------------
    # Nodes: (name, x_km, y_km)
    # Loosely based on London geography (south=low y, north=high y).
    # The x axis runs west (-) to east (+); y axis runs south (-) to north (+).
    # -----------------------------------------------------------------------
    locations = [
        # South / riverside
        ("Waterloo",      0.0,  0.0),   # Depot — central starting point
        ("Borough",       1.5, -0.5),
        ("Bermondsey",    3.0, -0.5),
        ("Elephant",      1.0, -1.5),
        ("Peckham",       3.5, -2.5),
        ("Camberwell",    2.0, -2.0),

        # Central
        ("Blackfriars",  -1.0,  0.5),
        ("Temple",       -2.0,  0.5),
        ("Charing_Cross",-1.5,  1.0),
        ("Holborn",      -1.0,  1.5),
        ("Aldwych",      -0.5,  1.0),

        # North
        ("Covent_Garden",-1.0,  2.0),
        ("Soho",         -2.0,  2.5),
        ("Euston",       -2.0,  4.0),
        ("Kings_Cross",  -1.0,  4.5),
        ("Islington",     0.5,  4.5),

        # East
        ("Southwark",     0.5,  0.5),
        ("London_Bridge", 1.0,  0.0),
        ("Tower_Hill",    2.5,  0.5),
        ("Whitechapel",   3.0,  1.5),
        ("Shoreditch",    2.0,  3.0),
        ("Liverpool_St",  2.0,  2.0),
    ]

    # Register every location as a node in the graph.
    for name, x, y in locations:
        g.add_node(name, x, y)

    # -----------------------------------------------------------------------
    # Roads: (from, to, distance_km, speed_kmph, road_class)
    # -----------------------------------------------------------------------
    roads = [
        # Riverside / South Bank — roads running along and near the Thames
        ("Waterloo",      "London_Bridge",  1.2,  40, "A-road"),
        ("Waterloo",      "Blackfriars",    1.0,  40, "A-road"),
        ("Waterloo",      "Southwark",      0.6,  30, "residential"),
        ("London_Bridge", "Borough",        0.8,  35, "A-road"),
        ("London_Bridge", "Tower_Hill",     1.5,  50, "A-road"),
        ("Borough",       "Bermondsey",     1.5,  35, "B-road"),
        ("Borough",       "Elephant",       0.9,  30, "residential"),
        ("Elephant",      "Camberwell",     1.2,  30, "B-road"),
        ("Camberwell",    "Peckham",        2.0,  30, "B-road"),
        ("Bermondsey",    "Peckham",        1.8,  35, "B-road"),

        # Central connections — roads through the city centre
        ("Blackfriars",   "Temple",         1.0,  40, "A-road"),
        ("Blackfriars",   "Southwark",      0.8,  35, "A-road"),
        ("Temple",        "Charing_Cross",  0.8,  40, "A-road"),
        ("Charing_Cross", "Aldwych",        0.6,  35, "A-road"),
        ("Aldwych",       "Holborn",        0.8,  35, "A-road"),
        ("Aldwych",       "Covent_Garden",  0.7,  30, "residential"),
        ("Holborn",       "Covent_Garden",  0.5,  30, "residential"),
        ("Covent_Garden", "Soho",           0.8,  30, "residential"),
        ("Soho",          "Euston",         2.0,  40, "A-road"),
        ("Euston",        "Kings_Cross",    0.7,  40, "A-road"),
        ("Kings_Cross",   "Islington",      1.0,  35, "B-road"),

        # East side — connections to the City and East End
        ("Southwark",     "Liverpool_St",   2.0,  50, "A-road"),
        ("Tower_Hill",    "Liverpool_St",   1.8,  50, "A-road"),
        ("Tower_Hill",    "Whitechapel",    1.0,  40, "B-road"),
        ("Whitechapel",   "Liverpool_St",   1.2,  40, "A-road"),
        ("Liverpool_St",  "Shoreditch",     0.9,  35, "B-road"),
        ("Shoreditch",    "Islington",      1.5,  35, "B-road"),
        ("Liverpool_St",  "Islington",      2.0,  40, "A-road"),

        # Cross connections — diagonal or shortcut routes
        ("Holborn",       "Liverpool_St",   2.5,  50, "A-road"),
        ("Covent_Garden", "Liverpool_St",   2.8,  50, "A-road"),
        ("Kings_Cross",   "Liverpool_St",   2.0,  50, "A-road"),
        ("Elephant",      "Borough",        0.8,  30, "residential"),
        ("Waterloo",      "Charing_Cross",  1.2,  40, "A-road"),
    ]

    # Add every road as a two-way connection.
    for a, b, dist, speed, rtype in roads:
        g.add_undirected_edge(a, b, dist, speed, rtype)

    return g


# ---------------------------------------------------------------------------
# Visualise the London map
# ---------------------------------------------------------------------------

def draw_london_routes(graph: Graph, depot: str, deliveries: list,
                       baseline_tour: list, ai_tour: list,
                       traffic: float) -> None:
    """Draws the London map with baseline and AI routes highlighted."""

    # Skip drawing if matplotlib wasn't installed.
    if not MATPLOTLIB_AVAILABLE:
        print("matplotlib not available — skipping visualisation.")
        return

    # Create a wide figure (18x10 inches) with two side-by-side panels.
    fig, axes = plt.subplots(1, 2, figsize=(18, 10))
    fig.suptitle(
        f"Smart Delivery Robot — London Delivery Zone\n"
        f"Traffic multiplier: {traffic:.2f}",
        fontsize=14,
        fontweight="bold",
    )

    # Draw the map twice — left panel = baseline, right panel = AI.
    for ax, tour, title, colour in [
        (axes[0], baseline_tour, "Baseline Route (Nearest Neighbour)", "#e8340a"),
        (axes[1], ai_tour, "AI Route (A* with Traffic)", "#1db954"),
    ]:
        # --- Draw all roads as light grey lines (background layer) ---
        drawn = set()
        for node, edges in graph.edges.items():
            for edge in edges:
                # Sort the pair so we don't draw A->B and B->A as two separate lines.
                pair = tuple(sorted([node, edge.to]))
                if pair not in drawn:
                    x1, y1 = graph.nodes[node]
                    x2, y2 = graph.nodes[edge.to]
                    ax.plot([x1, x2], [y1, y2], color="#dddddd", linewidth=1.2, zorder=1)
                    drawn.add(pair)

        # --- Draw the delivery route as arrows ---
        for i in range(len(tour) - 1):
            x1, y1 = graph.nodes[tour[i]]
            x2, y2 = graph.nodes[tour[i + 1]]
            ax.annotate(
                "",
                xy=(x2, y2),       # arrowhead (destination)
                xytext=(x1, y1),   # arrow tail (origin)
                arrowprops=dict(arrowstyle="->", color=colour, lw=2.2),
                zorder=3,
            )

        # --- Draw all nodes as coloured dots ---
        for name, (x, y) in graph.nodes.items():
            if name == depot:
                c, s, m = "#1a73e8", 150, "s"   # blue square = depot
            elif name in deliveries:
                c, s, m = "#e8340a", 120, "o"   # red circle = delivery stop
            else:
                c, s, m = "#aaaaaa", 50, "o"    # grey circle = other location
            ax.scatter(x, y, color=c, s=s, marker=m, zorder=4)

            # Replace underscores in names (e.g. "Kings_Cross" -> "Kings Cross") for readability.
            ax.text(x + 0.05, y + 0.05, name.replace("_", " "), fontsize=7, zorder=5)

        # --- Add tour text box ---
        tour_str = " -> ".join(t.replace("_", " ") for t in tour)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("West ← → East (km)")
        ax.set_ylabel("South ← → North (km)")
        ax.grid(True, alpha=0.3)
        ax.set_aspect("equal")
        ax.text(
            0.01, 0.01,
            f"Tour:\n{tour_str}",
            transform=ax.transAxes,
            fontsize=7,
            verticalalignment="bottom",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
        )

    # Shared legend at the bottom of the figure.
    legend_handles = [
        mpatches.Patch(color="#1a73e8", label="Depot (Waterloo)"),
        mpatches.Patch(color="#e8340a", label="Delivery stops"),
        mpatches.Patch(color="#aaaaaa", label="Other locations"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=3, fontsize=9)
    plt.tight_layout(rect=[0, 0.05, 1, 1])  # leave room at bottom for the legend

    plt.savefig("london_routes.png", dpi=150, bbox_inches="tight")
    print("London route map saved to: london_routes.png")
    plt.show()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    # Fix the random seed so results are the same every time you run this file.
    random.seed(7)

    graph = build_london_map()
    depot = "Waterloo"
    deliveries = ["Peckham", "Kings_Cross", "Whitechapel", "Soho", "Bermondsey"]

    # Choose a random traffic level between moderate and heavy congestion.
    traffic = random.uniform(1.2, 2.2)

    # Build the cost and heuristic functions for this run.
    edge_cost_fn = lambda edge: graph.travel_time_minutes(edge, traffic)
    heuristic_fn = lambda a, b: graph.heuristic_km(a, b)

    # Compute the delivery order for both methods.
    baseline_tour = route_multistop_baseline(graph, depot, deliveries)
    ai_tour = route_multistop_ai(graph, depot, deliveries, edge_cost_fn)

    def tour_cost(tour):
        """Helper: sum up A* costs for each leg of a tour."""
        total = 0.0
        for i in range(len(tour) - 1):
            _, cost = a_star(graph, tour[i], tour[i + 1], edge_cost_fn, heuristic_fn)
            total += cost
        return total

    # Calculate total travel time for each method.
    b_cost = tour_cost(baseline_tour)
    a_cost = tour_cost(ai_tour)

    # Print a formatted comparison report.
    print("=" * 60)
    print("  London Delivery Simulation")
    print("=" * 60)
    print(f"  Depot:            {depot}")
    print(f"  Deliveries:       {deliveries}")
    print(f"  Traffic level:    {traffic:.2f}x  (1.0 = free flow, 2.0 = heavy)")
    print()
    print(f"  Baseline tour:    {' -> '.join(baseline_tour)}")
    print(f"  Baseline time:    {b_cost:.2f} min")
    print()
    print(f"  AI tour:          {' -> '.join(ai_tour)}")
    print(f"  AI time:          {a_cost:.2f} min")
    print()

    # Calculate how much time the AI method saved (and as a percentage).
    saving = b_cost - a_cost
    pct = (saving / b_cost * 100) if b_cost > 0 else 0
    print(f"  Time saved:       {saving:.2f} min  ({pct:.1f}% improvement)")
    print("=" * 60)

    # Draw the side-by-side map comparison.
    draw_london_routes(graph, depot, deliveries, baseline_tour, ai_tour, traffic)


if __name__ == "__main__":
    main()
