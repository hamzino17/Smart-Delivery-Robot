"""
london_map.py
=============

A realistic simulation of inner London deliveries using a road network inspired
by actual London geography. This module extends the simple demo city from main.py
into a far more detailed scenario that closely mirrors the challenges a real urban
delivery robot would face.

Why London?
-----------
London is an excellent test case for delivery routing because:
  - It has a complex, non-grid road network with many possible paths between
    any two locations, making route choice genuinely important.
  - Road types vary enormously — the A3, A4, and A40 are fast trunk roads, while
    residential streets in areas like Borough or Bermondsey are slow and narrow.
  - Traffic congestion is a major factor, and the difference in speed between
    roads means A* has real opportunities to find faster routes than simple
    straight-line nearest-neighbour selection.
  - Delivery depots (like Waterloo) are centrally located, which is realistic.

Map representation
------------------
The 22 nodes in this graph are approximate kilometre-offset positions of real
London areas (not GPS coordinates). The x-axis runs west-to-east; the y-axis
runs south-to-north. Road distances and speed limits are based on typical real
values for each road class.

Delivery scenario
-----------------
Depot:      Waterloo (a common central London logistics hub)
Deliveries: Peckham, Kings_Cross, Whitechapel, Soho, Bermondsey
            (spread across different boroughs to test cross-city routing)

This module:
    1. Builds the London-inspired graph.
    2. Computes both routing methods.
    3. Prints a detailed comparison report.
    4. Generates a visualisation if matplotlib is available.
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
# London graph builder
# ---------------------------------------------------------------------------

def build_london_map() -> Graph:
    """
    Constructs a 22-node graph representing a simplified inner London delivery zone.

    Coordinate system
    -----------------
    Coordinates are approximate km-offsets from Waterloo (the depot at 0, 0).
    Positive x = east of Waterloo; negative x = west of Waterloo.
    Positive y = north of Waterloo; negative y = south of Waterloo.
    This matches the rough real-world geography of these London areas.

    Road classes and speeds
    -----------------------
    "A-road" roads are modelled at 40–50 km/h, representing major routes like
    the Embankment, Borough High Street, or City of London streets.
    "B-road" roads use 30–40 km/h for secondary urban roads.
    "residential" roads use 30 km/h for quiet side streets.
    All speed limits are approximate — real London average speeds are often lower
    due to traffic lights, pedestrian crossings, and congestion.

    Returns
    -------
    Graph
        The fully constructed London-inspired road network.
    """
    g = Graph()

    # -----------------------------------------------------------------------
    # Nodes: (name, x_km_offset_from_waterloo, y_km_offset_from_waterloo)
    #
    # The locations are grouped by approximate geographical zone to make the
    # coordinate layout easier to understand.
    # -----------------------------------------------------------------------
    locations = [
        # --- South / Riverside zone (near the Thames on the south bank) ---
        ("Waterloo",      0.0,  0.0),    # Depot — central hub on the South Bank
        ("Borough",       1.5, -0.5),    # Borough Market area, just south of London Bridge
        ("Bermondsey",    3.0, -0.5),    # SE1 area, east of Borough
        ("Elephant",      1.0, -1.5),    # Elephant and Castle roundabout
        ("Peckham",       3.5, -2.5),    # SE15 — south-east delivery zone
        ("Camberwell",    2.0, -2.0),    # SE5 — between Elephant and Peckham

        # --- Central London zone (around the Strand/Temple area) ---
        ("Blackfriars",  -1.0,  0.5),    # Blackfriars Bridge / Fleet Street area
        ("Temple",       -2.0,  0.5),    # Temple, adjacent to the Inns of Court
        ("Charing_Cross",-1.5,  1.0),    # Charing Cross / Trafalgar Square
        ("Holborn",      -1.0,  1.5),    # Holborn, legal district
        ("Aldwych",      -0.5,  1.0),    # Aldwych / Kingsway junction

        # --- North / West End zone ---
        ("Covent_Garden",-1.0,  2.0),    # WC2 — tourist and shopping area
        ("Soho",         -2.0,  2.5),    # W1 — dense mixed-use area, slow residential
        ("Euston",       -2.0,  4.0),    # NW1 — major rail terminus
        ("Kings_Cross",  -1.0,  4.5),    # N1 — major rail hub, delivery target
        ("Islington",     0.5,  4.5),    # N1 — residential/commercial area

        # --- East zone (City of London and East End) ---
        ("Southwark",     0.5,  0.5),    # SE1 — just north of Borough
        ("London_Bridge", 1.0,  0.0),    # EC4 — north bank of London Bridge
        ("Tower_Hill",    2.5,  0.5),    # EC3 — near the Tower of London
        ("Whitechapel",   3.0,  1.5),    # E1 — East End, delivery target
        ("Shoreditch",    2.0,  3.0),    # EC2 / E1 — tech district
        ("Liverpool_St",  2.0,  2.0),    # EC2 — major rail terminus and City hub
    ]

    # Register every location as a named node in the graph.
    for name, x, y in locations:
        g.add_node(name, x, y)

    # -----------------------------------------------------------------------
    # Roads: (from_node, to_node, distance_km, speed_kmph, road_class)
    # Grouped by geographic zone for readability.
    # All roads are added as bidirectional (two-way) connections.
    # -----------------------------------------------------------------------
    roads = [
        # --- Riverside / South Bank ---
        # The A-roads along the South Bank and across London Bridge are key arteries.
        ("Waterloo",      "London_Bridge",  1.2, 40, "A-road"),
        ("Waterloo",      "Blackfriars",    1.0, 40, "A-road"),
        ("Waterloo",      "Southwark",      0.6, 30, "residential"),
        ("London_Bridge", "Borough",        0.8, 35, "A-road"),
        ("London_Bridge", "Tower_Hill",     1.5, 50, "A-road"),     # fast eastbound on the Embankment

        # --- South / Borough to Peckham ---
        # These are slower roads through the dense south London boroughs.
        ("Borough",       "Bermondsey",     1.5, 35, "B-road"),
        ("Borough",       "Elephant",       0.9, 30, "residential"),
        ("Elephant",      "Camberwell",     1.2, 30, "B-road"),
        ("Camberwell",    "Peckham",        2.0, 30, "B-road"),
        ("Bermondsey",    "Peckham",        1.8, 35, "B-road"),

        # --- Central London connections ---
        # A-roads along the Embankment and Strand; slower residential in Covent Garden area.
        ("Blackfriars",   "Temple",         1.0, 40, "A-road"),
        ("Blackfriars",   "Southwark",      0.8, 35, "A-road"),
        ("Temple",        "Charing_Cross",  0.8, 40, "A-road"),
        ("Charing_Cross", "Aldwych",        0.6, 35, "A-road"),
        ("Aldwych",       "Holborn",        0.8, 35, "A-road"),
        ("Aldwych",       "Covent_Garden",  0.7, 30, "residential"),
        ("Holborn",       "Covent_Garden",  0.5, 30, "residential"),
        ("Covent_Garden", "Soho",           0.8, 30, "residential"),

        # --- North / Euston and Kings Cross ---
        # Soho to Euston on a busy A-road; Euston to Kings Cross is short and fast.
        ("Soho",          "Euston",         2.0, 40, "A-road"),
        ("Euston",        "Kings_Cross",    0.7, 40, "A-road"),
        ("Kings_Cross",   "Islington",      1.0, 35, "B-road"),

        # --- East side (City and East End) ---
        # Liverpool Street is a central hub with fast A-road connections to multiple zones.
        ("Southwark",     "Liverpool_St",   2.0, 50, "A-road"),
        ("Tower_Hill",    "Liverpool_St",   1.8, 50, "A-road"),
        ("Tower_Hill",    "Whitechapel",    1.0, 40, "B-road"),
        ("Whitechapel",   "Liverpool_St",   1.2, 40, "A-road"),
        ("Liverpool_St",  "Shoreditch",     0.9, 35, "B-road"),
        ("Shoreditch",    "Islington",      1.5, 35, "B-road"),
        ("Liverpool_St",  "Islington",      2.0, 40, "A-road"),

        # --- Cross-city shortcut routes ---
        # These long A-road connections link different zones of the city and represent
        # major through routes like Holborn Viaduct or the Cannon Street corridor.
        ("Holborn",       "Liverpool_St",   2.5, 50, "A-road"),
        ("Covent_Garden", "Liverpool_St",   2.8, 50, "A-road"),
        ("Kings_Cross",   "Liverpool_St",   2.0, 50, "A-road"),

        # --- Additional south London connections ---
        ("Elephant",      "Borough",        0.8, 30, "residential"),
        ("Waterloo",      "Charing_Cross",  1.2, 40, "A-road"),   # across Waterloo Bridge
    ]

    # Add every road as a two-way connection.
    # We use a single loop over the combined roads list for conciseness.
    for a, b, dist, speed, rtype in roads:
        g.add_undirected_edge(a, b, dist, speed, rtype)

    return g


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------

def draw_london_routes(graph: Graph, depot: str, deliveries: list,
                       baseline_tour: list, ai_tour: list,
                       traffic: float) -> None:
    """
    Generates and saves a side-by-side map of the London delivery routes.

    The figure has two panels:
        Left:  Baseline tour shown as red arrows on the London road network.
        Right: AI tour shown as green arrows on the same network.

    Node colours follow the same convention as visualise.py:
        Blue square  = depot (Waterloo)
        Red circle   = delivery stop
        Grey circle  = other London location (used as routing waypoint)

    Parameters
    ----------
    graph : Graph
        The London road network.
    depot : str
        The depot node name (e.g. "Waterloo").
    deliveries : list of str
        The delivery stop names.
    baseline_tour, ai_tour : list of str
        Ordered node-name lists for each routing method.
    traffic : float
        The traffic multiplier used for this simulation (displayed in title).
    """
    # Abort gracefully if matplotlib is not available.
    if not MATPLOTLIB_AVAILABLE:
        print("matplotlib not available — skipping visualisation.")
        return

    # Create a wide figure to accommodate the denser London map.
    # 18x10 inches gives enough space to show 22 nodes without crowding.
    fig, axes = plt.subplots(1, 2, figsize=(18, 10))
    fig.suptitle(
        f"Smart Delivery Robot — London Delivery Zone\n"
        f"Traffic multiplier: {traffic:.2f}",
        fontsize=14,
        fontweight="bold",
    )

    # Draw the same map twice — once for each routing method.
    for ax, tour, title, colour in [
        (axes[0], baseline_tour, "Baseline Route (Nearest Neighbour)", "#e8340a"),
        (axes[1], ai_tour,       "AI Route (A* with Traffic)",          "#1db954"),
    ]:
        # --- Layer 1: draw all roads as light grey background lines ---
        # We track already-drawn pairs to avoid drawing each undirected road twice.
        drawn = set()
        for node, edges in graph.edges.items():
            for edge in edges:
                # Sort the node-pair to normalise direction (A,B) == (B,A).
                pair = tuple(sorted([node, edge.to]))
                if pair not in drawn:
                    x1, y1 = graph.nodes[node]
                    x2, y2 = graph.nodes[edge.to]
                    ax.plot([x1, x2], [y1, y2], color="#dddddd", linewidth=1.2, zorder=1)
                    drawn.add(pair)

        # --- Layer 2: draw the delivery tour as coloured directional arrows ---
        # Each arrow shows one leg of the journey: from tour[i] to tour[i+1].
        for i in range(len(tour) - 1):
            x1, y1 = graph.nodes[tour[i]]
            x2, y2 = graph.nodes[tour[i + 1]]
            ax.annotate(
                "",
                xy=(x2, y2),        # arrowhead at the destination
                xytext=(x1, y1),    # arrow tail at the origin
                arrowprops=dict(arrowstyle="->", color=colour, lw=2.2),
                zorder=3,
            )

        # --- Layer 3: draw all nodes as coloured dots with name labels ---
        for name, (x, y) in graph.nodes.items():
            if name == depot:
                c, s, m = "#1a73e8", 150, "s"    # blue square = depot
            elif name in deliveries:
                c, s, m = "#e8340a", 120, "o"    # red circle = delivery target
            else:
                c, s, m = "#aaaaaa", 50,  "o"    # grey small circle = other location

            ax.scatter(x, y, color=c, s=s, marker=m, zorder=4)

            # Replace underscores in names for readability on the map label.
            # "Kings_Cross" becomes "Kings Cross", etc.
            ax.text(x + 0.05, y + 0.05, name.replace("_", " "), fontsize=7, zorder=5)

        # --- Panel configuration ---
        # Build the tour display string with spaces instead of underscores.
        tour_str = " -> ".join(t.replace("_", " ") for t in tour)

        ax.set_title(title, fontsize=11)
        ax.set_xlabel("West ← → East (km)")
        ax.set_ylabel("South ← → North (km)")
        ax.grid(True, alpha=0.3)
        ax.set_aspect("equal")   # keep the map undistorted

        # Add a text box showing the full tour order in the bottom-left corner.
        ax.text(
            0.01, 0.01,
            f"Tour:\n{tour_str}",
            transform=ax.transAxes,   # position relative to panel, not data axes
            fontsize=7,
            verticalalignment="bottom",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
        )

    # Shared legend below both panels.
    legend_handles = [
        mpatches.Patch(color="#1a73e8", label="Depot (Waterloo)"),
        mpatches.Patch(color="#e8340a", label="Delivery stops"),
        mpatches.Patch(color="#aaaaaa", label="Other locations"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=3, fontsize=9)

    # Leave 5% margin at the bottom for the legend.
    plt.tight_layout(rect=[0, 0.05, 1, 1])

    plt.savefig("london_routes.png", dpi=150, bbox_inches="tight")
    print("London route map saved to: london_routes.png")
    plt.show()


# ---------------------------------------------------------------------------
# Main simulation
# ---------------------------------------------------------------------------

def main() -> None:
    """
    Runs the full London delivery simulation: builds the map, plans routes,
    prints a comparison report, and generates the visualisation.

    The random seed is fixed to 7 so every run of this file produces
    exactly the same traffic level, the same routes, and the same diagram.
    Change the seed (or remove random.seed()) for different results.
    """
    # Fix the random seed for reproducibility. With seed=7, traffic will
    # always be the same value, making the printed results consistent.
    random.seed(7)

    graph = build_london_map()
    depot = "Waterloo"

    # Five delivery stops spread across different London boroughs.
    # This wide distribution ensures the two routing methods have genuine
    # choices to make about which cross-city route to take.
    deliveries = ["Peckham", "Kings_Cross", "Whitechapel", "Soho", "Bermondsey"]

    # Draw a random traffic level between moderate and heavy congestion.
    # 1.2 = light-moderate; 2.2 = heavy (roads running at ~45% of normal speed).
    traffic = random.uniform(1.2, 2.2)

    # Build the cost function (travel time in minutes) and heuristic (straight-line km).
    edge_cost_fn = lambda edge: graph.travel_time_minutes(edge, traffic)
    heuristic_fn = lambda a, b:  graph.heuristic_km(a, b)

    # Plan the delivery tour for both strategies.
    baseline_tour = route_multistop_baseline(graph, depot, deliveries)
    ai_tour       = route_multistop_ai(graph, depot, deliveries, edge_cost_fn)

    def tour_cost(tour):
        """
        Helper: sums up the A* travel time for each leg of a tour.

        This is the same logic as compute_tour_cost() in evaluation.py,
        but defined locally to keep this file self-contained. For each
        consecutive pair of stops, we run A* and add the cost to the total.
        """
        total = 0.0
        for i in range(len(tour) - 1):
            _, cost = a_star(graph, tour[i], tour[i + 1], edge_cost_fn, heuristic_fn)
            total += cost
        return total

    # Calculate the actual total travel times for each method.
    b_cost = tour_cost(baseline_tour)
    a_cost = tour_cost(ai_tour)

    # -----------------------------------------------------------------------
    # Print the comparison report.
    # The report shows traffic level, both tour orders, their times, and the
    # time saved by the AI approach.
    # -----------------------------------------------------------------------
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

    # Compute the time saved. A positive value means AI was faster.
    # Guard against a zero baseline cost to avoid division by zero.
    saving = b_cost - a_cost
    pct    = (saving / b_cost * 100) if b_cost > 0 else 0
    print(f"  Time saved:       {saving:.2f} min  ({pct:.1f}% improvement)")
    print("=" * 60)

    # Draw the side-by-side map comparison if matplotlib is available.
    draw_london_routes(graph, depot, deliveries, baseline_tour, ai_tour, traffic)


# ---------------------------------------------------------------------------
# Script guard
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    main()
