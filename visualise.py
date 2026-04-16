"""
visualise.py
============

This module generates a side-by-side visual comparison of the two delivery
routing strategies (baseline and AI) on the demo city road network.

The visualisation is built with matplotlib, Python's most widely used 2D
plotting library. The output is a single figure containing two panels:
    - Left panel:  Baseline route (nearest-neighbour by straight-line distance)
                   shown with red dashed arrows.
    - Right panel: AI route (nearest-neighbour by A* travel time)
                   shown with green solid arrows.

Both panels share the same background (grey road network, coloured node dots)
so the only visual difference is the route drawn on top, making it easy to
compare the two strategies at a glance.

If matplotlib is not installed, the module degrades gracefully by printing a
hint and skipping the drawing entirely. This means the rest of the project
(routing, evaluation, tests) still works in environments without a display.

How to run:
    python visualise.py

Output:
    - Displays an interactive plot window.
    - Saves a PNG file named "route_comparison.png" in the current directory.
"""

import random

# Attempt to import matplotlib. If the package is not installed in the current
# Python environment, we catch the ImportError and set a flag. All drawing
# code checks this flag before doing anything, so the module never crashes
# even without matplotlib. A helpful installation hint is printed instead.
try:
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    print("matplotlib not installed. Run: pip install matplotlib")

from graph import Graph
from routing import route_multistop_baseline, route_multistop_ai


# ---------------------------------------------------------------------------
# Graph builder
# ---------------------------------------------------------------------------

def build_demo_city() -> Graph:
    """
    Builds the same small five-node demo city used in main.py.

    This graph is used as the basis for the visualisation. It is intentionally
    small so the resulting diagram is clear and easy to read. Each node has
    (x, y) coordinates that control where it appears on the plot.

    Returns
    -------
    Graph
        The demo city road network.
    """
    g = Graph()

    # Five locations with 2D map coordinates.
    g.add_node("Depot", 0, 0)
    g.add_node("A", 2, 1)
    g.add_node("B", 4, 0)
    g.add_node("C", 1, 3)
    g.add_node("D", 3, 3)

    # Five bidirectional roads of varying speeds and types.
    g.add_undirected_edge("Depot", "A", 2, 40, "residential")
    g.add_undirected_edge("A", "B", 2, 50, "A-road")
    g.add_undirected_edge("Depot", "C", 3, 30, "residential")
    g.add_undirected_edge("C", "D", 2, 35, "B-road")
    g.add_undirected_edge("D", "B", 2, 45, "A-road")

    return g


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------

def draw_graph_edges(ax, graph: Graph, colour: str = "#cccccc", linewidth: float = 1.5) -> None:
    """
    Draws all road edges as thin grey lines to form the background road network.

    This function renders every road in the graph as a plain line between its
    two endpoints. These grey lines represent the full road network — the "map"
    that both routing methods operate on. The actual delivery route is drawn on
    top by draw_route().

    Because the graph stores directed edges (both A->B and B->A for each road),
    we need to be careful not to draw the same road twice. We use a 'drawn' set
    that stores each pair of connected nodes as a sorted tuple — e.g. both
    ("A", "B") and ("B", "A") become ("A", "B") after sorting, so we only draw
    the road once.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The subplot panel to draw on.
    graph : Graph
        The road network containing nodes (positions) and edges (roads).
    colour : str
        Hex colour string for the road lines. Default is light grey.
    linewidth : float
        Thickness of the road lines in points.
    """
    # Set of already-drawn road pairs, used to skip duplicates.
    drawn = set()

    for node, edges in graph.edges.items():
        for edge in edges:
            # Normalise the pair to a sorted tuple so that (A, B) and (B, A)
            # are treated as the same road and drawn only once.
            pair = tuple(sorted([node, edge.to]))

            if pair not in drawn:
                # Retrieve the (x, y) screen coordinates of each road endpoint.
                x1, y1 = graph.nodes[node]
                x2, y2 = graph.nodes[edge.to]

                # ax.plot draws a straight line between the two points.
                # zorder=1 ensures the road is drawn underneath nodes and routes.
                ax.plot([x1, x2], [y1, y2], color=colour, linewidth=linewidth, zorder=1)

                # Mark this pair as drawn so we don't draw it again.
                drawn.add(pair)


def draw_route(ax, graph: Graph, tour: list, colour: str, linestyle: str, label: str, zorder: int = 2) -> None:
    """
    Draws the delivery tour as a series of coloured arrows between consecutive stops.

    Each arrow represents one leg of the journey: the arrowhead points towards
    the destination and the tail starts at the origin. Using arrows instead of
    plain lines makes the direction of travel immediately visible.

    The matplotlib annotate() function is used to draw annotated arrows. Although
    typically used to add labels to chart features, annotate() also supports
    arrow drawing via the arrowprops parameter. Setting the text to "" and
    specifying xy (arrow tip) and xytext (arrow tail) creates a pure arrow.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The subplot panel to draw on.
    graph : Graph
        Used to look up the (x, y) coordinates of each stop by name.
    tour : list of str
        Ordered list of node names in the tour (e.g. ["Depot", "A", "B", "Depot"]).
    colour : str
        Hex colour for the arrow. Red for baseline, green for AI.
    linestyle : str
        Line style for the arrow shaft ("solid" or "dashed").
    label : str
        Description of this route (used in legend if needed).
    zorder : int
        Drawing layer. Higher numbers are drawn on top. Default 2 places routes
        above roads (zorder=1) but below nodes (zorder=5).
    """
    # Iterate over each consecutive pair of stops: (tour[0], tour[1]), (tour[1], tour[2]), etc.
    for i in range(len(tour) - 1):
        x1, y1 = graph.nodes[tour[i]]       # start of this leg
        x2, y2 = graph.nodes[tour[i + 1]]   # end of this leg

        # ax.annotate with arrowprops draws an arrow between two points.
        # xy       = the tip of the arrowhead (destination)
        # xytext   = the tail of the arrow (origin)
        # arrowstyle "->" gives a standard open-headed arrow.
        ax.annotate(
            "",                  # no text attached to the annotation
            xy=(x2, y2),         # arrowhead points at the destination
            xytext=(x1, y1),     # arrow tail at the origin
            arrowprops=dict(
                arrowstyle="->",
                color=colour,
                lw=2.0,
                linestyle=linestyle,
            ),
            zorder=zorder,
        )


def draw_nodes(ax, graph: Graph, deliveries: list, depot: str) -> None:
    """
    Draws each location as a coloured dot with a text label.

    Nodes are colour-coded by their role in the delivery scenario:
        Blue square  — the depot (where the robot starts and finishes).
        Red circle   — a delivery stop (the robot must visit this location).
        Grey circle  — an intermediate node (not a delivery target, but part
                       of the road network and possibly used as a waypoint).

    matplotlib's scatter() function plots individual points. The 's' parameter
    controls the marker size, and 'marker' controls the shape ('s' for square,
    'o' for circle). Text labels are placed slightly offset from each dot using
    ax.text() to prevent labels from overlapping with the markers.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The subplot panel to draw on.
    graph : Graph
        Provides the (x, y) position and name for every node.
    deliveries : list of str
        The delivery stop names (drawn in red).
    depot : str
        The depot name (drawn in blue).
    """
    for name, (x, y) in graph.nodes.items():
        # Choose appearance based on the node's role.
        if name == depot:
            colour = "#1a73e8"   # Google blue — the depot is distinctive
            marker = "s"         # square marker ('s' = square in matplotlib)
            size   = 120         # slightly larger to make the depot stand out
        elif name in deliveries:
            colour = "#e8340a"   # red — delivery stops are highlighted
            marker = "o"         # circle
            size   = 100
        else:
            colour = "#888888"   # grey — intermediate/unlabelled nodes
            marker = "o"
            size   = 60          # smaller to de-emphasise non-delivery nodes

        # Plot the dot. zorder=5 ensures nodes appear above roads and routes.
        ax.scatter(x, y, color=colour, s=size, marker=marker, zorder=5)

        # Place the node's name slightly up-right of its dot to avoid overlap.
        # fontweight="bold" makes the labels readable against the background.
        ax.text(x + 0.1, y + 0.1, name, fontsize=9, fontweight="bold", zorder=6)


# ---------------------------------------------------------------------------
# Main visualisation function
# ---------------------------------------------------------------------------

def visualise(traffic_multiplier: float = None) -> None:
    """
    Produces and saves a two-panel route comparison diagram.

    The figure shows the same road network twice:
        Left panel:  The baseline tour drawn as red dashed arrows.
        Right panel: The AI tour drawn as green solid arrows.

    A text box at the bottom of each panel shows the full tour order so the
    viewer can see exactly which stops are visited and in what sequence.

    Parameters
    ----------
    traffic_multiplier : float, optional
        The traffic level to use when computing the AI route. If None, a
        random value between 1.0 and 2.0 is chosen. Pass a specific value
        (e.g. 1.5) for a deterministic, reproducible diagram.
    """
    # Skip everything if matplotlib is not available in this environment.
    if not MATPLOTLIB_AVAILABLE:
        return

    graph     = build_demo_city()
    depot     = "Depot"
    deliveries = ["B", "C", "D"]

    # If no traffic level was specified, pick a random one to make each
    # run of the visualisation slightly different and more interesting.
    if traffic_multiplier is None:
        traffic_multiplier = random.uniform(1.0, 2.0)

    # Build the edge cost function for this traffic level.
    # This lambda is passed to the AI routing function and to A* inside it.
    edge_cost_fn = lambda edge: graph.travel_time_minutes(edge, traffic_multiplier)

    # Compute both routes. The baseline ignores edge_cost_fn entirely;
    # the AI route uses it to pick the next stop based on real travel time.
    baseline_tour = route_multistop_baseline(graph, depot, deliveries)
    ai_tour       = route_multistop_ai(graph, depot, deliveries, edge_cost_fn)

    # -----------------------------------------------------------------------
    # Create the figure layout.
    # plt.subplots(1, 2) creates a figure with 1 row and 2 columns of panels.
    # figsize=(14, 6) sets the total figure width to 14 inches and height to 6.
    # fig.suptitle() adds a shared title above both panels.
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(
        f"Smart Delivery Robot — Route Comparison\n"
        f"Traffic multiplier: {traffic_multiplier:.2f}",
        fontsize=14,
        fontweight="bold",
    )

    # -----------------------------------------------------------------------
    # Draw both panels using the same code, just with different data.
    # zip() pairs each axis with its corresponding tour, title, colour, and style.
    # -----------------------------------------------------------------------
    for ax, tour, title, colour, style in [
        (axes[0], baseline_tour, "Baseline Route\n(Nearest Neighbour)", "#e8340a", "dashed"),
        (axes[1], ai_tour,       "AI Route\n(A* with Traffic)",          "#1db954", "solid"),
    ]:
        # Layer 1: draw the grey road network as the background.
        draw_graph_edges(ax, graph)

        # Layer 2: draw the delivery route on top as coloured arrows.
        draw_route(ax, graph, tour, colour=colour, linestyle=style, label=title)

        # Layer 3: draw nodes and labels on top of everything.
        draw_nodes(ax, graph, deliveries, depot)

        # Configure the panel appearance.
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("X coordinate (km)")
        ax.set_ylabel("Y coordinate (km)")
        ax.set_xlim(-0.5, 5)       # leave a small margin around the graph
        ax.set_ylim(-0.5, 4)
        ax.set_aspect("equal")     # equal aspect ratio prevents the map looking stretched
        ax.grid(True, alpha=0.3)   # faint grid lines for reference

        # Add a text box at the bottom of the panel showing the full tour order.
        # transform=ax.transAxes means coordinates are in axis-fraction space
        # (0,0 = bottom-left corner, 1,1 = top-right corner of the panel).
        # This keeps the text box fixed relative to the panel regardless of
        # the actual data axis limits.
        tour_str = " -> ".join(tour)
        ax.text(
            0.01, 0.01,
            f"Tour: {tour_str}",
            transform=ax.transAxes,
            fontsize=8,
            verticalalignment="bottom",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.7),
        )

    # -----------------------------------------------------------------------
    # Shared legend at the bottom of the figure.
    # mpatches.Patch creates a coloured rectangle for use in a legend entry.
    # fig.legend() (not ax.legend()) adds a legend to the figure level,
    # centred at the bottom (loc="lower center").
    # ncol=3 arranges the three legend items in a single horizontal row.
    # -----------------------------------------------------------------------
    legend_handles = [
        mpatches.Patch(color="#1a73e8", label="Depot"),
        mpatches.Patch(color="#e8340a", label="Delivery stop"),
        mpatches.Patch(color="#888888", label="Intermediate node"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=3, fontsize=9)

    # plt.tight_layout adjusts spacing to avoid overlapping labels.
    # The rect=[left, bottom, right, top] parameter leaves a 6% margin at the
    # bottom of the figure so the shared legend doesn't overlap the panels.
    plt.tight_layout(rect=[0, 0.06, 1, 1])

    # Save the diagram as a PNG file and display it in an interactive window.
    plt.savefig("route_comparison.png", dpi=150, bbox_inches="tight")
    print("Route comparison saved to: route_comparison.png")
    plt.show()


# ---------------------------------------------------------------------------
# Script guard
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    visualise()
