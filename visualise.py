"""
visualise.py

Route visualisation for the Smart Delivery Robot.

Uses matplotlib to draw:
  - The city road network (all nodes and edges)
  - The baseline route (red dashed line)
  - The AI route (green solid line)
  - Node labels with coordinates

Run this file directly to see a comparison of both routes on the city map.
"""

import random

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
# Graph builder (same as main.py demo city, can be swapped for london_map)
# ---------------------------------------------------------------------------

def build_demo_city() -> Graph:
    g = Graph()
    g.add_node("Depot", 0, 0)
    g.add_node("A", 2, 1)
    g.add_node("B", 4, 0)
    g.add_node("C", 1, 3)
    g.add_node("D", 3, 3)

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
    """Draws all road edges as grey lines in the background."""
    drawn = set()
    for node, edges in graph.edges.items():
        for edge in edges:
            pair = tuple(sorted([node, edge.to]))
            if pair not in drawn:
                x1, y1 = graph.nodes[node]
                x2, y2 = graph.nodes[edge.to]
                ax.plot([x1, x2], [y1, y2], color=colour, linewidth=linewidth, zorder=1)
                drawn.add(pair)


def draw_route(ax, graph: Graph, tour: list, colour: str, linestyle: str, label: str, zorder: int = 2) -> None:
    """Draws a delivery route as a coloured line with arrows."""
    for i in range(len(tour) - 1):
        x1, y1 = graph.nodes[tour[i]]
        x2, y2 = graph.nodes[tour[i + 1]]
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(
                arrowstyle="->",
                color=colour,
                lw=2.0,
                linestyle=linestyle,
            ),
            zorder=zorder,
        )


def draw_nodes(ax, graph: Graph, deliveries: list, depot: str) -> None:
    """Draws nodes with different colours for depot vs delivery stops."""
    for name, (x, y) in graph.nodes.items():
        if name == depot:
            colour = "#1a73e8"  # blue for depot
            marker = "s"
            size = 120
        elif name in deliveries:
            colour = "#e8340a"  # red for delivery stops
            marker = "o"
            size = 100
        else:
            colour = "#888888"  # grey for other nodes
            marker = "o"
            size = 60

        ax.scatter(x, y, color=colour, s=size, marker=marker, zorder=5)
        ax.text(x + 0.1, y + 0.1, name, fontsize=9, fontweight="bold", zorder=6)


# ---------------------------------------------------------------------------
# Main visualisation
# ---------------------------------------------------------------------------

def visualise(traffic_multiplier: float = None) -> None:
    """
    Generates a side-by-side comparison of baseline and AI routes.
    """
    if not MATPLOTLIB_AVAILABLE:
        return

    graph = build_demo_city()
    depot = "Depot"
    deliveries = ["B", "C", "D"]

    if traffic_multiplier is None:
        traffic_multiplier = random.uniform(1.0, 2.0)

    edge_cost_fn = lambda edge: graph.travel_time_minutes(edge, traffic_multiplier)

    baseline_tour = route_multistop_baseline(graph, depot, deliveries)
    ai_tour = route_multistop_ai(graph, depot, deliveries, edge_cost_fn)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(
        f"Smart Delivery Robot — Route Comparison\n"
        f"Traffic multiplier: {traffic_multiplier:.2f}",
        fontsize=14,
        fontweight="bold",
    )

    for ax, tour, title, colour, style in [
        (axes[0], baseline_tour, "Baseline Route\n(Nearest Neighbour)", "#e8340a", "dashed"),
        (axes[1], ai_tour, "AI Route\n(A* with Traffic)", "#1db954", "solid"),
    ]:
        draw_graph_edges(ax, graph)
        draw_route(ax, graph, tour, colour=colour, linestyle=style, label=title)
        draw_nodes(ax, graph, deliveries, depot)

        ax.set_title(title, fontsize=12)
        ax.set_xlabel("X coordinate (km)")
        ax.set_ylabel("Y coordinate (km)")
        ax.set_xlim(-0.5, 5)
        ax.set_ylim(-0.5, 4)
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.3)

        # Tour label
        tour_str = " -> ".join(tour)
        ax.text(
            0.01, 0.01, f"Tour: {tour_str}",
            transform=ax.transAxes,
            fontsize=8,
            verticalalignment="bottom",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.7),
        )

    # Legend
    legend_handles = [
        mpatches.Patch(color="#1a73e8", label="Depot"),
        mpatches.Patch(color="#e8340a", label="Delivery stop"),
        mpatches.Patch(color="#888888", label="Intermediate node"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=3, fontsize=9)

    plt.tight_layout(rect=[0, 0.06, 1, 1])
    plt.savefig("route_comparison.png", dpi=150, bbox_inches="tight")
    print("Route comparison saved to: route_comparison.png")
    plt.show()


if __name__ == "__main__":
    visualise()
