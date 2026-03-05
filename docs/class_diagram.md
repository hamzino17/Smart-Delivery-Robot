# UML Class Diagram — Smart Delivery Robot

The diagram below is written in **Mermaid** syntax. Render it at
[https://mermaid.live](https://mermaid.live) or in any Markdown viewer
that supports Mermaid (e.g. GitHub, VS Code with extension).

```mermaid
classDiagram

    class Edge {
        +str to
        +float distance_km
        +float base_speed_kmph
        +str road_class
    }

    class Graph {
        +Dict nodes
        +Dict edges
        +add_node(name, x, y) None
        +add_edge(a, b, distance_km, speed, road_class) None
        +add_undirected_edge(a, b, distance_km, speed, road_class) None
        +heuristic_km(n1, n2) float
        +travel_time_minutes(edge, traffic_multiplier) float
    }

    class Algorithms {
        <<module>>
        +dijkstra(graph, start, goal, edge_cost_fn) Tuple
        +a_star(graph, start, goal, edge_cost_fn, heuristic_fn) Tuple
        +reconstruct_path(prev, start, goal) List
    }

    class Routing {
        <<module>>
        +route_multistop_baseline(graph, depot, deliveries) List
        +route_multistop_ai(graph, depot, deliveries, edge_cost_fn) List
    }

    class Evaluation {
        <<module>>
        +build_evaluation_city() Graph
        +compute_tour_cost(graph, tour, edge_cost_fn) float
        +run_trial(graph, depot, deliveries, traffic) Tuple
        +run_evaluation(num_trials, seed) None
    }

    class Visualise {
        <<module>>
        +build_demo_city() Graph
        +draw_graph_edges(ax, graph) None
        +draw_route(ax, graph, tour, colour, linestyle, label) None
        +draw_nodes(ax, graph, deliveries, depot) None
        +visualise(traffic_multiplier) None
    }

    class LondonMap {
        <<module>>
        +build_london_map() Graph
        +draw_london_routes(graph, depot, deliveries, ...) None
        +main() None
    }

    Graph "1" *-- "many" Edge : contains
    Routing ..> Graph : uses
    Routing ..> Algorithms : calls
    Algorithms ..> Graph : uses
    Algorithms ..> Edge : reads
    Evaluation ..> Graph : uses
    Evaluation ..> Routing : calls
    Evaluation ..> Algorithms : calls
    Visualise ..> Graph : uses
    Visualise ..> Routing : calls
    LondonMap ..> Graph : uses
    LondonMap ..> Routing : calls
    LondonMap ..> Algorithms : calls
```

---

## Key Relationships

| Relationship | Description |
|---|---|
| `Graph` contains `Edge` | The graph's adjacency list stores `Edge` objects |
| `Routing` uses `Algorithms` | The multi-stop router calls `a_star` for each candidate stop |
| `Algorithms` uses `Graph` | A\* and Dijkstra traverse the `Graph` adjacency list |
| `Evaluation` uses `Routing` | Evaluation module calls both routing strategies |
| `Visualise` uses `Routing` | Draws routes produced by both routing functions |
