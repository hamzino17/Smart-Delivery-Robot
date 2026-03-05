# Smart Delivery Robot — System Design

**Author:** Hamsa Ahmed
**Module:** BSc Computer Science Final Year Project
**Year:** 2025–2026

---

## 1. Overview

The Smart Delivery Robot is a Python-based simulation system that models an
autonomous urban delivery robot. It uses AI path-finding algorithms to optimise
multi-stop delivery routes, taking into account real-time traffic conditions and
road type constraints.

The system is designed to address the growing problem of urban delivery congestion
in cities like London, where last-mile delivery inefficiency contributes significantly
to traffic and emissions.

---

## 2. Architecture

The system follows a **layered architecture** with clear separation of concerns:

```
+----------------------------------------------------------+
|                    main.py / london_map.py               |
|              (Application entry point / demo)            |
+----------------------------------------------------------+
         |                          |
+------------------+     +----------------------+
|   routing.py     |     |   evaluation.py      |
| (Tour planning)  |     | (Performance metrics)|
+------------------+     +----------------------+
         |
+------------------+
|  algorithms.py   |
| (A*, Dijkstra)   |
+------------------+
         |
+------------------+
|    graph.py      |
| (Road network)   |
+------------------+
```

### Layer Responsibilities

| Layer | Module | Responsibility |
|---|---|---|
| Data | `graph.py` | Define the road network (nodes, edges, travel time) |
| Algorithms | `algorithms.py` | Path-finding (A\*, Dijkstra) |
| Planning | `routing.py` | Multi-stop tour selection |
| Application | `main.py`, `london_map.py` | Entry points, demo scenarios |
| Evaluation | `evaluation.py` | Statistical comparison of approaches |
| Visualisation | `visualise.py` | Matplotlib-based route display |

---

## 3. Data Model

### Node
A **node** represents a physical location (e.g., depot, delivery address, junction).

| Field | Type | Description |
|---|---|---|
| `name` | `str` | Unique identifier for the location |
| `x` | `float` | X-coordinate (km, east-west) |
| `y` | `float` | Y-coordinate (km, north-south) |

### Edge
An **edge** represents a one-way road segment between two nodes.

| Field | Type | Description |
|---|---|---|
| `to` | `str` | Destination node |
| `distance_km` | `float` | Length of the road in km |
| `base_speed_kmph` | `float` | Normal speed in km/h |
| `road_class` | `str` | Road type: A-road, B-road, residential |

### Graph
The **Graph** stores the entire road network:
- `nodes: Dict[str, (float, float)]` — location coordinates
- `edges: Dict[str, List[Edge]]` — adjacency list

---

## 4. Algorithm Design

### 4.1 A* Algorithm

A\* is the primary algorithm used for route selection. It combines:
- **g(n)**: actual cost from the start node to node n
- **h(n)**: heuristic estimate of remaining cost (straight-line distance)
- **f(n) = g(n) + h(n)**: priority score

**Why A\*?**
- More efficient than Dijkstra on large maps because the heuristic directs the search
- Finds the optimal path as long as h(n) never overestimates the true cost
  (admissible heuristic — Euclidean distance in km satisfies this)

**Complexity:**
- Time: O(E log V) in practice (priority queue)
- Space: O(V)

### 4.2 Dijkstra's Algorithm

Dijkstra's is used as the uninformed baseline algorithm:
- Always expands the next cheapest known node
- No heuristic — explores the graph more broadly than A\*
- Guaranteed optimal path for non-negative edge costs

**Complexity:**
- Time: O((V + E) log V)
- Space: O(V)

### 4.3 Multi-Stop Routing

The multi-stop problem is a variant of the **Travelling Salesman Problem (TSP)**.
A greedy nearest-neighbour heuristic is used:

1. Start at the depot
2. At each step, run A\* to every remaining delivery
3. Visit the delivery with the lowest A\* travel cost
4. Repeat until all deliveries are visited
5. Return to the depot

**Baseline comparison:**
The baseline uses straight-line (Euclidean) distance instead of A\* cost, ignoring
traffic and road speeds entirely.

---

## 5. Traffic Modelling

Traffic is modelled as a **multiplier** applied to road speed:

```
effective_speed = base_speed / traffic_multiplier
travel_time_min  = (distance_km / effective_speed) * 60
```

| Traffic multiplier | Meaning |
|---|---|
| 1.0 | Free-flowing traffic |
| 1.5 | Moderate congestion |
| 2.0 | Heavy traffic (speed halved) |
| 2.5+ | Severe congestion |

Traffic multipliers are randomly sampled during simulation to reflect
the unpredictable nature of urban traffic conditions.

---

## 6. Design Decisions

| Decision | Rationale |
|---|---|
| Adjacency list for graph | Efficient for sparse urban networks |
| Frozen dataclass for Edge | Prevents accidental mutation; hashable |
| Separate routing.py from algorithms.py | Single Responsibility Principle |
| Greedy nearest-neighbour for TSP | Computationally feasible; good enough for small delivery sets |
| Straight-line heuristic in A\* | Admissible (never overestimates) — guarantees optimal paths |
| Random traffic simulation | Reflects real-world variability |

---

## 7. Testing Strategy

Testing follows standard software engineering practices using Python's `unittest` framework.

| Test file | What is tested |
|---|---|
| `test_graph.py` | Node/edge creation, heuristic, travel time |
| `test_algorithms.py` | Dijkstra and A\* correctness, optimality, edge cases |
| `test_routing.py` | Tour structure, delivery coverage, comparative performance |

Tests include:
- **Normal cases**: standard inputs with known expected outputs
- **Edge cases**: start == goal, empty delivery list, single delivery
- **Error cases**: invalid nodes, zero traffic multiplier
- **Comparative tests**: AI cost <= baseline cost

---

## 8. Legal, Ethical and Professional Considerations

- **GDPR compliance**: No real personal or location data is used. All road data is
  simulated or based on publicly available information.
- **Safety**: The simulation does not control real hardware. Any future physical
  deployment would require full safety review.
- **BCS Code of Conduct**: Development follows professional standards including
  version control, documentation, and testing.
- **Environmental impact**: The system aims to reduce delivery mileage and therefore
  carbon emissions.
- **AI fairness**: No personal data is used in routing decisions. Routes are based
  only on road geometry and traffic conditions.

---

## 9. Limitations and Future Work

| Limitation | Future improvement |
|---|---|
| Greedy TSP may not find global optimum | Implement dynamic programming or genetic algorithm for TSP |
| Static graph topology | Integrate with live mapping APIs (e.g. OpenStreetMap) |
| Simulated traffic only | Use real-time traffic data feeds |
| No obstacle avoidance | Add sensor simulation layer |
| Single robot only | Extend to multi-robot fleet coordination |
