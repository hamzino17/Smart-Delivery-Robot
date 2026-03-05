# Smart Delivery Robot

**BSc Computer Science Final Year Project**
**Author:** Hamsa Ahmed
**Year:** 2025–2026

---

## Project Overview

Cities are becoming increasingly congested due to the growth of online shopping and
last-mile delivery traffic. This project develops a **Smart Delivery Robot** — an
automated routing system that uses AI path-finding algorithms to plan the fastest,
least-congested delivery routes in an urban environment.

The system is motivated by real-world experience as a delivery driver in London,
where roadworks, traffic jams, and constant construction make timely deliveries
very difficult. The robot selects optimal routes using **A\*** and **Dijkstra's**
algorithms, considers real-time traffic conditions, and compares its performance
against a naive baseline routing method.

---

## Aims and Objectives

**Aims:**
1. Design and build a Python-based Smart Delivery Robot that can move and deliver items autonomously.
2. Improve delivery routes to reduce city traffic and lower emissions.
3. Show how AI and sensor data can help the robot make smart travel decisions.

**Objectives:**
1. Implement A\* and Dijkstra's algorithms to find optimal delivery routes.
2. Model a realistic road network with speed limits, road types, and traffic multipliers.
3. Build a simulation to test how the robot performs under various traffic conditions.
4. Measure and compare delivery time and route efficiency between baseline and AI approaches.
5. Visualise routes on a city map using matplotlib.
6. Evaluate how the AI approach reduces travel time versus a naive nearest-neighbour baseline.

---

## Project Structure

```
Smart_delivery_robot/
├── main.py              # Entry point — runs the demo simulation
├── graph.py             # Road network graph (nodes, edges, travel time)
├── algorithms.py        # A* and Dijkstra path-finding algorithms
├── routing.py           # Multi-stop routing (baseline and AI)
├── evaluation.py        # Evaluation module — compares baseline vs AI
├── visualise.py         # Route visualisation using matplotlib
├── london_map.py        # Realistic London-based city road network
├── requirements.txt     # Python dependencies
├── tests/
│   ├── test_graph.py        # Unit tests for Graph class
│   ├── test_algorithms.py   # Unit tests for A* and Dijkstra
│   └── test_routing.py      # Unit tests for routing functions
└── docs/
    ├── design.md            # Architecture and system design
    ├── class_diagram.md     # UML class diagram (Mermaid)
    └── flowcharts.md        # Algorithm flowcharts
```

---

## Technologies Used

| Technology | Purpose |
|---|---|
| Python 3.10+ | Core programming language |
| `heapq` | Priority queue for A\* and Dijkstra |
| `matplotlib` | Route visualisation |
| `dataclasses` | Structured Edge/Node data |
| `unittest` | Unit testing framework |

---

## Algorithms

### A\* (A-Star)
A\* is an informed search algorithm that uses:
- **g(n)**: actual cost from the start to node n
- **h(n)**: heuristic estimate (straight-line distance) from n to the goal
- **f(n) = g(n) + h(n)**: the combined score used to prioritise nodes

A\* is generally faster than Dijkstra because the heuristic guides the search
towards the goal rather than exploring in all directions equally.

### Dijkstra's Algorithm
Dijkstra's is an uninformed search algorithm that:
- Always expands the node with the smallest known cost
- Guarantees the optimal (shortest/cheapest) path
- Does not use a heuristic — explores more nodes than A\*

### Multi-Stop Routing
Both algorithms are wrapped in a greedy nearest-neighbour loop:
- At each step, the robot picks the cheapest next delivery to visit
- This approximates the Travelling Salesman Problem (TSP) for practical delivery scenarios

---

## How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the main demo
```bash
python main.py
```

### 3. Run the full evaluation
```bash
python evaluation.py
```

### 4. Run the London map simulation
```bash
python london_map.py
```

### 5. Visualise routes
```bash
python visualise.py
```

### 6. Run unit tests
```bash
python -m pytest tests/ -v
```

---

## Evaluation

The `evaluation.py` module runs **100 trials** with random traffic conditions and
compares:

| Metric | Baseline (Nearest Neighbour) | AI (A\* with traffic) |
|---|---|---|
| Average total time (min) | Higher | Lower |
| Best route selection | Straight-line distance | Real road cost + traffic |
| Traffic awareness | None | Full |
| Route quality | Acceptable | Optimised |

---

## Legal, Ethical, and Professional Considerations

- **GDPR**: Any GPS or mapping data used must comply with data protection laws.
- **Safety**: The robot's AI decisions must not harm people or property.
- **BCS Code of Conduct**: Development follows professional software engineering standards.
- **Environmental**: The system aims to reduce emissions by minimising unnecessary driving.
- **Testing**: All testing is conducted in a controlled simulation to avoid real-world safety risks.
- **AI Fairness**: All AI decisions are manually reviewed to ensure they are fair and unbiased.

---

## References

- Mohsen, 2024 — AI-Driven Optimisation of Urban Logistics
- European Transport Research Review, 2024 — Autonomous last-mile delivery robots
- Kovacic et al., 2024 — Regulating sidewalk delivery robots
- Luen et al., 2022 — Consumer acceptance of autonomous delivery robots

---

## Version Control

This project uses Git for version control and is hosted on GitHub:
[https://github.com/hamzino17/Smart-Delivery-Robot](https://github.com/hamzino17/Smart-Delivery-Robot)
