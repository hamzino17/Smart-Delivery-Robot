# Algorithm Flowcharts — Smart Delivery Robot

All diagrams below are written in **Mermaid** syntax.
Render at [https://mermaid.live](https://mermaid.live).

---

## 1. A* Algorithm

```mermaid
flowchart TD
    A([Start]) --> B[Initialise g_score = inf for all nodes\nSet g_score of start = 0]
    B --> C[Initialise f_score = heuristic start to goal\nAdd start to priority queue]
    C --> D{Priority queue\nempty?}
    D -- Yes --> E([Return empty path\nNo route found])
    D -- No --> F[Pop node with lowest f_score]
    F --> G{Node ==\ngoal?}
    G -- Yes --> H[Reconstruct path\nfrom prev map]
    H --> I([Return path and cost])
    G -- No --> J[For each neighbour edge of current node]
    J --> K[Calculate tentative_g =\ng_score current + edge_cost]
    K --> L{tentative_g <\ng_score neighbour?}
    L -- No --> J
    L -- Yes --> M[Update g_score, f_score,\nprev for neighbour]
    M --> N[Push neighbour to\npriority queue]
    N --> J
    J -->|All neighbours done| D
```

---

## 2. Dijkstra's Algorithm

```mermaid
flowchart TD
    A([Start]) --> B[Initialise distances = inf for all nodes\nSet distance of start = 0]
    B --> C[Add start to priority queue with cost 0]
    C --> D{Priority queue\nempty?}
    D -- Yes --> E([Return path and cost])
    D -- No --> F[Pop node with lowest cost]
    F --> G{Current cost !=\nstored distance?}
    G -- Yes --> D
    G -- No --> H{Node == goal?}
    H -- Yes --> I[Reconstruct path\nfrom prev map]
    I --> E
    H -- No --> J[For each neighbour of current node]
    J --> K[new_cost = current_cost + edge_cost]
    K --> L{new_cost <\ndistances neighbour?}
    L -- No --> J
    L -- Yes --> M[Update distances and prev\nfor neighbour]
    M --> N[Push neighbour\nto priority queue]
    N --> J
    J -->|All neighbours done| D
```

---

## 3. Multi-Stop AI Routing (Greedy A*)

```mermaid
flowchart TD
    A([Start]) --> B[Set current = depot\nSet remaining = all deliveries\nInitialise tour = depot]
    B --> C{Any remaining\ndeliveries?}
    C -- No --> D[Append depot to end of tour]
    D --> E([Return complete tour])
    C -- Yes --> F[For each candidate in remaining]
    F --> G[Run A* from current\nto candidate]
    G --> H[Record cost for this candidate]
    H --> F
    F -->|All candidates checked| I[Select candidate with\nlowest A* cost]
    I --> J[Add best candidate to tour\nRemove from remaining\nSet current = best candidate]
    J --> C
```

---

## 4. Multi-Stop Baseline Routing (Nearest Neighbour)

```mermaid
flowchart TD
    A([Start]) --> B[Set current = depot\nSet remaining = all deliveries\nInitialise tour = depot]
    B --> C{Any remaining\ndeliveries?}
    C -- No --> D[Append depot to end of tour]
    D --> E([Return complete tour])
    C -- Yes --> F[Find nearest remaining\ndelivery by straight-line distance]
    F --> G[Add nearest to tour\nRemove from remaining\nSet current = nearest]
    G --> C
```

---

## 5. System Overview Flowchart

```mermaid
flowchart TD
    A([User starts simulation]) --> B[Build city road graph\nAdd nodes and edges]
    B --> C[Define depot and delivery stops]
    C --> D[Sample random traffic multiplier]
    D --> E[Define edge cost function\nbased on traffic]
    E --> F[Run Baseline Routing\nNearest Neighbour]
    E --> G[Run AI Routing\nA* greedy]
    F --> H[Compute baseline tour cost]
    G --> I[Compute AI tour cost]
    H --> J[Compare results\nPrint report]
    I --> J
    J --> K{Visualise?}
    K -- Yes --> L[Draw route comparison\nwith matplotlib]
    K -- No --> M([End])
    L --> M
```

---

## 6. Travel Time Calculation

```mermaid
flowchart TD
    A([Input: edge, traffic_multiplier]) --> B{traffic_multiplier\n<= 0?}
    B -- Yes --> C([Raise ValueError])
    B -- No --> D[effective_speed =\nbase_speed / traffic_multiplier]
    D --> E[hours = distance_km / effective_speed]
    E --> F[minutes = hours * 60]
    F --> G([Return minutes])
```
