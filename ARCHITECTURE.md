# Project Structure & Shared Interface Specification

This document defines the agreed repository layout, network data format, and common solver interface for **AOS5 Topic C (Column Generation vs. Compact ILP for Maximum Flow)** so that Part 1 and Part 2 can be developed in parallel without merge conflicts and integrated seamlessly for benchmarking.

---

## 1. Repository Layout & Ownership

```text
AOS5-Max-Flow/
├── README.md
├── ARCHITECTURE.md           # Shared structure & interface specification (this file)
├── requirements.txt          # Shared Python dependencies
├── column_generation.py      # [Part 1] RMP (HiGHS LP), Dijkstra pricing, min-cut extraction
├── compact_ilp.py            # [Part 2] Arc-flow Compact ILP (HiGHS MIP)
├── instances.py              # [Part 2] 6-node PDF toy instance, random graphs, N×N grid instances
├── validation.py             # [Part 2] NetworkX ground-truth comparison & flow feasibility checks
├── plots.py                  # [Part 2] Log-scale runtime scalability plots & small network plots
├── tests.py                  # Quick verification script on the 6-node example & small instances
├── benchmark.py              # [Part 2] Full scalability benchmark (5×5 to 50×50, 3 instances/size, 600s)
└── results/                  # Generated CSV benchmark tables and figures for the report
```

Keeping `column_generation.py` and `compact_ilp.py` in separate modules ensures both parts can be implemented and tested independently without file conflicts.

---

## 2. Environment Setup

Install the shared dependencies inside a virtual environment:

```bash
pip install -r requirements.txt
```

Both methods use **HiGHS (`highspy`)** to satisfy the experimental protocol requirement of running on the same solver.

---

## 3. Shared Network Format (`networkx.DiGraph`)

All solvers, generators, and validation helpers exchange directed graphs as a `networkx.DiGraph` object with the following conventions:

1. **Node IDs (`str`)**:
   - Source node: `"s"`
   - Sink node: `"t"`
   - Intermediate nodes: string identifiers, e.g. `"A"`, `"B"`, `"C"`, `"D"` for the 6-node illustrative network (PDF p. 9), and `"r_c"` (such as `"0_0"`, `"0_1"`, ...) for grid networks.
2. **Arc Capacities (`int`)**:
   - Every directed arc `(u, v)` stores a positive integer capacity under the `"capacity"` attribute:
     ```python
     G.add_edge("s", "0_0", capacity=101)  # 20 * N + 1 for N = 5
     G.add_edge("0_0", "0_1", capacity=14)
     ```
3. **Source & Sink Directionality**:
   - **No arc enters `"s"`** (`G.in_degree("s") == 0`), as required by the compact arc-flow formulation in the project handout.
   - **No arc leaves `"t"`** (`G.out_degree("t") == 0`).
4. **Grid Network Protocol (PDF p. 11)**:
   - Grid sizes: `5×5`, `10×10`, `20×20`, `30×30`, and `50×50` (`3` instances per size using fixed deterministic seeds so both methods always run on identical instances).
   - Adjacent grid nodes have directed arcs in **both directions**, each with an independent random integer capacity in `[1, 20]`.
   - `"s"` connects to every node in the **left column** (`c = 0`), and every node in the **right column** (`c = N - 1`) connects to `"t"`, with integer capacity `20 * N + 1` (strictly exceeding the `20 * N` global upper bound on internal horizontal flow, so the bottleneck cut lies strictly inside the grid).

---

## 4. Common Solver Interface

To allow `tests.py` and `benchmark.py` to call both algorithms interchangeably, both solver modules expose a main function with the same signature and return dictionary structure.

### Function Signatures

In `column_generation.py`:
```python
def solve_column_generation(
    G: nx.DiGraph,
    source: str = "s",
    sink: str = "t",
    time_limit: float = 600.0,
    tol: float = 1e-6,
) -> dict:
    ...
```

In `compact_ilp.py`:
```python
def solve_compact_ilp(
    G: nx.DiGraph,
    source: str = "s",
    sink: str = "t",
    time_limit: float = 600.0,
) -> dict:
    ...
```

### Standard Return Dictionary

Both functions return a `dict` with the following keys (covering all metrics required for the final report):

```python
{
    "method": str,              # "column_generation" or "compact_ilp"
    "status": str,              # "optimal", "time_limit", or "error"
    "max_flow": float,          # Best / optimal total s-t flow value found
    "runtime_sec": float,       # Total wall-clock solve time in seconds
    "num_variables": int,       # Compact ILP: |A|; Column Generation: total path columns in final RMP
    "num_constraints": int,     # Compact ILP: |N| - 2 flow conservation rows; CG: |A| arc capacity rows
    "arc_flows": dict,          # {(u, v): float} flow on every arc in G (for validation & visualization)

    # Column Generation specific metrics (set to None in Compact ILP):
    "num_iterations": int | None,   # Number of master-pricing iterations
    "num_paths": int | None,        # Total number of paths generated (including initial path(s))
    "min_cut_arcs": list | None,    # List of (u, v) tuples forming the minimum cut (ONLY if status == "optimal")
}
```

### Time Limit & Unfinished Run Semantics

1. **End-to-End Wall-Clock Budget**: `time_limit` (600 seconds in the benchmark protocol) applies to the **entire solver execution** — i.e., the full master-and-pricing loop in Column Generation (passing the remaining time budget to each LP solve rather than 600 seconds per LP), and total model construction plus MIP solve time in Compact ILP.
2. **Best Feasible Flow on Timeout**: When a run terminates early due to the time limit (`status == "time_limit"`), the solver returns the **best feasible `s-t` flow** (`max_flow` and `arc_flows`) found up to that point (defaulting to `0.0` flow on all arcs if no non-trivial feasible solution was completed yet).
3. **Minimum Cut Only at Optimality**: In Column Generation, dual variables only define a valid minimum `s-t` cut once pricing proves no augmenting path with length `< 1` exists. Therefore, `min_cut_arcs` is populated **only when `status == "optimal"`**, and must be `None` whenever `status != "optimal"` (as well as in Compact ILP).
