"""Compact arc-flow Integer Linear Programming (ILP) solver for Maximum Flow.

Implements the compact arc-flow formulation from the AOS5 Topic C handout
(PDF p. 10) using HiGHS (``highspy``):

    Maximize    sum_{a in delta^+(s)} x_a
    subject to  sum_{a in delta^-(v)} x_a - sum_{a in delta^+(v)} x_a = 0   for all v in N \\ {s, t}
                0 <= x_a <= u_a                                              for all a in A
                x_a in Z                                                     for all a in A

Assumes that no arc enters the source node ``s`` (``G.in_degree(s) == 0``).
"""

from __future__ import annotations

import time

import highspy
import networkx as nx
import numpy as np


def solve_compact_ilp(
    G: nx.DiGraph,
    source: str = "s",
    sink: str = "t",
    time_limit: float = 600.0,
) -> dict:
    """Solve the maximum flow problem via the compact arc-flow ILP in HiGHS.

    Parameters
    ----------
    G:
        Directed network (``nx.DiGraph``) where each arc stores a positive
        integer ``"capacity"`` attribute and ``G.in_degree(source) == 0``.
    source, sink:
        Source and sink node identifiers (default ``"s"`` and ``"t"``).
    time_limit:
        Solver wall-clock time limit in seconds (default ``600.0``).

    Returns
    -------
    dict
        Standardized solver output dictionary defined in ``ARCHITECTURE.md``.
    """
    if source not in G:
        raise ValueError(f"Source node '{source}' not found in graph.")
    if sink not in G:
        raise ValueError(f"Sink node '{sink}' not found in graph.")
    if source == sink:
        raise ValueError("Source and sink nodes must be distinct.")
    if G.in_degree(source) != 0:
        raise ValueError(
            f"Compact arc-flow formulation assumes no arc enters source '{source}', "
            f"but in_degree('{source}') = {G.in_degree(source)}."
        )

    t_start = time.perf_counter()

    arcs: list[tuple[str, str]] = list(G.edges())
    num_arcs = len(arcs)
    intermediate_nodes: list[str] = [
        node for node in G.nodes() if node != source and node != sink
    ]
    num_constraints = len(intermediate_nodes)

    if num_arcs == 0:
        return {
            "method": "compact_ilp",
            "status": "optimal",
            "max_flow": 0.0,
            "runtime_sec": time.perf_counter() - t_start,
            "num_variables": 0,
            "num_constraints": num_constraints,
            "arc_flows": {},
            "num_iterations": None,
            "num_paths": None,
            "min_cut_arcs": None,
        }

    arc_to_col: dict[tuple[str, str], int] = {arc: idx for idx, arc in enumerate(arcs)}

    # Variable bounds, objective coefficients, and integer var types
    lower_bounds = np.zeros(num_arcs, dtype=np.float64)
    upper_bounds = np.array(
        [float(G[u][v]["capacity"]) for u, v in arcs],
        dtype=np.float64,
    )
    costs = np.array(
        [1.0 if u == source else 0.0 for u, _ in arcs],
        dtype=np.float64,
    )
    col_indices = np.arange(num_arcs, dtype=np.int32)
    integrality = np.full(
        num_arcs,
        highspy.HighsVarType.kInteger,
        dtype=object,
    )

    solver = highspy.Highs()
    solver.setOptionValue("output_flag", False)

    solver.addVars(num_arcs, lower_bounds, upper_bounds)
    solver.changeColsCost(num_arcs, col_indices, costs)
    solver.changeColsIntegrality(num_arcs, col_indices, integrality)
    solver.changeObjectiveSense(highspy.ObjSense.kMaximize)

    # Build flow-conservation rows in Compressed Sparse Row (CSR) format:
    # sum_{u -> node} x_{u, node} - sum_{node -> w} x_{node, w} = 0
    if num_constraints > 0:
        row_starts: list[int] = []
        csr_indices: list[int] = []
        csr_values: list[float] = []

        for node in intermediate_nodes:
            row_starts.append(len(csr_indices))
            entries: list[tuple[int, float]] = []

            for pred in G.predecessors(node):
                if pred != node:
                    entries.append((arc_to_col[(pred, node)], 1.0))
            for succ in G.successors(node):
                if succ != node:
                    entries.append((arc_to_col[(node, succ)], -1.0))

            entries.sort(key=lambda pair: pair[0])
            for col_idx, coeff in entries:
                csr_indices.append(col_idx)
                csr_values.append(coeff)

        row_rhs = np.zeros(num_constraints, dtype=np.float64)
        if len(csr_indices) > 0:
            solver.addRows(
                num_constraints,
                row_rhs,
                row_rhs,
                len(csr_indices),
                np.array(row_starts, dtype=np.int32),
                np.array(csr_indices, dtype=np.int32),
                np.array(csr_values, dtype=np.float64),
            )

    # Enforce end-to-end wall-clock time budget (including model setup)
    remaining_time = float(time_limit) - (time.perf_counter() - t_start)
    if remaining_time <= 0.0:
        return {
            "method": "compact_ilp",
            "status": "time_limit",
            "max_flow": 0.0,
            "runtime_sec": time.perf_counter() - t_start,
            "num_variables": num_arcs,
            "num_constraints": num_constraints,
            "arc_flows": {arc: 0.0 for arc in arcs},
            "num_iterations": None,
            "num_paths": None,
            "min_cut_arcs": None,
        }

    solver.setOptionValue("time_limit", remaining_time)
    solver.run()
    runtime_sec = time.perf_counter() - t_start

    model_status = solver.getModelStatus()
    if model_status == highspy.HighsModelStatus.kOptimal:
        status = "optimal"
    elif model_status == highspy.HighsModelStatus.kTimeLimit:
        status = "time_limit"
    else:
        status = "error"

    info = solver.getInfo()
    solution = solver.getSolution()
    has_feasible = (
        info.primal_solution_status == highspy.kSolutionStatusFeasible
        and solution.value_valid
    )
    col_values = list(solution.col_value) if has_feasible else []

    if len(col_values) == num_arcs:
        arc_flows = {
            arc: (0.0 if abs(val) < 1e-12 else float(val))
            for arc, val in zip(arcs, col_values)
        }
        max_flow = sum(arc_flows[(source, v)] for v in G.successors(source))
        if abs(max_flow) < 1e-12:
            max_flow = 0.0
    else:
        # Fallback to the trivial feasible zero flow if interrupted before an incumbent
        arc_flows = {arc: 0.0 for arc in arcs}
        max_flow = 0.0

    return {
        "method": "compact_ilp",
        "status": status,
        "max_flow": max_flow,
        "runtime_sec": runtime_sec,
        "num_variables": num_arcs,
        "num_constraints": num_constraints,
        "arc_flows": arc_flows,
        "num_iterations": None,
        "num_paths": None,
        "min_cut_arcs": None,
    }
