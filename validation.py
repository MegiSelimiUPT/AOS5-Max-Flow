"""NetworkX reference solver and solution validation utilities.

Provides ground-truth maximum flow / minimum cut computation via NetworkX and
independent feasibility & optimality checks for solver output dictionaries
following the ARCHITECTURE.md specification.
"""

from __future__ import annotations

import networkx as nx

REQUIRED_RESULT_KEYS: tuple[str, ...] = (
    "method",
    "status",
    "max_flow",
    "runtime_sec",
    "num_variables",
    "num_constraints",
    "arc_flows",
    "num_iterations",
    "num_paths",
    "min_cut_arcs",
)


def compute_reference_solution(
    G: nx.DiGraph,
    source: str = "s",
    sink: str = "t",
) -> dict:
    """Compute ground-truth maximum flow and minimum cut using NetworkX."""
    flow_value, flow_dict = nx.maximum_flow(G, source, sink, capacity="capacity")
    cut_value, (reachable, non_reachable) = nx.minimum_cut(
        G, source, sink, capacity="capacity"
    )

    arc_flows = {
        (u, v): float(flow_dict[u][v])
        for u, v in G.edges()
    }
    min_cut_arcs = [
        (u, v)
        for u, v in G.edges()
        if u in reachable and v in non_reachable
    ]

    return {
        "max_flow": float(flow_value),
        "arc_flows": arc_flows,
        "min_cut_value": float(cut_value),
        "min_cut_arcs": min_cut_arcs,
        "min_cut_partition": (reachable, non_reachable),
    }


def validate_solution(
    G: nx.DiGraph,
    result: dict,
    source: str = "s",
    sink: str = "t",
    tol: float = 1e-5,
) -> dict:
    """Validate a solver result dictionary against graph constraints and NetworkX.

    Checks performed:
    1. Presence of all required keys from ``ARCHITECTURE.md``.
    2. Graph structural assumptions (no arc enters ``source``, no arc leaves ``sink``).
    3. Optimality: ``result["max_flow"]`` matches NetworkX ``maximum_flow`` (when
       ``result["status"] == "optimal"``).
    4. Arc flow feasibility (when ``result["arc_flows"]`` is provided):
       - Every arc flow satisfies ``0 <= x_a <= capacity_a`` within ``tol``.
       - Flow conservation holds at every intermediate node ``v not in {source, sink}``.
       - Total flow leaving ``source`` and entering ``sink`` both match ``max_flow``.
    5. Minimum cut validity (when ``result["min_cut_arcs"]`` is provided, e.g. from
       Column Generation):
       - Removing ``min_cut_arcs`` disconnects ``source`` from ``sink``.
       - Sum of capacities of ``min_cut_arcs`` equals the optimal maximum flow.
    """
    errors: list[str] = []

    missing_keys = [k for k in REQUIRED_RESULT_KEYS if k not in result]
    if missing_keys:
        errors.append(f"Result dictionary is missing required keys: {missing_keys}")

    if source not in G:
        errors.append(f"Source node '{source}' is not in graph.")
    elif G.in_degree(source) != 0:
        errors.append(
            f"Graph violates source assumption: in_degree('{source}') = {G.in_degree(source)} != 0."
        )

    if sink not in G:
        errors.append(f"Sink node '{sink}' is not in graph.")
    elif G.out_degree(sink) != 0:
        errors.append(
            f"Graph violates sink assumption: out_degree('{sink}') = {G.out_degree(sink)} != 0."
        )

    ref = compute_reference_solution(G, source=source, sink=sink)
    ref_max_flow = ref["max_flow"]
    reported_flow = float(result.get("max_flow", float("nan")))
    status = result.get("status")

    if status not in ("optimal", "time_limit", "error"):
        errors.append(
            f"Unrecognized solver status '{status}'; expected 'optimal', 'time_limit', or 'error'."
        )

    if status == "optimal":
        if abs(reported_flow - ref_max_flow) > tol:
            errors.append(
                f"Max flow mismatch: solver reported {reported_flow:.6f}, "
                f"NetworkX reference is {ref_max_flow:.6f}."
            )
    elif status == "time_limit":
        if reported_flow < -tol or reported_flow > ref_max_flow + tol:
            errors.append(
                f"Timeout best feasible flow ({reported_flow:.6f}) lies outside valid range "
                f"[0.0, {ref_max_flow:.6f}]."
            )
        if result.get("arc_flows") is None:
            errors.append(
                "Unfinished run (status == 'time_limit') must still return best feasible arc_flows."
            )

    arc_flows = result.get("arc_flows")
    if arc_flows is not None:
        graph_edges = set(G.edges())
        extra_edges = set(arc_flows.keys()) - graph_edges
        if extra_edges:
            errors.append(f"arc_flows contains arcs not present in G: {sorted(extra_edges)[:5]}")

        # Capacity bounds check on every arc
        for u, v, data in G.edges(data=True):
            cap = float(data["capacity"])
            flow = float(arc_flows.get((u, v), 0.0))
            if flow < -tol or flow > cap + tol:
                errors.append(
                    f"Capacity violation on arc ({u}, {v}): flow={flow:.6f}, capacity={cap:.6f}."
                )

        # Flow conservation on intermediate nodes
        for node in G.nodes():
            if node in (source, sink):
                continue
            inflow = sum(float(arc_flows.get((u, node), 0.0)) for u in G.predecessors(node))
            outflow = sum(float(arc_flows.get((node, v), 0.0)) for v in G.successors(node))
            if abs(inflow - outflow) > tol:
                errors.append(
                    f"Flow conservation violated at node '{node}': "
                    f"inflow={inflow:.6f}, outflow={outflow:.6f}."
                )

        # Net flow at source and sink
        source_out = sum(float(arc_flows.get((source, v), 0.0)) for v in G.successors(source))
        sink_in = sum(float(arc_flows.get((u, sink), 0.0)) for u in G.predecessors(sink))
        if abs(source_out - reported_flow) > tol:
            errors.append(
                f"Source outflow ({source_out:.6f}) does not match reported max_flow ({reported_flow:.6f})."
            )
        if abs(sink_in - reported_flow) > tol:
            errors.append(
                f"Sink inflow ({sink_in:.6f}) does not match reported max_flow ({reported_flow:.6f})."
            )

    min_cut_arcs = result.get("min_cut_arcs")
    if min_cut_arcs is not None:
        if status != "optimal":
            errors.append(
                f"min_cut_arcs must be None when status is '{status}' "
                "(minimum cut may only be reported once optimality is established)."
            )
        else:
            invalid_cut_arcs = [arc for arc in min_cut_arcs if not G.has_edge(*arc)]
            if invalid_cut_arcs:
                errors.append(f"min_cut_arcs contains non-existent arcs: {invalid_cut_arcs[:5]}")
            else:
                residual = G.copy()
                residual.remove_edges_from(min_cut_arcs)
                if nx.has_path(residual, source, sink):
                    errors.append(
                        "Reported min_cut_arcs is not a valid s-t cut (s can still reach t after removal)."
                    )
                cut_cap = sum(float(G[u][v]["capacity"]) for u, v in min_cut_arcs)
                if abs(cut_cap - ref_max_flow) > tol:
                    errors.append(
                        f"Reported min_cut_arcs capacity ({cut_cap:.6f}) does not equal "
                        f"optimal max flow ({ref_max_flow:.6f})."
                    )

    return {
        "is_valid": len(errors) == 0,
        "reference_max_flow": ref_max_flow,
        "reported_max_flow": reported_flow,
        "errors": errors,
    }


def assert_valid_solution(
    G: nx.DiGraph,
    result: dict,
    source: str = "s",
    sink: str = "t",
    tol: float = 1e-5,
) -> dict:
    """Validate ``result`` and raise ``AssertionError`` if any check fails."""
    report = validate_solution(G, result, source=source, sink=sink, tol=tol)
    if not report["is_valid"]:
        joined = "\n  - ".join(report["errors"])
        raise AssertionError(f"Solution validation failed:\n  - {joined}")
    return report
