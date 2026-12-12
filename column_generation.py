
"""Maximum flow by path-based column generation."""

import time

import highspy
import networkx as nx
import numpy as np


def solve_column_generation(
    G: nx.DiGraph,
    source: str = "s",
    sink: str = "t",
    time_limit: float = 600.0,
    tol: float = 1e-6,
    verbose: bool = False,
) -> dict:
    """Solve the path-flow LP using HiGHS and Dijkstra pricing.

    Assumes a directed graph with positive integer arc capacities,
    no arcs entering the source and no arcs leaving the sink.
    Returns results in the project's shared solver format.
    """
    start = time.perf_counter()

    def remaining_time():
        return time_limit - (time.perf_counter() - start)

    if source == sink or source not in G or sink not in G:
        raise ValueError("Invalid source or sink.")

    if G.in_degree(source) or G.out_degree(sink):
        raise ValueError("No arcs may enter the source or leave the sink.")

    arcs = list(G.edges())
    arc_index = {arc: i for i, arc in enumerate(arcs)}

    paths = []
    best_path_flows = []
    max_flow = 0.0
    iterations = 0
    min_cut_arcs = None
    status = "optimal"

    def recover_arc_flows():
        """Sum path flows on every arc, including unused arcs."""

        arc_flows = {arc: 0.0 for arc in arcs}

        for path, flow in zip(paths, best_path_flows):
            for arc in zip(path[:-1], path[1:]):
                arc_flows[arc] += float(flow)

        return arc_flows

    def finish():
        """Return the best feasible flow and the shared statistics."""

        arc_flows = recover_arc_flows()
        runtime = time.perf_counter() - start
        final_status = status

        if final_status == "optimal" and runtime >= time_limit:
            final_status = "time_limit"

        return {
            "method": "column_generation",
            "status": final_status,
            "max_flow": max_flow,
            "runtime_sec": runtime,
            "num_variables": len(paths),
            "num_constraints": len(arcs),
            "arc_flows": arc_flows,
            "num_iterations": iterations,
            "num_paths": len(paths),
            "min_cut_arcs": min_cut_arcs if final_status == "optimal" else None,
        }

    # 1. Create the restricted master problem (RMP).

    # Handle a zero time budget or a network without an s-t path first.
    if remaining_time() <= 0:
        status = "time_limit"
        return finish()

    if not nx.has_path(G, source, sink):
        min_cut_arcs = []
        return finish()

    rmp = highspy.Highs()
    rmp.setOptionValue("output_flag", False)
    rmp.changeObjectiveSense(highspy.ObjSense.kMaximize)

    # One capacity constraint per arc.
    for u, v in arcs:

        if remaining_time() <= 0:
            status = "time_limit"
            return finish()

        rmp.addRow(
            -highspy.kHighsInf,
            G[u][v]["capacity"],
            0, [], []
        )

    # 2. Add a path as a new decision variable (column).

    def add_path(path):

        path_arcs = list(zip(path[:-1], path[1:]))

        indices = np.array(
            [arc_index[arc] for arc in path_arcs],
            dtype=np.int32
        )

        coefficients = np.ones(len(indices))

        rmp.addCol(
            1.0,                 # Objective coefficient
            0.0,                 # Lower bound on path flow
            highspy.kHighsInf,   # Upper bound on path flow
            len(indices),        # Number of capacity rows used
            indices,             # Indices of these rows
            coefficients,        # Coefficient 1 in each row
        )

        paths.append(path)

    # 3. Start with one path containing the fewest arcs.

    initial_path = nx.shortest_path(G, source, sink)

    if remaining_time() <= 0:
        status = "time_limit"
        return finish()

    add_path(initial_path)

    # 4. Solve the RMP and retrieve primal and dual solutions.

    while True:

        remaining = remaining_time()

        if remaining <= 0:
            status = "time_limit"
            break

        # HiGHS counts cumulative LP solve time across repeated runs.
        # Add the time already spent inside HiGHS to the remaining budget.
        rmp.setOptionValue(
            "time_limit",
            rmp.getRunTime() + remaining
        )

        rmp.run()
        model_status = rmp.getModelStatus()

        # Handle an interrupted LP solve.
        if model_status == highspy.HighsModelStatus.kTimeLimit:

            status = "time_limit"
            solution = rmp.getSolution()
            info = rmp.getInfo()

            # Keep the interrupted solution if it is feasible
            # and improves our previous solution.
            if (
                solution.value_valid
                and info.primal_solution_status
                == int(highspy.kSolutionStatusFeasible)
            ):
                candidate_flow = float(sum(solution.col_value))

                if candidate_flow > max_flow:
                    max_flow = candidate_flow
                    best_path_flows = list(solution.col_value)

            break

        if model_status != highspy.HighsModelStatus.kOptimal:
            status = "error"
            break

        solution = rmp.getSolution()

        best_path_flows = list(solution.col_value)
        max_flow = float(sum(best_path_flows))
        duals = solution.row_dual

        if remaining_time() <= 0:
            status = "time_limit"
            break

        # 5. Pricing: Dijkstra using dual variables.

        # Clip tiny negative numerical errors to zero.
        dual_weights = {
            arc: max(0.0, float(duals[i]))
            for i, arc in enumerate(arcs)
        }

        distances, shortest_paths = nx.single_source_dijkstra(
            G,
            source,
            weight=lambda u, v, data: dual_weights[(u, v)]
        )

        reduced_cost = 1.0 - distances[sink]
        iterations += 1

        if verbose:
            print(
                f"Iteration {iterations}: "
                f"flow = {max_flow:.2f}, "
                f"reduced cost = {reduced_cost:.4f}"
            )

        if remaining_time() <= 0:
            status = "time_limit"
            break

        # 6. Check optimality and extract the minimum cut.

        if reduced_cost <= tol:

            # Identify the source side using dual distances.
            source_side = {
                node for node, distance in distances.items()
                if distance < 0.5
            }

            min_cut_arcs = [
                (u, v) for u, v in arcs
                if u in source_side and v not in source_side
            ]

            cut_capacity = sum(
                G[u][v]["capacity"]
                for u, v in min_cut_arcs
            )

            # Verify the cut against the computed maximum flow.
            if (
                sink in source_side
                or abs(cut_capacity - max_flow) > tol
            ):

                # Numerical fallback using our computed arc flows.
                arc_flows = recover_arc_flows()

                residual = nx.DiGraph()
                residual.add_nodes_from(G.nodes())

                for u, v in arcs:

                    flow = arc_flows[(u, v)]

                    if G[u][v]["capacity"] - flow > tol:
                        residual.add_edge(u, v)

                    if flow > tol:
                        residual.add_edge(v, u)

                source_side = {
                    source
                } | nx.descendants(residual, source)

                min_cut_arcs = [
                    (u, v) for u, v in arcs
                    if u in source_side and v not in source_side
                ]

                cut_capacity = sum(
                    G[u][v]["capacity"]
                    for u, v in min_cut_arcs
                )

                if (
                    sink in source_side
                    or abs(cut_capacity - max_flow) > tol
                ):
                    status = "error"

            break

        # Add the improving path and solve again.
        new_path = shortest_paths[sink]

        if new_path in paths:
            status = "error"
            break

        add_path(new_path)

    # 7. Recover arc flows and return the shared result dictionary.

    return finish()
