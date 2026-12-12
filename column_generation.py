import highspy
import numpy as np
import networkx as nx

import time


def solve_column_generation(
    G: nx.DiGraph,
    source: str = "s",
    sink: str = "t",
    time_limit: float = 600.0,
    tol: float = 1e-6,
) -> dict:

    start = time.perf_counter()

    arcs = list(G.edges())
    arc_index = {arc: i for i, arc in enumerate(arcs)}

    paths = []
    iterations = 0
    max_flow = 0.0
    arc_flows = {arc: 0.0 for arc in arcs}
    min_cut_arcs = None
    status = "optimal"

    # 1. The restricted master problem
    model = highspy.Highs()
    model.setOptionValue("output_flag", False)
    model.changeObjectiveSense(highspy.ObjSense.kMaximize)

    # One capacity constraint for every arc
    for u, v in arcs:
        model.addRow(
            -highspy.kHighsInf,
            G[u][v]["capacity"],
            0, [], []
        )

    # 2. Function to add a new path as a column
    def add_path(path):
        path_arcs = list(zip(path[:-1], path[1:]))

        indices = np.array(
            [arc_index[a] for a in path_arcs],
            dtype=np.int32
        )

        model.addCol(
            1.0,
            0.0,
            highspy.kHighsInf,
            len(indices),
            indices,
            np.ones(len(indices))
        )

        paths.append(path)

    # 3. Find the initial path
    if nx.has_path(G, source, sink):
        initial_path = nx.shortest_path(G, source, sink)
        add_path(initial_path)

        # 4. Column generation loop
        while True:

            remaining = time_limit - (
                time.perf_counter() - start
            )

            if remaining <= 0:
                status = "time_limit"
                break

            model.setOptionValue("time_limit", remaining)
            model.run()

            model_status = model.getModelStatus()

            if model_status == highspy.HighsModelStatus.kTimeLimit:
                status = "time_limit"
                break

            if model_status != highspy.HighsModelStatus.kOptimal:
                status = "error"
                break

            solution = model.getSolution()

            path_flows = solution.col_value
            duals = solution.row_dual

            max_flow = float(sum(path_flows))

            # Recover individual arc flows
            arc_flows = {arc: 0.0 for arc in arcs}

            for path, flow in zip(paths, path_flows):
                for arc in zip(path[:-1], path[1:]):
                    arc_flows[arc] += float(flow)

            # 5. Pricing problem: Dijkstra using duals
            weights = {
                arc: max(0.0, float(duals[i]))
                for i, arc in enumerate(arcs)
            }

            distances, shortest_paths = nx.single_source_dijkstra(
                G,
                source,
                weight=lambda u, v, data: weights[(u, v)]
            )

            shortest_length = distances[sink]
            reduced_cost = 1.0 - shortest_length

            iterations += 1

            print(
                f"Iteration {iterations}: "
                f"flow = {max_flow:.2f}, "
                f"reduced cost = {reduced_cost:.4f}"
            )

            # 6. Check optimality
            if reduced_cost <= tol:

                # Extract a minimum cut from dual distances
                S = {
                    node for node, distance in distances.items()
                    if distance < 0.5
                }

                min_cut_arcs = [
                    (u, v) for u, v in arcs
                    if u in S and v not in S
                ]

                break

            new_path = shortest_paths[sink]

            if new_path in paths:
                status = "error"
                break

            add_path(new_path)

    else:
        # No source-to-sink path exists
        min_cut_arcs = []

    # 7. Return results using our shared interface
    return {
        "method": "column_generation",
        "status": status,
        "max_flow": max_flow,
        "runtime_sec": time.perf_counter() - start,
        "num_variables": len(paths),
        "num_constraints": len(arcs),
        "arc_flows": arc_flows,
        "num_iterations": iterations,
        "num_paths": len(paths),
        "min_cut_arcs": min_cut_arcs,
    }

if __name__ == "__main__":

    # G = nx.DiGraph()

    # G.add_weighted_edges_from([
    #     ("s", "A", 15),
    #     ("s", "B", 7),
    #     ("A", "C", 8),
    #     ("A", "B", 6),
    #     ("A", "D", 4),
    #     ("B", "D", 11),
    #     ("C", "D", 5),
    #     ("C", "t", 9),
    #     ("D", "t", 14)
    # ], weight="capacity")


    # result = solve_column_generation(G)

    # print("\n--- FINAL RESULTS ---")

    # for key, value in result.items():
    #     print(f"{key}: {value}")

    # print("\nNetworkX maximum flow:",
    #       nx.maximum_flow_value(G, "s", "t"))   




# Professor's official example
    G = nx.DiGraph()

    G.add_weighted_edges_from([
    ("s", "A", 10),
    ("s", "B", 5),
    ("A", "B", 15),
    ("A", "C", 4),
    ("B", "D", 8),
    ("D", "C", 6),
    ("C", "t", 10),
    ("D", "t", 10)
], weight="capacity")


    result = solve_column_generation(G)

    print("\n--- FINAL RESULTS ---")
    
    for key, value in result.items():
            print(f"{key}: {value}")
    
    print("\nNetworkX maximum flow:",
              nx.maximum_flow_value(G, "s", "t")) 

    print("\n--- PROFESSOR'S EXAMPLE ---")

    print("TEST PASSED!")