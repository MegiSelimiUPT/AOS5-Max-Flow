"""Automated verification suite for AOS5 Topic C maximum flow solvers.

Validates:
- Instance generators (6-node PDF toy example, N x N grids, random graphs).
- Compact arc-flow ILP solver (``compact_ilp.solve_compact_ilp``).
- Column Generation solver (``column_generation.solve_column_generation``),
  automatically included as soon as ``column_generation.py`` is added.

Run directly for a detailed verification summary and unit tests:
    python tests.py
"""

from __future__ import annotations

import importlib.util
import unittest
from typing import Callable

import networkx as nx

from compact_ilp import solve_compact_ilp
from instances import (
    build_toy_instance,
    generate_grid_instance,
    generate_random_instance,
)
from validation import assert_valid_solution, compute_reference_solution


def _load_available_solvers() -> list[tuple[str, Callable[..., dict]]]:
    """Return all currently implemented solver entry points."""
    solvers: list[tuple[str, Callable[..., dict]]] = [
        ("compact_ilp", solve_compact_ilp),
    ]
    if importlib.util.find_spec("column_generation") is not None:
        import column_generation  # type: ignore

        if hasattr(column_generation, "solve_column_generation"):
            solvers.append(
                ("column_generation", column_generation.solve_column_generation)
            )
    return solvers


class TestMaximumFlowProject(unittest.TestCase):
    """Unit tests covering instance generation, validation, and solver accuracy."""

    def test_pdf_toy_instance_compact_ilp(self) -> None:
        G = build_toy_instance()
        ref = compute_reference_solution(G)
        self.assertEqual(ref["max_flow"], 12.0)
        self.assertEqual(set(ref["min_cut_arcs"]), {("A", "C"), ("B", "D")})

        result = solve_compact_ilp(G, time_limit=30.0)
        assert_valid_solution(G, result)
        self.assertEqual(result["status"], "optimal")
        self.assertAlmostEqual(result["max_flow"], 12.0, places=6)
        self.assertEqual(result["num_variables"], 8)
        self.assertEqual(result["num_constraints"], 4)

        for arc, flow in result["arc_flows"].items():
            self.assertAlmostEqual(
                flow,
                round(flow),
                places=6,
                msg=f"Expected integer flow on arc {arc}, got {flow}",
            )

    def test_small_grid_instances(self) -> None:
        solvers = _load_available_solvers()
        for n in (5, 10, 20):
            for seed in (101, 102):
                G = generate_grid_instance(n=n, seed=seed)
                for name, solver_fn in solvers:
                    with self.subTest(grid_size=n, seed=seed, solver=name):
                        result = solver_fn(G, time_limit=60.0)
                        assert_valid_solution(G, result)
                        self.assertEqual(result["status"], "optimal")

    def test_random_instances(self) -> None:
        solvers = _load_available_solvers()
        for seed in range(1, 6):
            G = generate_random_instance(
                num_intermediate_nodes=15,
                edge_prob=0.25,
                seed=seed,
            )
            for name, solver_fn in solvers:
                with self.subTest(seed=seed, solver=name):
                    result = solver_fn(G, time_limit=60.0)
                    assert_valid_solution(G, result)
                    self.assertEqual(result["status"], "optimal")

    def test_source_incoming_arc_rejected(self) -> None:
        G = nx.DiGraph()
        G.add_edge("s", "A", capacity=5)
        G.add_edge("A", "s", capacity=2)
        G.add_edge("A", "t", capacity=5)
        with self.assertRaises(ValueError):
            solve_compact_ilp(G)

    def test_timeout_semantics_and_min_cut_restriction(self) -> None:
        from validation import validate_solution

        G = build_toy_instance()

        # Zero time budget triggers immediate clean timeout with feasible zero flow
        timed_out = solve_compact_ilp(G, time_limit=0.0)
        self.assertEqual(timed_out["status"], "time_limit")
        self.assertIsNone(timed_out["min_cut_arcs"])
        assert_valid_solution(G, timed_out)

        # Suboptimal feasible flow (4 units along s -> A -> C -> t) is valid on timeout
        partial_flows = {arc: 0.0 for arc in G.edges()}
        partial_flows[("s", "A")] = 4.0
        partial_flows[("A", "C")] = 4.0
        partial_flows[("C", "t")] = 4.0
        cg_timeout_valid = {
            "method": "column_generation",
            "status": "time_limit",
            "max_flow": 4.0,
            "runtime_sec": 600.0,
            "num_variables": 1,
            "num_constraints": 8,
            "arc_flows": partial_flows,
            "num_iterations": 1,
            "num_paths": 1,
            "min_cut_arcs": None,
        }
        assert_valid_solution(G, cg_timeout_valid)

        # Reporting min_cut_arcs when status != "optimal" must fail validation
        cg_timeout_bad_cut = dict(
            cg_timeout_valid,
            min_cut_arcs=[("A", "C"), ("B", "D")],
        )
        report = validate_solution(G, cg_timeout_bad_cut)
        self.assertFalse(report["is_valid"])


def run_summary_demo() -> None:
    """Print a human-readable verification table on representative instances."""
    solvers = _load_available_solvers()
    solver_names = [name for name, _ in solvers]
    print("=" * 78)
    print(f"Active solvers detected: {', '.join(solver_names)}")
    if "column_generation" not in solver_names:
        print(
            "[INFO] column_generation.py not found yet -> testing Part 2 (Compact ILP)."
        )
    print("=" * 78)

    test_cases: list[tuple[str, nx.DiGraph]] = [
        ("PDF 6-node toy", build_toy_instance()),
        ("Grid 5x5 (seed=1051)", generate_grid_instance(5, seed=1051)),
        ("Grid 10x10 (seed=1101)", generate_grid_instance(10, seed=1101)),
        ("Grid 20x20 (seed=1201)", generate_grid_instance(20, seed=1201)),
        ("Random 15-node (seed=7)", generate_random_instance(15, edge_prob=0.3, seed=7)),
    ]

    header = (
        f"{'Instance':<24} {'Method':<19} {'Flow':>8} {'NX Ref':>8} "
        f"{'Vars':>6} {'Rows':>6} {'Time (s)':>10}"
    )
    print(header)
    print("-" * len(header))

    for label, G in test_cases:
        ref = compute_reference_solution(G)
        for method_name, solver_fn in solvers:
            res = solver_fn(G, time_limit=60.0)
            assert_valid_solution(G, res)
            print(
                f"{label:<24} {method_name:<19} {res['max_flow']:>8.1f} "
                f"{ref['max_flow']:>8.1f} {res['num_variables']:>6d} "
                f"{res['num_constraints']:>6d} {res['runtime_sec']:>10.5f}"
            )

    # Show detailed arc flows on the 6-node PDF illustrative example
    toy = build_toy_instance()
    toy_res = solve_compact_ilp(toy)
    toy_ref = compute_reference_solution(toy)
    print("\n6-Node Illustrative Network (PDF p. 9) — Compact ILP Arc Flows:")
    for u, v, data in toy.edges(data=True):
        flow = toy_res["arc_flows"][(u, v)]
        cap = data["capacity"]
        in_cut = " [MIN-CUT]" if (u, v) in toy_ref["min_cut_arcs"] else ""
        print(f"  {u} -> {v}: {flow:4.1f} / {cap:<2d}{in_cut}")
    print("=" * 78)


if __name__ == "__main__":
    run_summary_demo()
    print("\nRunning unittest suite...")
    unittest.main(verbosity=2)
