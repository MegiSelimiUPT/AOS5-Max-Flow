"""Scalability benchmark runner for AOS5 Topic C (Maximum Flow).

Executes the full experimental protocol from the handout (PDF p. 11):
- Grid network sizes: 5x5, 10x10, 20x20, 30x30, and 50x50.
- 3 deterministic instances per grid size (15 instances total).
- Identical instances, solver (HiGHS), hardware, and 600-second time limit.
- Automatically benchmarks both ``compact_ilp`` and ``column_generation`` (as
  soon as ``column_generation.py`` is present in the repository).
- Exports raw per-run metrics, aggregated summary tables, and report figures
  into ``results/``.

Usage:
    python benchmark.py
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
from typing import Callable, Sequence

import pandas as pd

from compact_ilp import solve_compact_ilp
from instances import (
    DEFAULT_GRID_SIZES,
    build_toy_instance,
    get_benchmark_grid_instances,
)
from plots import plot_runtime_scalability, plot_small_network_flow
from validation import compute_reference_solution, validate_solution


def load_solvers() -> list[tuple[str, Callable[..., dict]]]:
    """Discover all currently available solver implementations."""
    solvers: list[tuple[str, Callable[..., dict]]] = []
    if importlib.util.find_spec("column_generation") is not None:
        import column_generation  # type: ignore

        if hasattr(column_generation, "solve_column_generation"):
            solvers.append(
                ("column_generation", column_generation.solve_column_generation)
            )
    solvers.append(("compact_ilp", solve_compact_ilp))
    return solvers


def summarize_results(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-instance benchmark runs by grid size and solver method."""
    summary = (
        df.groupby(["grid_size", "method"], as_index=False)
        .agg(
            runs=("instance_id", "count"),
            optimal_runs=("status", lambda s: int((s == "optimal").sum())),
            time_limit_runs=("status", lambda s: int((s == "time_limit").sum())),
            num_nodes=("num_nodes", "first"),
            num_arcs=("num_arcs", "first"),
            mean_max_flow=("max_flow", "mean"),
            mean_opt_gap_pct=("opt_gap_pct", "mean"),
            mean_variables=("num_variables", "mean"),
            mean_runtime_sec=("runtime_sec", "mean"),
            std_runtime_sec=("runtime_sec", "std"),
            min_runtime_sec=("runtime_sec", "min"),
            max_runtime_sec=("runtime_sec", "max"),
            mean_iterations=("num_iterations", "mean"),
            mean_paths=("num_paths", "mean"),
        )
        .sort_values(["grid_size", "method"])
        .reset_index(drop=True)
    )
    return summary


def run_benchmark(
    sizes: Sequence[int] = DEFAULT_GRID_SIZES,
    instances_per_size: int = 3,
    time_limit: float = 600.0,
    base_seed: int = 1000,
    output_dir: str | Path = "results",
    generate_plots: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the scalability benchmark suite and save CSV tables & figures."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    solvers = load_solvers()
    solver_names = [name for name, _ in solvers]

    print("=" * 86)
    print("AOS5 Maximum Flow — Scalability Benchmark")
    print(f"Grid sizes         : {', '.join(f'{n}x{n}' for n in sizes)}")
    print(f"Instances per size : {instances_per_size} (total = {len(sizes) * instances_per_size})")
    print(f"Time limit / run   : {time_limit:.1f} s")
    print(f"Active solvers     : {', '.join(solver_names)}")
    if "column_generation" not in solver_names:
        print(
            "[NOTE] column_generation.py not present yet -> benchmarking Compact ILP only."
        )
    print("=" * 86)

    # Warm up solver libraries on the 6-node toy graph so first benchmark timing is clean
    toy = build_toy_instance()
    toy_results: dict[str, dict] = {}
    for name, solver_fn in solvers:
        toy_results[name] = solver_fn(toy, time_limit=30.0)

    suite = get_benchmark_grid_instances(
        sizes=sizes,
        instances_per_size=instances_per_size,
        base_seed=base_seed,
    )

    records: list[dict] = []
    header = (
        f"{'Instance':<16} {'Method':<19} {'Status':<10} {'Flow':>8} "
        f"{'Vars':>7} {'Iters':>6} {'Paths':>6} {'Time (s)':>10} {'Valid':>6}"
    )
    print(header)
    print("-" * len(header))

    for item in suite:
        G = item["graph"]
        ref = compute_reference_solution(G)

        for method_name, solver_fn in solvers:
            res = solver_fn(G, time_limit=time_limit)
            val_report = validate_solution(G, res)
            is_valid = val_report["is_valid"]

            iters_str = (
                f"{res['num_iterations']:d}"
                if res.get("num_iterations") is not None
                else "-"
            )
            paths_str = (
                f"{res['num_paths']:d}"
                if res.get("num_paths") is not None
                else "-"
            )
            print(
                f"{item['name']:<16} {method_name:<19} {res['status']:<10} "
                f"{res['max_flow']:>8.1f} {res['num_variables']:>7d} "
                f"{iters_str:>6} {paths_str:>6} {res['runtime_sec']:>10.5f} "
                f"{'OK' if is_valid else 'FAIL':>6}"
            )

            opt_gap_pct = (
                0.0
                if ref["max_flow"] <= 0.0
                else max(0.0, (ref["max_flow"] - res["max_flow"]) / ref["max_flow"] * 100.0)
            )
            records.append(
                {
                    "instance_name": item["name"],
                    "grid_size": item["grid_size"],
                    "instance_id": item["instance_id"],
                    "seed": item["seed"],
                    "num_nodes": G.number_of_nodes(),
                    "num_arcs": G.number_of_edges(),
                    "method": res["method"],
                    "status": res["status"],
                    "max_flow": res["max_flow"],
                    "nx_max_flow": ref["max_flow"],
                    "opt_gap_pct": opt_gap_pct,
                    "validated": is_valid,
                    "runtime_sec": res["runtime_sec"],
                    "time_limit_sec": float(time_limit),
                    "num_variables": res["num_variables"],
                    "num_constraints": res["num_constraints"],
                    "num_iterations": res.get("num_iterations"),
                    "num_paths": res.get("num_paths"),
                }
            )

    raw_df = pd.DataFrame(records)
    summary_df = summarize_results(raw_df)

    raw_csv = out_path / "benchmark_results.csv"
    summary_csv = out_path / "benchmark_summary.csv"
    raw_df.to_csv(raw_csv, index=False)
    summary_df.to_csv(summary_csv, index=False)

    print("\nSummary by Grid Size and Method:")
    print(summary_df.to_string(index=False))
    print(f"\nSaved raw results     -> {raw_csv}")
    print(f"Saved summary results -> {summary_csv}")

    if generate_plots:
        rt_png, rt_pdf = plot_runtime_scalability(
            raw_df,
            output_dir=out_path,
            time_limit=time_limit,
        )
        print(f"Saved runtime plot    -> {rt_png} (& {rt_pdf.name})")

        toy_ref = compute_reference_solution(toy)
        if "column_generation" in toy_results:
            chosen = toy_results["column_generation"]
            cut_arcs = chosen.get("min_cut_arcs") or toy_ref["min_cut_arcs"]
        else:
            chosen = toy_results["compact_ilp"]
            cut_arcs = toy_ref["min_cut_arcs"]

        toy_png, toy_pdf = plot_small_network_flow(
            toy,
            arc_flows=chosen["arc_flows"],
            min_cut_arcs=cut_arcs,
            title=(
                f"6-Node Illustrative Network — Max Flow = {chosen['max_flow']:g} "
                f"(Min-Cut: {', '.join(f'{u}->{v}' for u, v in cut_arcs)})"
            ),
            output_dir=out_path,
            filename_stem="toy_network_flow_mincut",
        )
        print(f"Saved toy flow plot   -> {toy_png} (& {toy_pdf.name})")

    return raw_df, summary_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run AOS5 Topic C maximum-flow scalability experiments."
    )
    parser.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        default=list(DEFAULT_GRID_SIZES),
        help="Grid side lengths N to benchmark (default: 5 10 20 30 50).",
    )
    parser.add_argument(
        "--instances-per-size",
        type=int,
        default=3,
        help="Number of deterministic instances per grid size (default: 3).",
    )
    parser.add_argument(
        "--time-limit",
        type=float,
        default=600.0,
        help="Time limit in seconds per solver run (default: 600.0).",
    )
    parser.add_argument(
        "--base-seed",
        type=int,
        default=1000,
        help="Base random seed for deterministic instance generation (default: 1000).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results",
        help="Directory for output CSV tables and plots (default: results).",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip figure generation.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    cli_args = parse_args()
    run_benchmark(
        sizes=cli_args.sizes,
        instances_per_size=cli_args.instances_per_size,
        time_limit=cli_args.time_limit,
        base_seed=cli_args.base_seed,
        output_dir=cli_args.output_dir,
        generate_plots=not cli_args.no_plots,
    )
