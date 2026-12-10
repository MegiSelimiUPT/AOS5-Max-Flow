"""Visualization utilities for AOS5 Topic C (Maximum Flow).

Generates publication-ready figures required by the project handout:
1. Scalability runtime comparison against grid size with a logarithmic time
   axis (PDF p. 11, item 5).
2. Small-network optimal arc flows (``flow / capacity``) and minimum cut
   visualization (PDF p. 10, Experiments).
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd

METHOD_LABELS: dict[str, str] = {
    "compact_ilp": "Compact ILP (Arc-Flow)",
    "column_generation": "Column Generation (Path-Flow)",
}

METHOD_STYLES: dict[str, dict] = {
    "compact_ilp": {
        "color": "#1f77b4",
        "marker": "o",
        "linestyle": "-",
    },
    "column_generation": {
        "color": "#d62728",
        "marker": "s",
        "linestyle": "--",
    },
}


def plot_runtime_scalability(
    df: pd.DataFrame,
    output_dir: str | Path = "results",
    filename_stem: str = "runtime_scalability",
    time_limit: float | None = None,
) -> tuple[Path, Path]:
    """Plot solver runtime vs. grid network size on a logarithmic time scale.

    Parameters
    ----------
    df:
        Benchmark results DataFrame produced by ``benchmark.py`` containing at
        least ``grid_size``, ``method``, and ``runtime_sec`` columns.
    output_dir:
        Directory where ``.png`` and ``.pdf`` figures will be saved.
    filename_stem:
        Base file name without extension.

    Returns
    -------
    tuple[Path, Path]
        Paths to the generated ``.png`` and ``.pdf`` files.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7.2, 4.6))

    grid_sizes = sorted(df["grid_size"].unique())
    methods = [
        m for m in ("compact_ilp", "column_generation") if m in set(df["method"])
    ]
    for extra_m in sorted(set(df["method"]) - set(methods)):
        methods.append(extra_m)

    for method in methods:
        sub = df[df["method"] == method]
        grouped = (
            sub.groupby("grid_size")["runtime_sec"]
            .agg(["mean", "min", "max"])
            .reindex(grid_sizes)
            .dropna()
        )
        style = METHOD_STYLES.get(
            method,
            {"color": "#2ca02c", "marker": "^", "linestyle": "-."},
        )
        label = METHOD_LABELS.get(method, method)

        x_vals = grouped.index.to_numpy()
        mean_vals = grouped["mean"].clip(lower=1e-5).to_numpy()
        min_vals = grouped["min"].clip(lower=1e-5).to_numpy()
        max_vals = grouped["max"].clip(lower=1e-5).to_numpy()

        ax.plot(
            x_vals,
            mean_vals,
            label=f"{label} (mean)",
            color=style["color"],
            marker=style["marker"],
            linestyle=style["linestyle"],
            linewidth=2.0,
            markersize=6.5,
        )
        ax.fill_between(
            x_vals,
            min_vals,
            max_vals,
            color=style["color"],
            alpha=0.16,
            label=f"{label} (min–max)",
        )

    has_timeouts = "status" in df.columns and bool((df["status"] == "time_limit").any())
    if has_timeouts and time_limit is not None:
        ax.axhline(
            time_limit,
            color="#555555",
            linestyle="-.",
            linewidth=1.3,
            label=f"Time Limit ({time_limit:g} s)",
        )

    ax.set_yscale("log")
    ax.set_xticks(grid_sizes)
    ax.set_xticklabels([f"{n}×{n}" for n in grid_sizes])
    ax.set_xlabel("Grid Network Size ($N \\times N$)", fontsize=11)
    ax.set_ylabel("Run Time (seconds, log scale)", fontsize=11)
    ax.set_title("Maximum Flow Scalability: Run Time vs. Grid Size", fontsize=12, pad=10)
    ax.grid(True, which="both", linestyle=":", linewidth=0.7, alpha=0.7)
    ax.legend(frameon=True, fontsize=9.5)

    fig.tight_layout()
    png_path = out_path / f"{filename_stem}.png"
    pdf_path = out_path / f"{filename_stem}.pdf"
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path)
    plt.close(fig)

    return png_path, pdf_path


def plot_small_network_flow(
    G: nx.DiGraph,
    arc_flows: dict[tuple[str, str], float],
    min_cut_arcs: Iterable[tuple[str, str]] | None = None,
    source: str = "s",
    sink: str = "t",
    title: str | None = None,
    output_dir: str | Path = "results",
    filename_stem: str = "small_network_flow_mincut",
) -> tuple[Path, Path]:
    """Visualize optimal arc flows (``flow / capacity``) and minimum cut arcs.

    Parameters
    ----------
    G:
        Small directed network (e.g. the 6-node illustrative instance).
    arc_flows:
        Mapping ``(u, v) -> flow`` on every arc of ``G``.
    min_cut_arcs:
        Optional iterable of ``(u, v)`` arcs belonging to a minimum s-t cut,
        highlighted in crimson.
    source, sink:
        Source and sink node IDs.
    title:
        Custom plot title. Defaults to an informative summary with max flow.
    output_dir:
        Directory where ``.png`` and ``.pdf`` figures will be saved.
    filename_stem:
        Base file name without extension.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    pos = nx.get_node_attributes(G, "pos")
    if len(pos) != G.number_of_nodes():
        pos = nx.spring_layout(G, seed=42)

    cut_set = set(min_cut_arcs) if min_cut_arcs is not None else set()
    total_flow = sum(float(arc_flows.get((source, v), 0.0)) for v in G.successors(source))

    fig, ax = plt.subplots(figsize=(8.0, 4.8))

    node_colors: list[str] = []
    for node in G.nodes():
        if node == source:
            node_colors.append("#ccebc5")
        elif node == sink:
            node_colors.append("#fbb4ae")
        else:
            node_colors.append("#dce9f5")

    nx.draw_networkx_nodes(
        G,
        pos,
        ax=ax,
        node_color=node_colors,
        edgecolors="#2b3e50",
        linewidths=1.5,
        node_size=1150,
    )
    nx.draw_networkx_labels(
        G,
        pos,
        ax=ax,
        font_size=11,
        font_weight="bold",
        font_color="#1a242f",
    )

    cut_edges = [e for e in G.edges() if e in cut_set]
    active_edges = [
        e for e in G.edges() if e not in cut_set and arc_flows.get(e, 0.0) > 1e-6
    ]
    zero_edges = [
        e for e in G.edges() if e not in cut_set and arc_flows.get(e, 0.0) <= 1e-6
    ]

    common_edge_kwargs = {
        "pos": pos,
        "ax": ax,
        "arrows": True,
        "arrowstyle": "-|>",
        "arrowsize": 18,
        "node_size": 1150,
    }

    if zero_edges:
        nx.draw_networkx_edges(
            G,
            edgelist=zero_edges,
            edge_color="#9aa5b1",
            style="dashed",
            width=1.4,
            **common_edge_kwargs,
        )
    if active_edges:
        nx.draw_networkx_edges(
            G,
            edgelist=active_edges,
            edge_color="#1f77b4",
            style="solid",
            width=2.1,
            **common_edge_kwargs,
        )
    if cut_edges:
        nx.draw_networkx_edges(
            G,
            edgelist=cut_edges,
            edge_color="#d62728",
            style="solid",
            width=3.0,
            **common_edge_kwargs,
        )

    edge_labels: dict[tuple[str, str], str] = {}
    for u, v, data in G.edges(data=True):
        flow_val = arc_flows.get((u, v), 0.0)
        cap_val = data["capacity"]
        flow_str = f"{int(round(flow_val))}" if abs(flow_val - round(flow_val)) < 1e-5 else f"{flow_val:.1f}"
        edge_labels[(u, v)] = f"{flow_str} / {cap_val}"

    nx.draw_networkx_edge_labels(
        G,
        pos,
        edge_labels=edge_labels,
        ax=ax,
        font_size=9.5,
        font_weight="bold",
        bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "#cbd2d9", "alpha": 0.92},
        rotate=False,
    )

    if title is None:
        cut_info = (
            f" | Min-Cut Arcs (red): {', '.join(f'{u}->{v}' for u, v in cut_edges)}"
            if cut_edges
            else ""
        )
        title = f"Optimal Flow = {total_flow:g}{cut_info}"

    ax.set_title(title, fontsize=11.5, pad=12)
    ax.margins(0.16)
    ax.axis("off")

    fig.tight_layout()
    png_path = out_path / f"{filename_stem}.png"
    pdf_path = out_path / f"{filename_stem}.pdf"
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path)
    plt.close(fig)

    return png_path, pdf_path
