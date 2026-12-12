"""Network instance generators for AOS5 Topic C (Maximum Flow).

Provides deterministic generators for:
1. The 6-node, 8-arc illustrative network from the project handout (PDF p. 9).
2. Bidirectional N x N grid networks with random capacities in [1, 20] (PDF p. 11).
3. Random directed s-t networks for small-scale experiments (PDF p. 10).

All generated graphs follow the shared interface specification in ARCHITECTURE.md:
- Directed graph of type ``networkx.DiGraph`` with string node identifiers.
- Source node ``"s"`` with ``in_degree("s") == 0``.
- Sink node ``"t"`` with ``out_degree("t") == 0``.
- Positive integer edge attribute ``"capacity"`` on every directed arc.
"""

from __future__ import annotations

import random
from typing import Sequence

import networkx as nx

DEFAULT_GRID_SIZES: tuple[int, ...] = (5, 10, 20, 30, 50)


def build_toy_instance() -> nx.DiGraph:
    """Build the 6-node, 8-arc illustrative network from the handout (PDF p. 9).

    The unique maximum flow value is 12, limited by the minimum cut consisting
    of arcs ``("A", "C")`` (capacity 4) and ``("B", "D")`` (capacity 8).
    """
    G = nx.DiGraph(name="pdf_6node_toy", type="toy")

    positions = {
        "s": (0.0, 1.0),
        "A": (1.0, 2.0),
        "B": (1.0, 0.0),
        "C": (2.0, 2.0),
        "D": (2.0, 0.0),
        "t": (3.0, 1.0),
    }
    for node, pos in positions.items():
        G.add_node(node, pos=pos)

    arcs = [
        ("s", "A", 10),
        ("s", "B", 5),
        ("A", "C", 4),
        ("A", "B", 15),
        ("B", "D", 8),
        ("D", "C", 6),
        ("C", "t", 10),
        ("D", "t", 10),
    ]
    for u, v, cap in arcs:
        G.add_edge(u, v, capacity=int(cap))

    return G


def generate_grid_instance(
    n: int,
    seed: int | None = None,
    min_cap: int = 1,
    max_cap: int = 20,
    source: str = "s",
    sink: str = "t",
) -> nx.DiGraph:
    """Generate a bidirectional ``n x n`` grid network (PDF p. 11).

    Parameters
    ----------
    n:
        Side length of the square grid (must be >= 2).
    seed:
        Optional integer seed for reproducible random arc capacities.
    min_cap, max_cap:
        Inclusive integer bounds for internal grid arc capacities (default 1..20).
    source, sink:
        Identifier strings for the source and sink nodes (default ``"s"``, ``"t"``).

    Returns
    -------
    nx.DiGraph
        Directed graph with ``n * n + 2`` nodes. Source ``s`` connects to every
        node in the left column (``c = 0``), and every node in the right column
        (``c = n - 1``) connects to sink ``t`` with capacity ``max_cap * n + 1``
        (strictly exceeding the ``max_cap * n`` upper bound on internal horizontal
        flow so the minimum cut always lies strictly inside the grid).
    """
    if n < 2:
        raise ValueError(f"Grid size n must be at least 2, got {n}.")
    if min_cap < 1 or min_cap > max_cap:
        raise ValueError(
            f"Invalid capacity range [{min_cap}, {max_cap}]; require 1 <= min_cap <= max_cap."
        )

    rng = random.Random(seed)
    terminal_cap = int(max_cap * n + 1)

    G = nx.DiGraph(
        name=f"grid_{n}x{n}_seed{seed}",
        type="grid",
        grid_size=n,
        seed=seed,
    )

    mid_y = (n - 1) / 2.0
    G.add_node(source, pos=(0.0, mid_y))
    for r in range(n):
        for c in range(n):
            G.add_node(f"{r}_{c}", pos=(float(c + 1), float(n - 1 - r)))
    G.add_node(sink, pos=(float(n + 1), mid_y))

    # Source -> left column (c = 0), no incoming arcs into source
    for r in range(n):
        G.add_edge(source, f"{r}_0", capacity=terminal_cap)

    # Bidirectional arcs between adjacent grid neighbours
    for r in range(n):
        for c in range(n):
            u = f"{r}_{c}"
            if c + 1 < n:
                right = f"{r}_{c + 1}"
                G.add_edge(u, right, capacity=rng.randint(min_cap, max_cap))
                G.add_edge(right, u, capacity=rng.randint(min_cap, max_cap))
            if r + 1 < n:
                down = f"{r + 1}_{c}"
                G.add_edge(u, down, capacity=rng.randint(min_cap, max_cap))
                G.add_edge(down, u, capacity=rng.randint(min_cap, max_cap))

    # Right column (c = n - 1) -> sink, no outgoing arcs from sink
    for r in range(n):
        G.add_edge(f"{r}_{n - 1}", sink, capacity=terminal_cap)

    return G


def generate_random_instance(
    num_intermediate_nodes: int = 12,
    edge_prob: float = 0.3,
    min_cap: int = 1,
    max_cap: int = 20,
    seed: int | None = None,
    source: str = "s",
    sink: str = "t",
) -> nx.DiGraph:
    """Generate a random directed s-t network with guaranteed s-t connectivity.

    Useful for Part 1 & Part 2 small-network validation across non-grid topologies
    (PDF p. 10: "for example a grid network and a random network").
    """
    if num_intermediate_nodes < 2:
        raise ValueError("num_intermediate_nodes must be at least 2.")
    if not (0.0 <= edge_prob <= 1.0):
        raise ValueError("edge_prob must lie in [0.0, 1.0].")
    if min_cap < 1 or min_cap > max_cap:
        raise ValueError("Require 1 <= min_cap <= max_cap.")

    rng = random.Random(seed)
    G = nx.DiGraph(
        name=f"random_n{num_intermediate_nodes}_seed{seed}",
        type="random",
        num_intermediate_nodes=num_intermediate_nodes,
        seed=seed,
    )

    internal_nodes = [f"v{i}" for i in range(num_intermediate_nodes)]
    G.add_node(source)
    for node in internal_nodes:
        G.add_node(node)
    G.add_node(sink)

    # Connect source to a random subset of intermediate nodes (at least 2)
    num_src_links = max(2, round(num_intermediate_nodes * max(edge_prob, 0.25)))
    num_src_links = min(num_src_links, num_intermediate_nodes)
    for v in rng.sample(internal_nodes, num_src_links):
        G.add_edge(source, v, capacity=rng.randint(min_cap, max_cap))

    # Connect a random subset of intermediate nodes to sink (at least 2)
    num_sink_links = max(2, round(num_intermediate_nodes * max(edge_prob, 0.25)))
    num_sink_links = min(num_sink_links, num_intermediate_nodes)
    for u in rng.sample(internal_nodes, num_sink_links):
        G.add_edge(u, sink, capacity=rng.randint(min_cap, max_cap))

    # Random directed arcs between distinct intermediate nodes
    for u in internal_nodes:
        for v in internal_nodes:
            if u != v and rng.random() < edge_prob:
                G.add_edge(u, v, capacity=rng.randint(min_cap, max_cap))

    # Guarantee at least one directed path from source to sink
    if not nx.has_path(G, source, sink):
        path_len = min(3, num_intermediate_nodes)
        backbone = [source] + rng.sample(internal_nodes, path_len) + [sink]
        for u, v in zip(backbone[:-1], backbone[1:]):
            if not G.has_edge(u, v):
                G.add_edge(u, v, capacity=rng.randint(min_cap, max_cap))

    return G


def get_benchmark_grid_instances(
    sizes: Sequence[int] = DEFAULT_GRID_SIZES,
    instances_per_size: int = 3,
    base_seed: int = 1000,
) -> list[dict]:
    """Build the full benchmark suite required by the experimental protocol.

    By default, generates 3 deterministic instances for each grid size in
    (5, 10, 20, 30, 50) -> 15 instances total.
    """
    suite: list[dict] = []
    for n in sizes:
        for idx in range(1, instances_per_size + 1):
            seed = base_seed + n * 10 + idx
            G = generate_grid_instance(n=n, seed=seed)
            suite.append(
                {
                    "name": f"grid_{n}x{n}_{idx}",
                    "grid_size": n,
                    "instance_id": idx,
                    "seed": seed,
                    "graph": G,
                }
            )
    return suite
