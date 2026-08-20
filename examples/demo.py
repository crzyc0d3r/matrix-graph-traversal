"""Offline walkthrough: graph traversal as matrix multiplication.

Run it with no server and no arguments:

    python examples/demo.py

It:
  1. Loads the sample social graph and prints the Follows adjacency matrix.
  2. Shows that "who do my friends follow?" == the Follows matrix squared.
  3. Shows that a multi-relation pattern (Follows then Likes) == a matrix product.
  4. Confirms every matrix answer matches a pointer-chasing (BFS) reference,
     and the optional GraphBLAS backend if it is installed.
  5. Prints the equivalent Cypher for each query.
  6. Runs a small dense-vs-sparse benchmark to illustrate why sparse matrices
     are what make this scale.
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import time

import numpy as np

# Make ``src/`` importable without installing the package.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from matrix_graph import Graph, GraphQuery, cypher, traversal  # noqa: E402

DATA = pathlib.Path(__file__).resolve().parents[1] / "data" / "sample_social_graph.json"


def _print_matrix(title: str, mat: np.ndarray, labels) -> None:
    width = max(len(s) for s in labels)
    header = " " * (width + 2) + " ".join(f"{s[:3]:>3}" for s in labels)
    print(title)
    print(header)
    for name, row in zip(labels, mat):
        cells = " ".join(f"{int(v):>3}" for v in row)
        print(f"{name:>{width}}  {cells}")
    print()


def sample_demo() -> None:
    graph = Graph.from_json(DATA)
    q = GraphQuery(graph, backend="sparse")
    print("=" * 70)
    print("Graph loaded:", graph)
    print("Nodes:", ", ".join(graph.nodes))
    print("=" * 70, "\n")

    follows = graph.dense_matrix("follows")
    _print_matrix("Follows matrix F  (row follows column):", follows, graph.nodes)

    follows_sq = traversal.matrix_power(follows, 2)
    _print_matrix("F x F = F^2  (entry [i,j] = number of 2-hop paths i -> j):",
                  follows_sq, graph.nodes)

    print("-" * 70)
    print("Q1: Who does Mary follow?  (1 hop -> row of F)")
    print("    matrix :", q.k_hop("Mary", "follows", 1))
    print("    bfs    :", q.k_hop_reference("Mary", "follows", 1))
    print("    cypher :", cypher.k_hop_cypher("follows", 1))
    print()

    print("Q2: Who do the people Mary follows follow?  (2 hops -> F^2)")
    print("    matrix :", q.k_hop("Mary", "follows", 2))
    print("    bfs    :", q.k_hop_reference("Mary", "follows", 2))
    print("    cypher :", cypher.k_hop_cypher("follows", 2))
    print()

    print("Q3: What do the people Mary follows like?  (Follows @ Likes)")
    print("    matrix :", q.pattern("Mary", ["follows", "likes"]))
    print("    bfs    :", q.pattern_reference("Mary", ["follows", "likes"]))
    print("    cypher :", cypher.pattern_cypher(["follows", "likes"]))
    print()

    # Verify matrix == reference for every question above.
    checks = [
        q.k_hop("Mary", "follows", 1) == q.k_hop_reference("Mary", "follows", 1),
        q.k_hop("Mary", "follows", 2) == q.k_hop_reference("Mary", "follows", 2),
        q.pattern("Mary", ["follows", "likes"])
        == q.pattern_reference("Mary", ["follows", "likes"]),
    ]
    # And that dense and sparse backends agree.
    q_dense = GraphQuery(graph, backend="dense")
    checks.append(q.k_hop("Mary", "follows", 2) == q_dense.k_hop("Mary", "follows", 2))

    # Optional: real GraphBLAS engine (the class of engine FalkorDB uses).
    try:
        from matrix_graph.graphblas_backend import GraphBLASQuery

        gq = GraphBLASQuery(graph)
        checks.append(gq.k_hop("Mary", "follows", 2) == q.k_hop("Mary", "follows", 2))
        checks.append(
            gq.pattern("Mary", ["follows", "likes"])
            == q.pattern("Mary", ["follows", "likes"])
        )
        print("GraphBLAS backend present: results match ->", all(checks))
    except Exception as exc:  # pragma: no cover - optional path
        print(f"GraphBLAS backend not exercised ({exc}).")

    print("\nAll matrix answers match the reference:", "PASS" if all(checks) else "FAIL")
    if not all(checks):
        raise SystemExit(1)


def benchmark(n: int, avg_degree: int, seed: int = 0) -> None:
    """Compare dense vs sparse two-hop traversal on a random graph."""
    print("\n" + "=" * 70)
    print(f"Benchmark: random graph, {n} nodes, ~{avg_degree} out-edges/node")
    print("=" * 70)
    rng = np.random.default_rng(seed)
    m = n * avg_degree
    rows = rng.integers(0, n, size=m)
    cols = rng.integers(0, n, size=m)

    from scipy.sparse import csr_matrix

    data = np.ones(m, dtype=np.int64)
    sparse = csr_matrix((data, (rows, cols)), shape=(n, n))
    sparse.data[:] = 1  # collapse duplicate edges to a boolean adjacency
    dense = sparse.toarray()

    nnz = sparse.nnz
    dense_bytes = dense.nbytes
    sparse_bytes = sparse.data.nbytes + sparse.indices.nbytes + sparse.indptr.nbytes

    t0 = time.perf_counter()
    _ = sparse @ sparse
    t_sparse = time.perf_counter() - t0

    t0 = time.perf_counter()
    _ = dense @ dense
    t_dense = time.perf_counter() - t0

    print(f"edges (nnz)          : {nnz:,} of {n * n:,} cells "
          f"({100 * nnz / (n * n):.3f}% filled)")
    print(f"memory  dense        : {dense_bytes / 1e6:8.2f} MB")
    print(f"memory  sparse       : {sparse_bytes / 1e6:8.2f} MB "
          f"({dense_bytes / max(sparse_bytes, 1):.0f}x smaller)")
    print(f"time    dense  F @ F : {t_dense * 1e3:8.2f} ms")
    print(f"time    sparse F @ F : {t_sparse * 1e3:8.2f} ms "
          f"({t_dense / max(t_sparse, 1e-9):.0f}x faster)")
    print("\nReal graphs are extremely sparse, so the sparse (GraphBLAS-style)\n"
          "representation is what keeps matrix traversal fast and small.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", type=int, default=800,
                        help="benchmark graph size (default: 800)")
    parser.add_argument("--avg-degree", type=int, default=6,
                        help="average out-edges per node in the benchmark")
    parser.add_argument("--skip-benchmark", action="store_true",
                        help="run only the sample walkthrough")
    args = parser.parse_args()

    sample_demo()
    if not args.skip_benchmark:
        benchmark(args.nodes, args.avg_degree)


if __name__ == "__main__":
    main()
