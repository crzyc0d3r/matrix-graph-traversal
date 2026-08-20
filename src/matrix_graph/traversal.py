"""Traversal as linear algebra, plus a pointer-chasing reference.

Two ways to answer the same graph question are implemented here:

1. **Matrix traversal** -- multiply adjacency matrices. ``M ** k`` gives every
   node reachable in exactly ``k`` hops; ``A @ B`` composes two relations
   ("A follows B, B likes C"). One matrix product replaces a whole level of
   hop-by-hop walking, and it parallelises on modern hardware. This is the
   principle a matrix-native graph engine is built on.

2. **Pointer chasing** -- follow edges one hop at a time from a frontier set.
   This is what a classic graph database does. We keep it as a reference so the
   test-suite can prove the matrix answers are identical.

The functions work for both dense NumPy arrays and SciPy sparse matrices,
because both implement the ``@`` operator.
"""
from __future__ import annotations

from collections import Counter
from typing import List, Sequence, Set, Tuple

import numpy as np

EdgeIdx = Tuple[int, int]


# ---------------------------------------------------------------------------
# Matrix traversal
# ---------------------------------------------------------------------------

def _to_dense(mat) -> np.ndarray:
    """Return a dense ndarray view whether ``mat`` is NumPy or SciPy sparse."""
    if hasattr(mat, "toarray"):
        return np.asarray(mat.toarray())
    return np.asarray(mat)


def matrix_power(mat, k: int):
    """Return ``mat`` raised to the ``k``-th power via repeated multiplication.

    Entry ``[i, j]`` of the result counts the walks of length exactly ``k``
    from node ``i`` to node ``j`` (0 means "no such walk"). ``k == 1`` returns
    the matrix unchanged; ``k == 2`` is the ``F @ F`` two-hop case.
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    result = mat
    for _ in range(k - 1):
        result = result @ mat
    return result


def compose(*mats):
    """Multiply a sequence of relation matrices: ``R1 @ R2 @ ... @ Rk``.

    Encodes a multi-relation path pattern. ``compose(F, L)`` (Follows then
    Likes) yields a matrix whose ``[a, c]`` entry counts the intermediate
    nodes ``b`` with ``a --follows--> b`` and ``b --likes--> c``.
    """
    if not mats:
        raise ValueError("need at least one matrix")
    result = mats[0]
    for mat in mats[1:]:
        result = result @ mat
    return result


def reachable_from(mat, source_index: int) -> List[int]:
    """Destination indices with a non-zero entry in the ``source`` row.

    Turns a (possibly weighted / path-counting) matrix result into the plain
    *set* of reachable nodes -- the boolean "can I get there?" answer.
    """
    row = np.ravel(_to_dense(mat)[source_index])
    return [j for j, val in enumerate(row) if val != 0]


def row_counts(mat, source_index: int) -> Counter:
    """Walk counts per destination for the ``source`` row (as a Counter)."""
    row = np.ravel(_to_dense(mat)[source_index])
    return Counter({j: int(v) for j, v in enumerate(row) if v != 0})


# ---------------------------------------------------------------------------
# Pointer-chasing reference (what a classic graph DB does)
# ---------------------------------------------------------------------------

def _adjacency_lists(edges: Sequence[EdgeIdx], n: int) -> List[List[int]]:
    out: List[List[int]] = [[] for _ in range(n)]
    for src, dst in edges:
        out[src].append(dst)
    return out


def k_hop_bfs(edges: Sequence[EdgeIdx], n: int, source: int, k: int) -> Set[int]:
    """Nodes reachable from ``source`` by a walk of *exactly* ``k`` hops,
    computed by following edges one hop at a time (pointer chasing)."""
    if k < 1:
        raise ValueError("k must be >= 1")
    adj = _adjacency_lists(edges, n)
    frontier: Set[int] = {source}
    for _ in range(k):
        nxt: Set[int] = set()
        for node in frontier:
            nxt.update(adj[node])
        frontier = nxt
    return frontier


def k_hop_walk_counts(edges: Sequence[EdgeIdx], n: int, source: int, k: int) -> Counter:
    """Number of length-``k`` walks from ``source`` to each node (Counter).

    This is the counting-semiring equivalent of ``matrix_power`` and lets the
    tests confirm the integer matrix entries -- not just reachability -- match.
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    adj = _adjacency_lists(edges, n)
    counts: Counter = Counter({source: 1})
    for _ in range(k):
        nxt: Counter = Counter()
        for node, weight in counts.items():
            for nb in adj[node]:
                nxt[nb] += weight
        counts = nxt
    return counts


def compose_bfs(edge_lists: Sequence[Sequence[EdgeIdx]], n: int, source: int) -> Set[int]:
    """Reachable set for a multi-relation pattern (one relation per hop),
    computed by pointer chasing."""
    frontier: Set[int] = {source}
    for edges in edge_lists:
        adj = _adjacency_lists(edges, n)
        nxt: Set[int] = set()
        for node in frontier:
            nxt.update(adj[node])
        frontier = nxt
    return frontier
