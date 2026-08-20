"""High-level, name-based graph queries backed by matrix operations.

This is the friendly layer most callers use. You ask questions in terms of node
names and relation names; under the hood it builds adjacency matrices and calls
:mod:`matrix_graph.traversal`. Each query also has a ``*_reference`` twin that
answers the same question by pointer chasing, so you can confirm the two agree.
"""
from __future__ import annotations

from typing import List, Sequence

from . import traversal as T
from .graph import Graph


class GraphQuery:
    """Answer traversal questions over a :class:`Graph` using linear algebra.

    Parameters
    ----------
    graph:
        The graph to query.
    backend:
        ``"sparse"`` (SciPy CSR, the default -- scales to large graphs) or
        ``"dense"`` (NumPy). Both return identical answers.
    """

    def __init__(self, graph: Graph, backend: str = "sparse"):
        if backend not in ("dense", "sparse"):
            raise ValueError("backend must be 'dense' or 'sparse'")
        self.g = graph
        self.backend = backend

    def _matrix(self, relation: str):
        if self.backend == "dense":
            return self.g.dense_matrix(relation)
        return self.g.sparse_matrix(relation)

    # -- matrix-based queries ---------------------------------------------

    def neighbors(self, source: str, relation: str) -> List[str]:
        """Direct out-neighbours of ``source`` under ``relation`` (one hop)."""
        return self.k_hop(source, relation, 1)

    def k_hop(self, source: str, relation: str, k: int) -> List[str]:
        """Names reachable from ``source`` in exactly ``k`` hops of ``relation``.

        Computed as ``(M ** k)`` restricted to the source row. With ``k == 2``
        and ``relation == "follows"`` this answers the classic question
        "who do the people I follow follow?".
        """
        powered = T.matrix_power(self._matrix(relation), k)
        idxs = T.reachable_from(powered, self.g.index[source])
        return sorted(self.g.names(idxs))

    def pattern(self, source: str, relations: Sequence[str]) -> List[str]:
        """Names reachable from ``source`` along a multi-relation pattern.

        ``pattern("Mary", ["follows", "likes"])`` answers "what do the people
        Mary follows like?" via the matrix product ``Follows @ Likes``.
        """
        mats = [self._matrix(r) for r in relations]
        composed = T.compose(*mats)
        idxs = T.reachable_from(composed, self.g.index[source])
        return sorted(self.g.names(idxs))

    # -- pointer-chasing reference (for verification) ----------------------

    def k_hop_reference(self, source: str, relation: str, k: int) -> List[str]:
        edges = self.g.edge_indices(relation)
        idxs = T.k_hop_bfs(edges, self.g.n, self.g.index[source], k)
        return sorted(self.g.names(idxs))

    def pattern_reference(self, source: str, relations: Sequence[str]) -> List[str]:
        edge_lists = [self.g.edge_indices(r) for r in relations]
        idxs = T.compose_bfs(edge_lists, self.g.n, self.g.index[source])
        return sorted(self.g.names(idxs))
