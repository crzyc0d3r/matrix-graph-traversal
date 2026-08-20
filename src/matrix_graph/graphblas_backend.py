"""Traversal on real SuiteSparse:GraphBLAS (optional backend).

FalkorDB stores each relation as a sparse boolean matrix and runs traversal as
matrix multiplication over a *semiring*, using the GraphBLAS standard. This
module does exactly that in Python via ``python-graphblas`` (a thin wrapper over
SuiteSparse:GraphBLAS), so you can see the same principle on the same engine
class that powers FalkorDB -- see https://graphblas.org and
https://github.com/python-graphblas/python-graphblas.

Install with ``pip install python-graphblas`` (see requirements-graphblas.txt).
If it is not installed, ``HAVE_GRAPHBLAS`` is ``False`` and constructing
:class:`GraphBLASQuery` raises a clear error.
"""
from __future__ import annotations

from typing import List, Sequence

try:
    from graphblas import Matrix, semiring

    HAVE_GRAPHBLAS = True
except ImportError:  # pragma: no cover - optional dependency
    HAVE_GRAPHBLAS = False

from .graph import Graph


def _bool_matrix(graph: Graph, relation: str):
    """Build a sparse boolean GraphBLAS matrix for one relation."""
    edges = graph.relations[relation]
    rows = [graph.index[s] for s, _ in edges]
    cols = [graph.index[d] for _, d in edges]
    vals = [True] * len(edges)
    return Matrix.from_coo(
        rows, cols, vals, nrows=graph.n, ncols=graph.n, dtype=bool
    )


class GraphBLASQuery:
    """Answer traversal questions using the GraphBLAS ``any_pair`` semiring.

    The ``any_pair`` boolean semiring records *reachability* (True/False),
    which is the natural "can I get there?" question for graph traversal --
    exactly what a matrix-native graph engine evaluates.
    """

    def __init__(self, graph: Graph):
        if not HAVE_GRAPHBLAS:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "python-graphblas is not installed; run "
                "'pip install python-graphblas'"
            )
        self.g = graph
        self._mats = {r: _bool_matrix(graph, r) for r in graph.relation_names()}

    def _row_names(self, matrix, source: str) -> List[str]:
        row = matrix[self.g.index[source], :].new()
        idxs, _vals = row.to_coo()
        return sorted(self.g.names(int(i) for i in idxs))

    def k_hop(self, source: str, relation: str, k: int) -> List[str]:
        """Names reachable from ``source`` in exactly ``k`` hops of ``relation``."""
        if k < 1:
            raise ValueError("k must be >= 1")
        mat = self._mats[relation]
        acc = mat
        for _ in range(k - 1):
            acc = semiring.any_pair(acc @ mat).new()
        return self._row_names(acc, source)

    def pattern(self, source: str, relations: Sequence[str]) -> List[str]:
        """Names reachable from ``source`` along a multi-relation pattern."""
        if not relations:
            raise ValueError("need at least one relation")
        acc = self._mats[relations[0]]
        for rel in relations[1:]:
            acc = semiring.any_pair(acc @ self._mats[rel]).new()
        return self._row_names(acc, source)
