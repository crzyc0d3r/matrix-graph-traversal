"""Graph data structure and adjacency-matrix construction.

The whole point of this project is that a graph can be stored as a matrix and
that traversal then becomes linear algebra. This module holds the graph itself
and knows how to turn each relation (edge type) into an adjacency matrix, either
dense (NumPy) or sparse (SciPy CSR).

Convention used everywhere: row = source node, column = destination node.
Entry ``[i, j] == 1`` means "node i is connected to node j under this relation".
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

try:  # SciPy is only needed for the sparse representation.
    from scipy.sparse import csr_matrix

    _HAVE_SCIPY = True
except ImportError:  # pragma: no cover - exercised only in minimal installs
    _HAVE_SCIPY = False

Edge = Tuple[str, str]


def _dedupe(pairs: Sequence[Edge]) -> List[Edge]:
    """Drop duplicate edges while keeping their first-seen order.

    Keeping edges unique guarantees the adjacency matrix is boolean (0/1), so
    the dense and sparse representations always agree.
    """
    return list(dict.fromkeys((str(s), str(d)) for s, d in pairs))


class Graph:
    """A directed, typed (multi-relation) graph.

    Parameters
    ----------
    nodes:
        Iterable of node names. Any node referenced by an edge but missing
        here is appended automatically.
    relations:
        Mapping of relation name -> list of ``(source, destination)`` name
        pairs, e.g. ``{"follows": [("Mary", "Bob"), ...]}``.
    """

    def __init__(self, nodes: Sequence[str], relations: Dict[str, Sequence[Edge]]):
        self.nodes: List[str] = list(dict.fromkeys(str(n) for n in nodes))
        self.relations: Dict[str, List[Edge]] = {
            name: _dedupe(edges) for name, edges in relations.items()
        }
        # Register any node that only appears inside an edge.
        for edges in self.relations.values():
            for src, dst in edges:
                if src not in self.nodes:
                    self.nodes.append(src)
                if dst not in self.nodes:
                    self.nodes.append(dst)
        self.index: Dict[str, int] = {name: i for i, name in enumerate(self.nodes)}

    # -- basic accessors ---------------------------------------------------

    @property
    def n(self) -> int:
        """Number of nodes (the matrices are ``n x n``)."""
        return len(self.nodes)

    def relation_names(self) -> List[str]:
        return list(self.relations)

    def names(self, indices: Sequence[int]) -> List[str]:
        """Map node indices back to their names."""
        return [self.nodes[i] for i in indices]

    def edge_indices(self, relation: str) -> List[Tuple[int, int]]:
        """Edges of ``relation`` as ``(source_index, destination_index)`` pairs."""
        if relation not in self.relations:
            raise KeyError(f"unknown relation: {relation!r}")
        idx = self.index
        return [(idx[s], idx[d]) for s, d in self.relations[relation]]

    # -- matrix construction ----------------------------------------------

    def dense_matrix(self, relation: str, dtype=np.int64) -> np.ndarray:
        """Adjacency matrix for one relation as a dense NumPy array."""
        if relation not in self.relations:
            raise KeyError(f"unknown relation: {relation!r}")
        mat = np.zeros((self.n, self.n), dtype=dtype)
        for src, dst in self.relations[relation]:
            mat[self.index[src], self.index[dst]] = 1
        return mat

    def sparse_matrix(self, relation: str, dtype=np.int64):
        """Adjacency matrix for one relation as a SciPy CSR sparse matrix.

        This mirrors how a matrix-native graph engine stores edges: only the
        non-zero entries (edges that actually exist) are kept. That is what
        keeps traversal cheap on huge but sparse real-world graphs.
        """
        if not _HAVE_SCIPY:  # pragma: no cover
            raise RuntimeError("scipy is required for sparse matrices")
        if relation not in self.relations:
            raise KeyError(f"unknown relation: {relation!r}")
        edges = self.relations[relation]
        rows = [self.index[s] for s, _ in edges]
        cols = [self.index[d] for _, d in edges]
        vals = np.ones(len(edges), dtype=dtype)
        return csr_matrix((vals, (rows, cols)), shape=(self.n, self.n), dtype=dtype)

    def one_hot(self, name: str, dtype=np.int64) -> np.ndarray:
        """A length-``n`` selector vector with a single 1 at ``name``.

        Left-multiplying a matrix by this row vector picks out that node's row,
        i.e. its out-neighbours -- traversal expressed purely as linear algebra.
        """
        vec = np.zeros(self.n, dtype=dtype)
        vec[self.index[name]] = 1
        return vec

    # -- IO ----------------------------------------------------------------

    @classmethod
    def from_json(cls, path) -> "Graph":
        """Build a graph from a JSON file with ``nodes`` and ``relations`` keys."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(data.get("nodes", []), data.get("relations", {}))

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        rels = ", ".join(f"{k}={len(v)}" for k, v in self.relations.items())
        return f"Graph(nodes={self.n}, {rels})"
