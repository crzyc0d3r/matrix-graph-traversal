"""matrix_graph: express graph traversal as matrix algebra.

Public surface:

- :class:`~matrix_graph.graph.Graph`         -- the graph + adjacency matrices
- :class:`~matrix_graph.queries.GraphQuery`  -- name-based queries via matrices
- :mod:`matrix_graph.traversal`              -- the linear-algebra + reference core
- :mod:`matrix_graph.cypher`                 -- equivalent Cypher query builder

Optional backends (import explicitly; extra dependencies):

- ``matrix_graph.graphblas_backend`` -- traversal on real SuiteSparse:GraphBLAS
- ``matrix_graph.falkor``            -- run the Cypher against a live FalkorDB
"""
from __future__ import annotations

from . import cypher, traversal
from .graph import Graph
from .queries import GraphQuery

__all__ = ["Graph", "GraphQuery", "traversal", "cypher"]
__version__ = "0.1.0"
