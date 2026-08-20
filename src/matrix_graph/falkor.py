"""Run the traversal against a live FalkorDB server (optional backend).

FalkorDB is an open-source, matrix-native graph database that stores edges as
sparse matrices (GraphBLAS) and compiles Cypher into matrix algebra:
https://github.com/FalkorDB/FalkorDB.

This module loads a :class:`~matrix_graph.graph.Graph` into a running FalkorDB
instance and runs the Cypher produced by :mod:`matrix_graph.cypher`, so you can
confirm the local matrix results match a real matrix-native engine.

Requires ``pip install falkordb`` (see requirements-falkor.txt) and a running
server (see docker-compose.yml). Everything here imports the driver lazily, so
the rest of the package -- and the whole test-suite -- works without it.
"""
from __future__ import annotations

from typing import List, Sequence

from .cypher import k_hop_cypher, pattern_cypher
from .graph import Graph


def connect(host: str = "localhost", port: int = 6379, graph_name: str = "social"):
    """Return a FalkorDB graph handle (lazily imports the ``falkordb`` driver)."""
    from falkordb import FalkorDB  # optional dependency, imported on demand

    db = FalkorDB(host=host, port=port)
    return db.select_graph(graph_name)


def load_graph(falkor_graph, graph: Graph) -> None:
    """Load a :class:`Graph` into a live FalkorDB graph via MERGE statements."""
    for name in graph.nodes:
        falkor_graph.query("MERGE (:Node {name: $name})", {"name": name})
    for relation, edges in graph.relations.items():
        rel = relation.upper()
        for src, dst in edges:
            falkor_graph.query(
                "MATCH (a:Node {name:$s}), (b:Node {name:$d}) "
                f"MERGE (a)-[:{rel}]->(b)",
                {"s": src, "d": dst},
            )


def _names(result) -> List[str]:
    """Extract the ``name`` column from a FalkorDB query result set."""
    return sorted(row[0] for row in result.result_set)


def k_hop(falkor_graph, source: str, relation: str, k: int) -> List[str]:
    """Run the k-hop Cypher on FalkorDB and return the destination names."""
    query = k_hop_cypher(relation, k)
    return _names(falkor_graph.query(query, {"source": source}))


def pattern(falkor_graph, source: str, relations: Sequence[str]) -> List[str]:
    """Run the multi-relation-pattern Cypher on FalkorDB and return names."""
    query = pattern_cypher(relations)
    return _names(falkor_graph.query(query, {"source": source}))
