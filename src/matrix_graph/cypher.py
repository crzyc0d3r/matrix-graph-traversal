"""Translate traversal patterns into Cypher queries.

A Cypher-speaking graph database (such as FalkorDB) expresses the same
questions as text queries. A matrix-native engine then compiles that Cypher
into matrix algebra internally. These helpers build the equivalent Cypher so
you can see both views side by side, and so :mod:`matrix_graph.falkor` can run
them against a live server.

Only plain string building happens here -- no server or driver required -- so
the logic is unit-testable offline.
"""
from __future__ import annotations

from typing import Sequence


def _rel_type(relation: str) -> str:
    """Cypher relationship types are conventionally UPPER_CASE."""
    return relation.strip().upper()


def k_hop_cypher(relation: str, k: int, source_param: str = "source") -> str:
    """Cypher for "nodes exactly ``k`` hops away over one relation".

    Example: ``k_hop_cypher("follows", 2)`` ->
    ``MATCH (a)-[:FOLLOWS*2]->(b) WHERE a.name = $source RETURN DISTINCT b.name AS name``.
    The matrix equivalent is ``(Follows ** 2)`` restricted to the source row.
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    rel = _rel_type(relation)
    return (
        f"MATCH (a)-[:{rel}*{k}]->(b) "
        f"WHERE a.name = ${source_param} "
        f"RETURN DISTINCT b.name AS name"
    )


def pattern_cypher(relations: Sequence[str], source_param: str = "source") -> str:
    """Cypher for a multi-relation path pattern.

    Example: ``pattern_cypher(["follows", "likes"])`` ->
    ``MATCH (a)-[:FOLLOWS]->(n0)-[:LIKES]->(b) WHERE a.name = $source
    RETURN DISTINCT b.name AS name``. The matrix equivalent is
    ``Follows @ Likes`` restricted to the source row.
    """
    if not relations:
        raise ValueError("need at least one relation")
    parts = ["(a)"]
    last = len(relations) - 1
    for i, rel in enumerate(relations):
        end_var = "b" if i == last else f"n{i}"
        parts.append(f"-[:{_rel_type(rel)}]->({end_var})")
    path = "".join(parts)
    return (
        f"MATCH {path} "
        f"WHERE a.name = ${source_param} "
        f"RETURN DISTINCT b.name AS name"
    )
