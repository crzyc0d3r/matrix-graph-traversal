"""The Cypher builder is pure string logic -- testable with no server."""
import pytest

from matrix_graph import cypher


def test_k_hop_cypher_single_hop():
    assert cypher.k_hop_cypher("follows", 1) == (
        "MATCH (a)-[:FOLLOWS*1]->(b) WHERE a.name = $source "
        "RETURN DISTINCT b.name AS name"
    )


def test_k_hop_cypher_two_hops_uppercases_relation():
    assert cypher.k_hop_cypher("follows", 2) == (
        "MATCH (a)-[:FOLLOWS*2]->(b) WHERE a.name = $source "
        "RETURN DISTINCT b.name AS name"
    )


def test_k_hop_cypher_rejects_bad_k():
    with pytest.raises(ValueError):
        cypher.k_hop_cypher("follows", 0)


def test_pattern_cypher_single_relation():
    assert cypher.pattern_cypher(["follows"]) == (
        "MATCH (a)-[:FOLLOWS]->(b) WHERE a.name = $source "
        "RETURN DISTINCT b.name AS name"
    )


def test_pattern_cypher_multi_relation():
    assert cypher.pattern_cypher(["follows", "likes"]) == (
        "MATCH (a)-[:FOLLOWS]->(n0)-[:LIKES]->(b) WHERE a.name = $source "
        "RETURN DISTINCT b.name AS name"
    )


def test_pattern_cypher_three_relations_uses_distinct_intermediates():
    query = cypher.pattern_cypher(["follows", "likes", "follows"])
    assert "(n0)" in query and "(n1)" in query and "(b)" in query
    assert query.count("->") == 3


def test_pattern_cypher_requires_relations():
    with pytest.raises(ValueError):
        cypher.pattern_cypher([])


def test_custom_source_param():
    assert "$who" in cypher.k_hop_cypher("likes", 1, source_param="who")
