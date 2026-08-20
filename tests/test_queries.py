"""End-to-end checks on the sample social graph via the high-level API."""
import pathlib

import pytest

from matrix_graph import Graph, GraphQuery

DATA = pathlib.Path(__file__).resolve().parents[1] / "data" / "sample_social_graph.json"


@pytest.fixture
def graph():
    return Graph.from_json(DATA)


@pytest.mark.parametrize("backend", ["dense", "sparse"])
def test_one_hop_follows(graph, backend):
    q = GraphQuery(graph, backend=backend)
    assert q.k_hop("Mary", "follows", 1) == ["Alice", "Bob"]


@pytest.mark.parametrize("backend", ["dense", "sparse"])
def test_two_hop_friends_of_friends(graph, backend):
    q = GraphQuery(graph, backend=backend)
    # Mary -> {Bob, Alice}; Bob -> Carol; Alice -> {Carol, Dave}
    assert q.k_hop("Mary", "follows", 2) == ["Carol", "Dave"]


@pytest.mark.parametrize("backend", ["dense", "sparse"])
def test_follows_then_likes_pattern(graph, backend):
    q = GraphQuery(graph, backend=backend)
    # Mary -> {Bob, Alice}; Bob likes Frank; Alice likes Erin
    assert q.pattern("Mary", ["follows", "likes"]) == ["Erin", "Frank"]


def test_matrix_matches_reference_for_all_queries(graph):
    q = GraphQuery(graph, backend="sparse")
    for k in (1, 2, 3):
        assert q.k_hop("Mary", "follows", k) == q.k_hop_reference("Mary", "follows", k)
    assert (q.pattern("Mary", ["follows", "likes"])
            == q.pattern_reference("Mary", ["follows", "likes"]))


def test_dense_and_sparse_agree(graph):
    dense = GraphQuery(graph, backend="dense")
    sparse = GraphQuery(graph, backend="sparse")
    for source in graph.nodes:
        for k in (1, 2, 3):
            assert (dense.k_hop(source, "follows", k)
                    == sparse.k_hop(source, "follows", k))


def test_bad_backend_rejected(graph):
    with pytest.raises(ValueError):
        GraphQuery(graph, backend="quantum")


def test_unknown_relation_rejected(graph):
    with pytest.raises(KeyError):
        graph.dense_matrix("dislikes")


def test_registers_nodes_only_seen_in_edges():
    g = Graph(nodes=["A"], relations={"r": [("A", "B"), ("B", "C")]})
    assert set(g.nodes) == {"A", "B", "C"}
    assert g.n == 3
