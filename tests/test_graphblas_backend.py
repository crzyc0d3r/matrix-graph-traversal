"""Optional: the real GraphBLAS backend must agree with the reference engine.

Skipped automatically if ``python-graphblas`` is not installed, so the rest of
the suite still runs on a minimal install.
"""
import pathlib

import pytest

from matrix_graph import Graph, GraphQuery

gb_backend = pytest.importorskip("matrix_graph.graphblas_backend")

DATA = pathlib.Path(__file__).resolve().parents[1] / "data" / "sample_social_graph.json"


@pytest.fixture
def graph():
    return Graph.from_json(DATA)


def test_graphblas_k_hop_matches(graph):
    ref = GraphQuery(graph, backend="sparse")
    gq = gb_backend.GraphBLASQuery(graph)
    for k in (1, 2, 3):
        assert gq.k_hop("Mary", "follows", k) == ref.k_hop("Mary", "follows", k)


def test_graphblas_pattern_matches(graph):
    ref = GraphQuery(graph, backend="sparse")
    gq = gb_backend.GraphBLASQuery(graph)
    assert (gq.pattern("Mary", ["follows", "likes"])
            == ref.pattern("Mary", ["follows", "likes"]))


def test_graphblas_matches_reference_for_every_source(graph):
    ref = GraphQuery(graph, backend="dense")
    gq = gb_backend.GraphBLASQuery(graph)
    for source in graph.nodes:
        for k in (1, 2):
            assert gq.k_hop(source, "follows", k) == ref.k_hop(source, "follows", k)
