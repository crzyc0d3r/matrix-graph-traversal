"""The matrix answers must equal the pointer-chasing reference on random graphs.

This is the core correctness claim of the project: expressing traversal as
matrix multiplication gives exactly the same result as walking edge by edge.
Both the dense (NumPy) and sparse (SciPy) matrices are checked, and both the
reachability set and the integer walk counts.
"""
import numpy as np
import pytest
from scipy.sparse import csr_matrix

from matrix_graph import traversal as T


def random_edges(n, m, seed):
    rng = np.random.default_rng(seed)
    rows = rng.integers(0, n, size=m)
    cols = rng.integers(0, n, size=m)
    # Dedupe so the adjacency stays boolean (matches Graph behaviour).
    return sorted(set(zip(rows.tolist(), cols.tolist())))


def dense_from_edges(edges, n):
    mat = np.zeros((n, n), dtype=np.int64)
    for s, d in edges:
        mat[s, d] = 1
    return mat


def sparse_from_edges(edges, n):
    if not edges:
        return csr_matrix((n, n), dtype=np.int64)
    rows = [s for s, _ in edges]
    cols = [d for _, d in edges]
    vals = np.ones(len(edges), dtype=np.int64)
    return csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.int64)


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("k", [1, 2, 3])
def test_k_hop_reachability_matches_bfs(seed, k):
    n, m = 25, 60
    edges = random_edges(n, m, seed)
    dense = dense_from_edges(edges, n)
    sparse = sparse_from_edges(edges, n)

    for source in range(n):
        expected = T.k_hop_bfs(edges, n, source, k)
        dense_set = set(T.reachable_from(T.matrix_power(dense, k), source))
        sparse_set = set(T.reachable_from(T.matrix_power(sparse, k), source))
        assert dense_set == expected
        assert sparse_set == expected


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("k", [1, 2, 3])
def test_k_hop_walk_counts_match(seed, k):
    n, m = 18, 40
    edges = random_edges(n, m, seed)
    dense = dense_from_edges(edges, n)
    powered = T.matrix_power(dense, k)
    for source in range(n):
        expected = T.k_hop_walk_counts(edges, n, source, k)
        got = T.row_counts(powered, source)
        assert got == expected


@pytest.mark.parametrize("seed", range(5))
def test_compose_two_relations_matches_bfs(seed):
    n = 20
    follows = random_edges(n, 45, seed)
    likes = random_edges(n, 45, seed + 100)

    f_dense, l_dense = dense_from_edges(follows, n), dense_from_edges(likes, n)
    f_sparse, l_sparse = sparse_from_edges(follows, n), sparse_from_edges(likes, n)

    for source in range(n):
        expected = T.compose_bfs([follows, likes], n, source)
        dense_set = set(T.reachable_from(T.compose(f_dense, l_dense), source))
        sparse_set = set(T.reachable_from(T.compose(f_sparse, l_sparse), source))
        assert dense_set == expected
        assert sparse_set == expected


def test_matrix_power_rejects_bad_k():
    mat = np.eye(3, dtype=np.int64)
    with pytest.raises(ValueError):
        T.matrix_power(mat, 0)


def test_compose_requires_input():
    with pytest.raises(ValueError):
        T.compose()
