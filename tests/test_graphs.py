import numpy as np
import pytest

from causalagent.adjustment import adjustment_sets, causal_nodes, forbidden, optimal_set
from causalagent.graphs import (
    adjacency_to_edges,
    ancestors,
    creates_cycle,
    descendants,
    is_acyclic,
    parse_edge_list,
    shd,
    to_adjacency,
    topo_order,
)
from causalagent.lsem import population_cov, sample_lsem, total_effects
from conftest import TRUE_EDGES, requires_networkx

V = ["Z", "W", "T", "M", "Y"]


def A_true():
    return to_adjacency(TRUE_EDGES, V)


def test_reachability_and_order():
    A = A_true()
    Z, W, T, M, Y = range(5)
    assert ancestors(A, [Y]) == {Z, W, T, M, Y}
    assert descendants(A, [T]) == {T, M, Y}
    assert is_acyclic(A)
    order = topo_order(A)
    pos = {v: k for k, v in enumerate(order)}
    assert all(pos[i] < pos[j] for i, j in zip(*np.nonzero(A)))
    assert creates_cycle(A, Y, Z) and not creates_cycle(A, Z, M)


def test_cycle_detection():
    A = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]])
    assert not is_acyclic(A)


def test_shd():
    A = A_true()
    B = A.copy()
    B[0, 2], B[2, 0] = 0, 1  # reverse Z -> T
    B[1, 4] = 0  # delete W -> Y
    B[0, 3] = 1  # add Z -> M
    assert shd(A, B) == 3
    assert shd(A, A) == 0


def test_adjustment_sets_known_graph():
    A = A_true()
    Z, W, T, M, Y = range(5)
    assert causal_nodes(A, T, Y) == {M, Y}
    assert forbidden(A, T, Y) == {T, M, Y}
    sets = adjustment_sets(A, T, Y)
    assert sets["pa"] == [Z]
    assert sets["O"] == [Z, W]  # parents of causal nodes outside the forbidden set
    assert set(sets["can"]) == {Z, W}
    assert optimal_set(A, Y, T) is None  # Y is not an ancestor of T: null-effect claim


def test_edge_list_parsing():
    edges = parse_edge_list("A -> B -> C\n# comment\nD → E; F => G\n\n")
    assert edges == [("A", "B"), ("B", "C"), ("D", "E"), ("F", "G")]


def test_to_adjacency_formats(variables):
    A = A_true()
    assert np.array_equal(to_adjacency(A), A)
    assert np.array_equal(to_adjacency(A.tolist(), V), A)
    pairs = [("Z", "T"), ("Z", "Y"), ("T", "M"), ("M", "Y"), ("W", "Y")]
    assert np.array_equal(to_adjacency(pairs, V), A)
    assert np.array_equal(to_adjacency({"T": ["Z"], "Y": ["Z", "M", "W"], "M": ["T"]}, V), A)
    assert set(adjacency_to_edges(A, V)) == set(pairs)
    with pytest.raises(KeyError):
        to_adjacency("Q -> Y", V)
    assert to_adjacency("Q -> Y\nT -> Y", V, strict=False).sum() == 1
    with pytest.raises(ValueError):
        to_adjacency(pairs)  # names need a variable order


@requires_networkx
def test_networkx_input():
    import networkx as nx

    G = nx.DiGraph([("Z", "T"), ("Z", "Y"), ("T", "M"), ("M", "Y"), ("W", "Y")])
    assert np.array_equal(to_adjacency(G, V), A_true())


def test_lsem_total_effects_and_covariance():
    B = np.zeros((3, 3))
    B[0, 1], B[1, 2], B[0, 2] = 0.5, 2.0, -1.0
    TE = total_effects(B)
    assert TE[0, 2] == pytest.approx(0.5 * 2.0 - 1.0)
    sd = np.ones(3)
    X = sample_lsem(B, sd, 200_000, np.random.default_rng(1))
    assert np.allclose(np.cov(X.T), population_cov(B, sd), atol=0.03)
    with pytest.raises(ValueError):
        sample_lsem(B, sd, 10, np.random.default_rng(0), noise="cauchy")
