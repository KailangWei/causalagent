import numpy as np
import pytest

from causalagent.baselines import (
    VGMARepair,
    bic_score,
    global_falsify_pvalue,
    local_ida,
    oset_estimate,
    pc_sem_query,
    pc_sem_refine_graphs,
    refuter_pass,
)
from causalagent.graphs import is_acyclic, to_adjacency
from causalagent.stats import Data
from conftest import TRUE_EDGES, TRUE_EFFECT

V = ["Z", "W", "T", "M", "Y"]
Z, W, T, M, Y = range(5)


@pytest.fixture
def D(df):
    return Data(df[V].to_numpy())


def test_oset_and_bic(D):
    A = to_adjacency(TRUE_EDGES, V)
    wrong = to_adjacency("Z -> T\nT -> M\nM -> Y", V)
    assert oset_estimate(D, A, T, Y)[0] == pytest.approx(TRUE_EFFECT, abs=0.05)
    assert bic_score(D, A) < bic_score(D, wrong)
    assert oset_estimate(D, A, Y, T) == (0.0, 0.0)


def test_global_falsification_and_refuters(D):
    A = to_adjacency(TRUE_EDGES, V)
    p_true, _ = global_falsify_pvalue(D, A, np.random.default_rng(0), n_perm=10)
    assert 0 < p_true <= 1
    assert isinstance(refuter_pass(D, A, T, Y, np.random.default_rng(0)), bool)


def test_local_ida(D):
    directed = np.zeros((5, 5), int)
    undirected = np.zeros((5, 5), int)
    for a, b in [(Z, T), (T, M), (M, Y), (Z, Y), (W, Y)]:
        undirected[a, b] = undirected[b, a] = 1
    med, effects = local_ida(D, directed, undirected, T, Y)
    assert len(effects) >= 2 and np.isfinite(med)


def test_pc_sem_refine(D):
    noisy = to_adjacency("Z -> T\nT -> M\nM -> Y\nW -> T", V)
    refined, ntests = pc_sem_refine_graphs(D, [noisy, to_adjacency(TRUE_EDGES, V)])
    assert ntests > 0 and all(is_acyclic(G) for G in refined)
    skel = refined[0] | refined[0].T
    assert skel[Z, Y] and not skel[W, T]  # missing edge added, spurious edge removed
    r = pc_sem_query(D, refined, T, Y)
    assert np.isfinite(r["tau"]) and r["n_valid"] >= 1


def test_vgma_repair(D):
    wrong = to_adjacency("Z -> T\nT -> M\nM -> Y\nW -> Y", V)
    vg = VGMARepair(D, budget=25)
    out = vg.run([wrong, to_adjacency(TRUE_EDGES, V)], T, Y)
    assert out["n_verified"] >= 1 and out["n_calls"] <= 2 * 25 + 2
    assert out["tau"] == pytest.approx(TRUE_EFFECT, abs=0.06)
