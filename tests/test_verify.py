"""Calibration and power of the L1 (local Markov) and L2 (ICT) verifiers."""

import numpy as np
import pytest

from causalagent.graphs import to_adjacency
from causalagent.stats import Data, ols_effect, simes, wald_pvalue
from causalagent.verify import LocalMarkovVerifier, ict_test
from conftest import TRUE_EDGES, simulate

V = ["Z", "W", "T", "M", "Y"]
Z, W, T, M, Y = range(5)


def test_simes():
    assert simes([]) == 1.0
    assert simes([0.01, 0.04, 0.5]) == pytest.approx(0.03)
    assert simes([0.9, 0.9]) == pytest.approx(0.9)


def test_ols_effect_matches_least_squares(df):
    D = Data(df[V].to_numpy())
    tau, IF, se = ols_effect(D, T, Y, [Z, W])
    X = np.c_[np.ones(len(df)), df[["T", "Z", "W"]].to_numpy()]
    beta = np.linalg.lstsq(X, df.Y.to_numpy(), rcond=None)[0]
    assert tau == pytest.approx(beta[1])
    assert abs(IF.mean()) < 1e-10 and se > 0


def test_l1_is_calibrated_under_the_true_graph():
    A = to_adjacency(TRUE_EDGES, V)
    rejections = 0
    for seed in range(60):
        D = Data(simulate(n=1000, seed=100 + seed)[V].to_numpy())
        p, _ = LocalMarkovVerifier(D, "global").run(A, T, Y)
        rejections += p <= 0.05
    assert rejections / 60 <= 0.12


def test_l1_detects_a_missing_confounding_edge(df):
    A = to_adjacency("Z -> T\nT -> M\nM -> Y\nW -> Y", V)  # Z -> Y missing
    D = Data(df[V].to_numpy())
    p, res = LocalMarkovVerifier(D, "core").run(A, T, Y)
    assert p < 1e-6
    # the diagnostics point at Z as the most dependent non-descendant of Y
    w, _ = max(res[Y][1], key=lambda d: abs(d[1]))
    assert w == Z


@pytest.mark.parametrize("mode", ["core", "ancestral", "global"])
def test_modes_accept_true_graph(df, mode):
    D = Data(df[V].to_numpy())
    p, _ = LocalMarkovVerifier(D, mode).run(to_adjacency(TRUE_EDGES, V), T, Y)
    assert p > 0.01


def test_verifier_rejects_unknown_mode(df):
    with pytest.raises(ValueError):
        LocalMarkovVerifier(Data(df[V].to_numpy()), "everything")


def test_ict_accepts_true_graph_and_rejects_misplaced_confounder(df):
    D = Data(df[V].to_numpy())
    ok = ict_test(D, to_adjacency(TRUE_EDGES, V), T, Y)
    assert ok["p"] > 0.01 and ok["tau"] == pytest.approx(0.35, abs=0.05)
    # Z adjusts T but the graph omits Z -> Y: the implied sets {Z} and {W} disagree
    bad = ict_test(D, to_adjacency("Z -> T\nT -> M\nM -> Y\nW -> Y", V), T, Y)
    assert bad["p"] < 1e-6 and bad["df"] >= 1


def test_ict_null_effect_claim(df):
    D = Data(df[V].to_numpy())
    r = ict_test(D, to_adjacency("Z -> T\nZ -> Y\nW -> Y", V), T, Y)  # T not an ancestor of Y
    assert r["null_claim"] and r["tau"] == 0.0 and r["p"] < 1e-6


def test_wald_pvalue_degenerate():
    assert wald_pvalue(np.zeros(10), 1.0) == 1.0
