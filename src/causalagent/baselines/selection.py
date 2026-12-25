"""Selection and refutation baselines for graph plans."""

from __future__ import annotations

import numpy as np

from ..adjustment import adjustment_sets
from ..graphs import descendants
from ..stats import Data, node_lmc_test, ols_effect

__all__ = ["oset_estimate", "bic_score", "global_violation_fraction", "global_falsify_pvalue", "refuter_pass"]


def oset_estimate(D: Data, A, T: int, Y: int) -> tuple[float, float]:
    """Execute a graph plan: OLS on the optimal adjustment set (0 for a null-effect graph)."""
    sets = adjustment_sets(A, T, Y)
    if sets is None:
        return 0.0, 0.0
    tau, _, se = ols_effect(D, T, Y, sets["O"])
    return tau, se


def bic_score(D: Data, A) -> float:
    """Gaussian BIC of a DAG (lower is better)."""
    n = D.n
    tot = 0.0
    S = D.S
    for j in range(A.shape[0]):
        pa = list(np.flatnonzero(A[:, j]))
        if pa:
            SFF = S[np.ix_(pa, pa)]
            b = np.linalg.pinv(SFF) @ S[pa, j]
            rss = S[j, j] - S[pa, j] @ b
        else:
            rss = S[j, j]
        tot += n * np.log(max(rss, 1e-12)) + (len(pa) + 1) * np.log(n)
    return tot


def global_violation_fraction(D: Data, A, alpha: float = 0.05) -> float:
    """Fraction of violated local Markov conditions over all nodes."""
    p = A.shape[0]
    viol = 0
    ntest = 0
    for j in range(p):
        de = descendants(A, [j])
        pa = list(np.flatnonzero(A[:, j]))
        nd = [w for w in range(p) if w not in de]
        pv, _ = node_lmc_test(D, j, pa, nd)
        if len([w for w in nd if w not in pa]) > 0:
            ntest += 1
            viol += pv <= alpha
    return viol / max(ntest, 1)


def global_falsify_pvalue(
    D: Data, A, rng: np.random.Generator, n_perm: int = 30, alpha: float = 0.05
) -> tuple[float, float]:
    """Permutation-calibrated whole-graph falsification (in the spirit of Eulig et al. 2025)."""
    v = global_violation_fraction(D, A, alpha)
    p = A.shape[0]
    cnt = 0
    for _ in range(n_perm):
        perm = rng.permutation(p)
        Ap = A[np.ix_(perm, perm)]
        if global_violation_fraction(D, Ap, alpha) <= v:
            cnt += 1
    return (1 + cnt) / (1 + n_perm), v


def refuter_pass(D: Data, A, T: int, Y: int, rng: np.random.Generator) -> bool:
    """DoWhy-style refuters: placebo treatment, random common cause, data subset."""
    sets = adjustment_sets(A, T, Y)
    Z = [] if sets is None else sets["O"]
    tau, _, se = ols_effect(D, T, Y, Z)
    X = D.X
    Xp = X.copy()
    Xp[:, T] = rng.permutation(Xp[:, T])
    Dp = Data(Xp)
    tp, _, sp = ols_effect(Dp, T, Y, Z)
    ok1 = abs(tp) < 1.96 * sp
    Xr = np.c_[X, rng.standard_normal(D.n)]
    Dr = Data(Xr)
    tr, _, _ = ols_effect(Dr, T, Y, list(Z) + [X.shape[1]], want_if=True)
    ok2 = abs(tr - tau) < 1.96 * se
    idx = rng.choice(D.n, int(0.8 * D.n), replace=False)
    Ds = Data(X[idx])
    ts, _, _ = ols_effect(Ds, T, Y, Z)
    ok3 = abs(ts - tau) < 1.96 * se * np.sqrt(1 / 0.8)
    return bool(ok1 and ok2 and ok3)
