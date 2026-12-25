"""L2 identification verification: the identification-consistency test (ICT).

A correct DAG implies several valid adjustment sets for the same query; they
are confounding-equivalent (Pearl and Paz 2014), so the corresponding
estimators share one probability limit.  ICT tests this with a generalised
Wald statistic whose covariance is estimated from the stacked influence
functions of the competing estimators.
"""

from __future__ import annotations

import numpy as np
from scipy import stats

from ..adjustment import adjustment_sets
from ..graphs import parents
from ..stats import Data, ols_effect

__all__ = ["ict_test"]


def ict_test(D: Data, A, T: int, Y: int) -> dict:
    """Identification-consistency test for the candidate DAG ``A``.

    Returns a dictionary with the p-value ``p``, the optimal-set estimate ``tau``
    and its standard error ``se``, the implied adjustment sets and their
    estimates, the Wald statistic ``W`` and its degrees of freedom ``df``.  When
    ``A`` claims a null effect (``T`` is not an ancestor of ``Y``) the test checks
    the implied independence ``Y _||_ T | pa(T)`` and ``null_claim`` is ``True``.
    """
    sets = adjustment_sets(A, T, Y)
    if sets is None:
        pa = [int(v) for v in parents(A, T)]
        tau, IF, se = ols_effect(D, T, Y, pa)
        z = tau / max(se, 1e-12)
        p = float(2 * stats.norm.sf(abs(z)))
        return dict(p=p, tau=0.0, se=0.0, null_claim=True, sets={"pa": pa}, taus={"pa": tau}, df=1, W=z**2)
    uniq: dict[tuple, str] = {}
    for k, Z in sets.items():
        key = tuple(Z)
        if key not in uniq:
            uniq[key] = k
    taus, IFs, ses = {}, [], {}
    names = []
    for key, k in uniq.items():
        t, IF, se = ols_effect(D, T, Y, list(key))
        taus[k] = t
        ses[k] = se
        IFs.append(IF)
        names.append(k)
    tauO = taus.get("O", None)
    if tauO is None:  # the optimal set coincides with another implied set
        keyO = tuple(sets["O"])
        tauO = taus[uniq[keyO]]
        seO = ses[uniq[keyO]]
    else:
        seO = ses["O"]
    K = len(names)
    if K < 2:
        return dict(p=1.0, tau=tauO, se=seO, null_claim=False, sets=sets, taus=taus, df=0, W=0.0)
    tvec = np.array([taus[k] for k in names])
    IFm = np.stack(IFs, 1)
    Sig = IFm.T @ IFm / D.n**2
    Dm = np.zeros((K - 1, K))
    Dm[:, 0] = -1
    Dm[np.arange(K - 1), np.arange(1, K)] = 1
    delta = Dm @ tvec
    V = Dm @ Sig @ Dm.T
    w, U = np.linalg.eigh(V)
    keep = w > 1e-10 * max(w.max(), 1e-300)
    df = int(keep.sum())
    if df == 0:
        return dict(p=1.0, tau=tauO, se=seO, null_claim=False, sets=sets, taus=taus, df=0, W=0.0)
    proj = U[:, keep].T @ delta
    W = float(np.sum(proj**2 / w[keep]))
    p = float(stats.chi2.sf(W, df))
    return dict(p=p, tau=tauO, se=seO, null_claim=False, sets=sets, taus=taus, df=df, W=W)
