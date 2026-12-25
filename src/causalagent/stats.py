"""Statistical building blocks shared by the verifiers and estimators."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy import stats as _st

__all__ = ["Data", "simes", "ols_effect", "node_lmc_test", "wald_pvalue", "se_of"]


class Data:
    """Centred data matrix with a cached second-moment matrix.

    All linear regressions in the package are computed from the cached matrix
    ``S``, so their cost does not depend on the sample size.
    """

    def __init__(self, X: np.ndarray):
        self.X = np.asarray(X, float)
        self.n, self.p = self.X.shape
        self.Xc = self.X - self.X.mean(0)
        self.S = self.Xc.T @ self.Xc / self.n


def simes(pvals: Sequence[float]) -> float:
    """Simes' combination of p-values (Simes 1986, Biometrika 73(3))."""
    p = np.sort(np.asarray(pvals, float))
    m = len(p)
    if m == 0:
        return 1.0
    return float(min(1.0, np.min(m * p / np.arange(1, m + 1))))


def ols_effect(D: Data, T: int, Y: int, Z: Sequence[int], want_if: bool = True):
    """OLS coefficient of ``T`` in ``Y ~ 1 + T + Z`` with its influence function.

    Returns ``(tau, IF, se)``; ``IF`` is the mean-zero influence function of the
    coefficient (so that ``Var(tau) ~ mean(IF**2) / n``) and ``se`` the
    corresponding sandwich standard error.
    """
    cols = [T] + list(Z)
    S = D.S
    SFF = S[np.ix_(cols, cols)]
    SFy = S[cols, Y]
    try:
        inv = np.linalg.inv(SFF)
    except np.linalg.LinAlgError:
        inv = np.linalg.pinv(SFF)
    beta = inv @ SFy
    tau = float(beta[0])
    if not want_if:
        return tau, None, None
    Xf = D.Xc[:, cols]
    r = D.Xc[:, Y] - Xf @ beta
    IF = (Xf @ inv[0]) * r
    se = float(np.sqrt(np.mean(IF**2) / D.n))
    return tau, IF, se


def node_lmc_test(D: Data, j: int, pa: Sequence[int], nd: Sequence[int]):
    """Exact F test of the local Markov condition ``X_j _||_ nd | pa`` (linear-Gaussian).

    Returns the p-value and a list of ``(variable, t statistic)`` diagnostics for
    the tested non-descendants; the diagnostics localise a violation.
    """
    nd = [w for w in nd if w not in pa and w != j]
    if len(nd) == 0:
        return 1.0, []
    S = D.S
    n = D.n
    full = list(pa) + nd

    def rss(cols):
        if len(cols) == 0:
            return S[j, j], None, None
        SFF = S[np.ix_(cols, cols)]
        SFj = S[cols, j]
        inv = np.linalg.pinv(SFF)
        b = inv @ SFj
        return S[j, j] - SFj @ b, b, inv

    r0, _, _ = rss(list(pa))
    r1, b1, inv1 = rss(full)
    r1 = max(r1, 1e-12)
    q = len(nd)
    df2 = n - len(full) - 1
    if df2 <= 0:
        return 1.0, []
    F = ((r0 - r1) / q) / (r1 / df2) * 1.0
    pval = float(_st.f.sf(max(F, 0.0), q, df2))
    sigma2 = r1 * n / df2
    se = np.sqrt(np.maximum(np.diag(inv1) * sigma2 / n, 1e-300))
    tstats = b1 / se
    diag = [(nd[k], float(tstats[len(pa) + k])) for k in range(q)]
    return pval, diag


def se_of(IF: np.ndarray) -> float:
    """Standard error implied by an influence function."""
    return float(np.sqrt(np.mean(IF**2) / len(IF)))


def wald_pvalue(diff_if: np.ndarray, delta: float) -> float:
    """Two-sided Wald p-value of ``delta`` given the influence function of the contrast."""
    se = se_of(diff_if)
    if se <= 1e-12:
        return 1.0
    return float(2 * _st.norm.sf(abs(delta) / se))
