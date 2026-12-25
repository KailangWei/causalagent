"""Binary-treatment effect estimators that return ``(estimate, influence function)``.

Every estimator takes the covariate matrix ``Xz`` of a plan's adjustment set, a
binary treatment ``t`` and an outcome ``y``.  Influence functions are mean-zero
``n``-vectors with ``Var(estimate) ~ mean(IF**2) / n``; they give standard errors
and allow paired Wald tests between plans evaluated on the same sample.

ATE: ``OLS`` (regression adjustment), ``IPW`` (Hajek), ``AIPW`` (cross-fitted,
Robins, Rotnitzky and Zhao 1994), ``DML`` (partially linear, Chernozhukov et al.
2018) and ``T-learner``.  ATT: ``Reg`` (linear imputation), ``IPW`` (odds
weighting), ``AIPW`` (doubly robust) and ``Match`` (1-NN on the propensity logit).
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.neighbors import NearestNeighbors

from .stats import se_of

__all__ = [
    "ATE_ESTIMATORS",
    "ATT_ESTIMATORS",
    "DOUBLY_ROBUST",
    "propensity",
    "se_of",
    "ate_ols",
    "ate_ipw",
    "ate_aipw",
    "ate_dml",
    "ate_tlearner",
    "att_reg",
    "att_ipw",
    "att_aipw",
    "att_match",
]

CLIP = 0.01
# Relative singular-value cutoff for the regression estimators: drops numerically null
# directions of near-singular design matrices consistently across BLAS/NumPy builds.
RCOND = 1e-10


def _std(X):
    X = np.asarray(X, float)
    if X.ndim == 1:
        X = X[:, None]
    if X.shape[1] == 0:
        return X
    s = X.std(0)
    s[s == 0] = 1.0
    return (X - X.mean(0)) / s


def propensity(Xz, t, model="logit"):
    if Xz.shape[1] == 0:
        return np.full(len(t), t.mean())
    m = LogisticRegression(C=1.0, max_iter=2000)
    m.fit(_std(Xz), t)
    return np.clip(m.predict_proba(_std(Xz))[:, 1], CLIP, 1 - CLIP)


def _gbm():
    return HistGradientBoostingRegressor(
        max_iter=150, learning_rate=0.08, max_leaf_nodes=15, min_samples_leaf=10, random_state=0
    )


def _fit_pred(model, Xtr, ytr, Xte):
    if Xtr.shape[1] == 0:
        return np.full(Xte.shape[0], ytr.mean())
    model.fit(Xtr, ytr)
    return model.predict(Xte)


# ----------------------------------------------------------------------- ATE
def ate_ols(Xz, t, y):
    """Regression adjustment: coefficient of ``t`` in ``y ~ 1 + t + Z``."""
    Z = _std(Xz)
    M = np.c_[np.ones(len(t)), t, Z]
    XtX = M.T @ M / len(t)
    inv = np.linalg.pinv(XtX, rcond=RCOND)
    b = inv @ (M.T @ y / len(t))
    r = y - M @ b
    IF = (M @ inv[1]) * r
    return float(b[1]), IF


def ate_ipw(Xz, t, y, e=None):
    e = propensity(Xz, t) if e is None else e
    w1, w0 = t / e, (1 - t) / (1 - e)
    m1 = np.sum(w1 * y) / np.sum(w1)
    m0 = np.sum(w0 * y) / np.sum(w0)
    IF = w1 * (y - m1) / np.mean(w1) - w0 * (y - m0) / np.mean(w0)
    return float(m1 - m0), IF


def _crossfit_mu(Xz, t, y, folds=2, seed=0):
    n = len(t)
    mu0 = np.zeros(n)
    mu1 = np.zeros(n)
    Z = _std(Xz)
    kf = KFold(folds, shuffle=True, random_state=seed)
    for tr, te in kf.split(Z):
        for a, mu in ((0, mu0), (1, mu1)):
            idx = tr[t[tr] == a]
            mu[te] = _fit_pred(_gbm(), Z[idx], y[idx], Z[te])
    return mu0, mu1


def ate_aipw(Xz, t, y, e=None, mus=None):
    e = propensity(Xz, t) if e is None else e
    mu0, mu1 = _crossfit_mu(Xz, t, y) if mus is None else mus
    phi = mu1 - mu0 + t * (y - mu1) / e - (1 - t) * (y - mu0) / (1 - e)
    tau = float(np.mean(phi))
    return tau, phi - tau


def ate_tlearner(Xz, t, y, mus=None):
    mu0, mu1 = _crossfit_mu(Xz, t, y) if mus is None else mus
    d = mu1 - mu0
    tau = float(np.mean(d))
    return tau, d - tau


def ate_dml(Xz, t, y, seed=0):
    n = len(t)
    Z = _std(Xz)
    mt = np.zeros(n)
    ly = np.zeros(n)
    kf = KFold(2, shuffle=True, random_state=seed)
    for tr, te in kf.split(Z):
        if Z.shape[1] == 0:
            mt[te] = t[tr].mean()
            ly[te] = y[tr].mean()
            continue
        lm = LogisticRegression(C=1.0, max_iter=2000).fit(Z[tr], t[tr])
        mt[te] = np.clip(lm.predict_proba(Z[te])[:, 1], CLIP, 1 - CLIP)
        ly[te] = _fit_pred(_gbm(), Z[tr], y[tr], Z[te])
    vt = t - mt
    vy = y - ly
    theta = float(np.sum(vt * vy) / np.sum(vt * vt))
    IF = vt * (vy - theta * vt) / np.mean(vt * vt)
    return theta, IF


# ----------------------------------------------------------------------- ATT
def att_reg(Xz, t, y):
    """Regression-imputation ATT with a linear control-outcome model; the influence
    function accounts for estimation of the control regression."""
    Z = _std(Xz)
    n = len(t)
    p = t.mean()
    M = np.c_[np.ones(n), Z]
    c = t == 0
    G = M[c].T @ M[c] / n
    inv = np.linalg.pinv(G, rcond=RCOND)
    beta = inv @ (M[c].T @ y[c] / n)
    mu0 = M @ beta
    tau = float(np.mean((y - mu0)[t == 1]))
    r = (1 - t) * (y - mu0)
    xbarT = M[t == 1].mean(0)
    IF = t * (y - mu0 - tau) / p - (M @ (inv @ xbarT)) * r
    return tau, IF


def att_ipw(Xz, t, y, e=None):
    e = propensity(Xz, t) if e is None else e
    p = t.mean()
    w = (1 - t) * e / (1 - e)
    m1 = np.mean(y[t == 1])
    m0 = np.sum(w * y) / np.sum(w)
    IF = t * (y - m1) / p - w * (y - m0) / np.mean(w)
    return float(m1 - m0), IF


def att_aipw(Xz, t, y, e=None, seed=0):
    e = propensity(Xz, t) if e is None else e
    n = len(t)
    Z = _std(Xz)
    mu0 = np.zeros(n)
    kf = KFold(2, shuffle=True, random_state=seed)
    for tr, te in kf.split(Z):
        idx = tr[t[tr] == 0]
        mu0[te] = _fit_pred(_gbm(), Z[idx], y[idx], Z[te])
    p = t.mean()
    phi = (t * (y - mu0) - (1 - t) * e / (1 - e) * (y - mu0)) / p
    tau = float(np.sum(t * (y - mu0) - (1 - t) * e / (1 - e) * (y - mu0)) / np.sum(t))
    IF = phi - t * tau / p
    return tau, IF


def att_match(Xz, t, y, e=None):
    e = propensity(Xz, t) if e is None else e
    lg = np.log(e / (1 - e))[:, None]
    i1 = np.flatnonzero(t == 1)
    i0 = np.flatnonzero(t == 0)
    nn = NearestNeighbors(n_neighbors=1).fit(lg[i0])
    _, j = nn.kneighbors(lg[i1])
    d = y[i1] - y[i0[j[:, 0]]]
    tau = float(d.mean())
    p = t.mean()
    IF = np.zeros(len(t))
    IF[i1] = (d - tau) / p
    return tau, IF


ATE_ESTIMATORS = {"OLS": ate_ols, "IPW": ate_ipw, "AIPW": ate_aipw, "DML": ate_dml, "T-learner": ate_tlearner}
ATT_ESTIMATORS = {"Reg": att_reg, "IPW": att_ipw, "AIPW": att_aipw, "Match": att_match}
DOUBLY_ROBUST = {"AIPW", "DML"}
