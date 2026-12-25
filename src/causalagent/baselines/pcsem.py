"""PC-SEM-Refine: prior-guided PC refinement of candidate graphs.

Adapted from the PC + SEM structure-correction procedure of Xing, Wang and Liu
(2025, Sensors 25(11):3396).  Each candidate graph is refined by Fisher-z
partial-correlation tests (delete spurious prior edges, add missing ones,
re-check all edges), the refined skeleton is oriented by v-structures and Meek
rules R1-R3, and edges the data leave undetermined keep the prior orientation
whenever this admits a consistent DAG extension.  Effects are estimated with
the optimal-adjustment OLS estimator and aggregated with the same median/MAD
consensus as CausalAgent.
"""

from __future__ import annotations

import math
from itertools import combinations

import numpy as np

from ..adjustment import adjustment_sets
from ..consensus import selective_decision
from ..graphs import is_acyclic, topo_order
from ..proposers.discovery import dag_extension
from ..stats import ols_effect

__all__ = [
    "refine_skeleton",
    "orient_with_prior",
    "pc_sem_refine_graphs",
    "pc_sem_query",
    "median_mad_consensus",
]

SQ2 = math.sqrt(2.0)


# =========================================================================== PC-SEM
def _pcorr_pvalue(R, n, u, v, S):
    k = len(S)
    if k == 0:
        r = R[u, v]
    elif k == 1:
        s = S[0]
        ruv, rus, rvs = R[u, v], R[u, s], R[v, s]
        den = math.sqrt(max((1 - rus * rus) * (1 - rvs * rvs), 1e-300))
        r = (ruv - rus * rvs) / den
    else:
        idx = [u, v] + list(S)
        P = np.linalg.pinv(R[np.ix_(idx, idx)])
        r = -P[0, 1] / math.sqrt(max(P[0, 0] * P[1, 1], 1e-300))
    r = min(max(r, -0.9999999), 0.9999999)
    z = math.sqrt(max(n - k - 3, 1)) * math.atanh(r)
    return math.erfc(abs(z) / SQ2)


def _sep_search(R, n, adj, u, v, alpha, max_k, ntest):
    """PC-style search for a separating set of (u, v) among the current neighbours of
    u (excluding v) and of v (excluding u).  Returns (separating set or None, ntest)."""
    for k in range(0, max_k + 1):
        for a, b in ((u, v), (v, u)):
            nb = [w for w in np.flatnonzero(adj[a]) if w != b]
            if len(nb) < k:
                continue
            for S in combinations(nb, k):
                ntest += 1
                if _pcorr_pvalue(R, n, u, v, S) > alpha:
                    return tuple(S), ntest
    return None, ntest


def refine_skeleton(R, n, prior, alpha=0.05, max_k=3):
    p = prior.shape[0]
    adj = prior.astype(bool) | prior.astype(bool).T
    np.fill_diagonal(adj, False)
    sep = {}
    ntest = 0
    # Phase 1: delete spurious prior edges
    for u, v in [(i, j) for i in range(p) for j in range(i + 1, p) if adj[i, j]]:
        S, ntest = _sep_search(R, n, adj, u, v, alpha, max_k, ntest)
        if S is not None:
            adj[u, v] = adj[v, u] = False
            sep[(u, v)] = S
    # Phase 2: add missing edges (all searched conditioning sets reject independence)
    for u in range(p):
        for v in range(u + 1, p):
            if adj[u, v]:
                continue
            S, ntest = _sep_search(R, n, adj, u, v, alpha, max_k, ntest)
            if S is None:
                adj[u, v] = adj[v, u] = True
            else:
                sep[(u, v)] = S
    # Phase 3: re-check every edge with the updated neighbourhoods
    for u, v in [(i, j) for i in range(p) for j in range(i + 1, p) if adj[i, j]]:
        S, ntest = _sep_search(R, n, adj, u, v, alpha, max_k, ntest)
        if S is not None:
            adj[u, v] = adj[v, u] = False
            sep[(u, v)] = S
    return adj, sep, ntest


def _directed_acyclic(M):
    D = (M & ~M.T).astype(int)
    return is_acyclic(D)


def _meek(M, adj):
    """Apply Meek rules R1-R3 to a PDAG M (M[i,j]&~M[j,i]: i->j; M[i,j]&M[j,i]: i-j)."""
    changed = True
    while changed:
        changed = False
        und = M & M.T
        dirm = M & ~M.T
        # R1: a->b, b-c, a not adj c  =>  b->c
        for a, b in zip(*np.nonzero(dirm)):
            for c in np.flatnonzero(und[b]):
                if c != a and not adj[a, c] and M[c, b]:
                    M[c, b] = False
                    changed = True
        und = M & M.T
        dirm = M & ~M.T
        # R2: a->b->c and a-c  =>  a->c
        for a, c in zip(*np.nonzero(np.triu(und))):
            for x, y in ((a, c), (c, a)):
                if M[y, x] and np.any(dirm[x] & dirm[:, y]):
                    M[y, x] = False
                    changed = True
                    break
        und = M & M.T
        dirm = M & ~M.T
        # R3: a-b, a-c, a-d, c->b, d->b, c not adj d  =>  a->b
        for a, b in zip(*np.nonzero(und)):
            if not M[b, a]:
                continue
            cs = [c for c in np.flatnonzero(und[a]) if c != b and dirm[c, b]]
            done = False
            for c, d in combinations(cs, 2):
                if not adj[c, d]:
                    M[b, a] = False
                    changed = True
                    done = True
                    break
            if done:
                und = M & M.T
                dirm = M & ~M.T
    return M


def orient_with_prior(adj, sep, prior):
    p = adj.shape[0]
    M = adj.copy()
    # v-structures u -> v <- w for unshielded triples with v not in Sep(u, w)
    for v in range(p):
        nb = np.flatnonzero(adj[v])
        for u, w in combinations(nb, 2):
            if adj[u, w]:
                continue
            key = (min(u, w), max(u, w))
            if v in sep.get(key, ()):
                continue
            if M[u, v] and M[v, u] and M[w, v]:
                M[v, u] = False
            if M[w, v] and M[v, w] and M[u, v]:
                M[v, w] = False
    if not _directed_acyclic(M):
        # conflicting collider decisions: fall back to the skeleton
        M = adj.copy()
    M = _meek(M, adj)
    # consistent extension preferring the prior orientation
    order = topo_order(prior)
    pos = {v: k for k, v in enumerate(order)}
    und = [(i, j) for i in range(p) for j in range(i + 1, p) if M[i, j] and M[j, i]]
    for i, j in und:
        if not (M[i, j] and M[j, i]):
            continue  # already oriented by propagation
        if prior[i, j]:
            pref = (i, j)
        elif prior[j, i]:
            pref = (j, i)
        else:
            pref = (i, j) if pos[i] < pos[j] else (j, i)
        ok = False
        for a, b in (pref, (pref[1], pref[0])):
            M2 = M.copy()
            M2[b, a] = False
            M2 = _meek(M2, adj)
            if _directed_acyclic(M2):
                M = M2
                ok = True
                break
        if not ok:
            M[pref[1], pref[0]] = False
    directed = (M & ~M.T).astype(int)
    undirected = (M & M.T).astype(int)
    if undirected.any() or not is_acyclic(directed):
        return dag_extension(directed, undirected)
    return directed


def pc_sem_refine_graphs(D, pool, alpha=0.05, max_k=3):
    """Refine every candidate graph once (query independent)."""
    sd = np.sqrt(np.diag(D.S))
    R = D.S / np.outer(sd, sd)
    out, ntests = [], 0
    for A in pool:
        adj, sep, nt = refine_skeleton(R, D.n, A, alpha=alpha, max_k=max_k)
        out.append(orient_with_prior(adj, sep, A))
        ntests += nt
    return out, ntests


def median_mad_consensus(taus, ses, z=1.96):
    """Median estimate, dispersion-inflated standard error and sign decision."""
    taus, ses = np.asarray(taus, float), np.asarray(ses, float)
    tau = float(np.median(taus))
    mad = 1.4826 * np.median(np.abs(taus - tau)) if len(taus) > 1 else 0.0
    s = float(np.sqrt(np.median(ses**2) + mad**2))
    return tau, s, selective_decision(tau, s, 0.0, z)


def pc_sem_query(D, refined, T, Y, z=1.96):
    taus, ses = [], []
    for G in refined:
        sets = adjustment_sets(G, T, Y)
        if sets is None:
            continue
        t, _, se = ols_effect(D, T, Y, sets["O"])
        taus.append(t)
        ses.append(se)
    if not taus:
        return dict(tau=0.0, se_agg=np.inf, decision=0, n_valid=0)
    tau, s, dec = median_mad_consensus(taus, ses, z)
    return dict(tau=tau, se_agg=s, decision=dec, n_valid=len(taus))
