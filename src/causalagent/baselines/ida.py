"""Local IDA (Maathuis, Kalisch and Bühlmann 2009) on an estimated CPDAG."""

from __future__ import annotations

import itertools

import numpy as np

from ..stats import Data, ols_effect

__all__ = ["local_ida"]


def local_ida(D: Data, directed, undirected, T: int, Y: int, max_sib: int = 10):
    """Median of the locally possible effects of ``T`` on ``Y`` and the full multiset."""
    adj = (directed | directed.T | undirected).astype(bool)
    pa = list(np.flatnonzero(directed[:, T]))
    sib = list(np.flatnonzero(undirected[T]))[:max_sib]
    effects = []
    for r in range(len(sib) + 1):
        for S in itertools.combinations(sib, r):
            ok = True
            for a, b in itertools.combinations(S, 2):
                if not adj[a, b]:
                    ok = False
                    break
            if ok:
                for s in S:
                    for q in pa:
                        if not adj[s, q]:
                            ok = False
                            break
                    if not ok:
                        break
            if not ok:
                continue
            P = pa + list(S)
            if Y in P:
                effects.append(0.0)
            else:
                t, _, _ = ols_effect(D, T, Y, P, want_if=False)
                effects.append(t)
    if not effects:
        effects = [ols_effect(D, T, Y, pa, want_if=False)[0]]
    return float(np.median(effects)), effects
