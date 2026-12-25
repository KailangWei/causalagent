"""VGMA-Repair: diagnostic-driven, budgeted repair search.

Adapted from the verification-guided multi-agent framework of Zhang (2026,
TCSISR 13:260-274).  Failed certificates are turned into statistical failure
signatures; candidate edits from CausalAgent's edit space are ranked by an
operator prior times node suspiciousness; single and two-edit repairs are
searched under a verification budget, and a repair is accepted when its L1/L2
certificate passes and its BIC does not exceed that of the initial plan.  It
shares CausalAgent's verifier, edit space, estimator and consensus rule.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import stats

from ..agents.graph import GraphEngine
from ..graphs import is_acyclic, parents
from .pcsem import median_mad_consensus

__all__ = ["VGMARepair", "OP_PRIOR"]

OP_PRIOR = {
    "ci": {"add": 1.0, "del": 0.3, "rev": 0.5},  # CI-Violation
    "ict": {"add": 0.6, "del": 0.8, "rev": 1.0},  # ICT-Conflict
    "null": {"add": 1.0, "del": 0.2, "rev": 0.8},  # Null-Effect-Conflict
    "red": {"add": 0.2, "del": 1.0, "rev": 0.4},  # Redundant-Edge
}


class VGMARepair:
    def __init__(self, D, alpha=0.05, budget=25, beam=3, eta=0.5, w=(1.0, 1.0, 1.0), z_decide=1.96):
        self.D = D
        self.alpha = alpha
        self.budget = budget
        self.beam = beam
        self.eta = eta
        self.w = w
        self.z = z_decide
        # shares CausalAgent's verifier and edit-space generator (no prior, no repair)
        self.ag = GraphEngine(D, alpha_lmc=alpha, alpha_ict=alpha, repair=False, prior_graphs=None)
        self.calls = 0

    def _verify(self, A, T, Y):
        self.calls += 1
        return self.ag.verify(A, T, Y)

    # ---- failure signature
    def labels(self, A, T, Y, cert):
        Z = set()
        if cert["p_lmc"] <= self.alpha:
            Z.add("ci")
        if cert["p_ict"] <= self.alpha:
            Z.add("null" if cert["ict"]["null_claim"] else "ict")
        S, n = self.D.S, self.D.n
        for j in cert["lmc_res"].keys():
            pa = list(parents(A, j))
            if not pa:
                continue
            inv = np.linalg.pinv(S[np.ix_(pa, pa)])
            b = inv @ S[pa, j]
            rss = max(S[j, j] - S[pa, j] @ b, 1e-12)
            se = np.sqrt(np.maximum(np.diag(inv) * rss / max(n - len(pa) - 1, 1), 1e-300))
            pv = 2 * stats.norm.sf(np.abs(b / se))
            if np.any(pv > self.alpha):
                Z.add("red")
                break
        return Z

    # ---- fault localisation (query ancestral closure, skeleton distance)
    def suspiciousness(self, A, T, Y, cert):
        p = A.shape[0]
        v = np.zeros(p)
        for j, (pj, _) in cert["lmc_res"].items():
            v[j] = max(0.0, math.log(self.alpha / (pj + 1e-12)))
        vt = v / (v.max() + 1e-12)
        skel = (A | A.T).astype(bool)
        dist = np.full(p, np.inf)
        frontier = [T, Y]
        dist[T] = dist[Y] = 0
        while frontier:
            nxt = []
            for x in frontier:
                for y in np.flatnonzero(skel[x]):
                    if dist[y] == np.inf:
                        dist[y] = dist[x] + 1
                        nxt.append(y)
            frontier = nxt
        a = np.where(np.isfinite(dist), np.exp(-self.eta * np.where(np.isfinite(dist), dist, 0)), 0.0)
        bset = {T, Y} | set(parents(A, T).tolist()) | set(parents(A, Y).tolist())
        b = np.array([1.0 if j in bset else 0.0 for j in range(p)])
        return 1.0 + self.w[0] * vt + self.w[1] * a + self.w[2] * b

    def ranked_edits(self, A, T, Y, cert):
        Z = self.labels(A, T, Y, cert)
        if not Z:
            Z = {"ci"}
        s = self.suspiciousness(A, T, Y, cert)
        moves = self.ag._moves(A, T, Y, cert)
        scored = []
        for k, (kind, u, v, B, _fams) in enumerate(moves):
            P = max(OP_PRIOR[z][kind] for z in Z)
            scored.append((-(P * (s[u] + s[v]) / 2.0), k, kind, u, v, B))
        scored.sort(key=lambda x: (x[0], x[1]))
        return [(kind, u, v, B) for _, _, kind, u, v, B in scored]

    def _accept(self, A0, B, cert):
        if not cert["passed"] or not is_acyclic(B):
            return False
        fams = [j for j in range(A0.shape[0]) if np.any(A0[:, j] != B[:, j])]
        return self.ag._delta_bic(A0, B, fams) <= 1e-9

    def repair_plan(self, A0, T, Y, cert0):
        seen = {A0.tobytes()}
        frontier = []
        single_budget = max(1, (self.budget - 1) // 2)
        used = 1
        for rank, (_kind, _u, _v, B) in enumerate(self.ranked_edits(A0, T, Y, cert0)):
            if used - 1 >= single_budget:
                break
            h = B.tobytes()
            if h in seen or not is_acyclic(B):
                continue
            seen.add(h)
            cb = self._verify(B, T, Y)
            used += 1
            if self._accept(A0, B, cb):
                return B, cb, 1, used
            frontier.append((cb["score"], -rank, B, cb))
        frontier.sort(key=lambda x: (x[0], x[1]), reverse=True)
        seeds = frontier[: self.beam]
        for si, (_, _, G1, c1) in enumerate(seeds):
            remaining = self.budget - used
            if remaining <= 0:
                break
            per_seed = max(1, remaining // (len(seeds) - si))
            spent = 0
            for _kind, _u, _v, B in self.ranked_edits(G1, T, Y, c1):
                if spent >= per_seed or used >= self.budget:
                    break
                h = B.tobytes()
                if h in seen or not is_acyclic(B):
                    continue
                seen.add(h)
                cb = self._verify(B, T, Y)
                used += 1
                spent += 1
                if self._accept(A0, B, cb):
                    return B, cb, 2, used
        return None, None, 0, used

    def run(self, pool, T, Y):
        plans = []
        n_edits = 0
        n_init_fail = n_rep = 0
        for A in pool:
            c = self._verify(A, T, Y)
            if c["passed"]:
                plans.append(dict(A=A, cert=c, init_passed=True))
                continue
            n_init_fail += 1
            B, cb, ne, _ = self.repair_plan(A, T, Y, c)
            if B is not None:
                n_rep += 1
                n_edits += ne
                plans.append(dict(A=B, cert=cb, init_passed=False))
            else:
                plans.append(dict(A=A, cert=c, init_passed=False))
        ver = [pl for pl in plans if pl["cert"]["passed"]]
        out = dict(
            n_verified=len(ver),
            n_edits=n_edits,
            n_init_fail=n_init_fail,
            n_repaired=n_rep,
            n_calls=self.calls,
        )
        if not ver:
            best = max(plans, key=lambda pl: pl["cert"]["score"])
            out.update(tau=best["cert"]["tau"], se_agg=np.inf, decision=0)
            return out
        tau, s, dec = median_mad_consensus(
            [pl["cert"]["tau"] for pl in ver], [pl["cert"]["se"] for pl in ver], self.z
        )
        out.update(tau=tau, se_agg=s, decision=dec)
        return out
