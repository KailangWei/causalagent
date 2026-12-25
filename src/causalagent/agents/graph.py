"""Verification-driven effect estimation from candidate causal graphs.

Two layers are provided:

* :class:`GraphEngine` -- the index-based engine that implements the agent loop
  (verify -> repair -> verified consensus -> selective decision) on adjacency
  matrices; the experiment scripts call it directly.
* :class:`CausalAgent` -- the user-facing API: pandas data with named
  variables, graphs in any supported format (adjacency matrices, networkx,
  edge lists, ``"A -> B"`` strings) or a proposer object, and a typed,
  serialisable :class:`~causalagent.results.AgentResult` with a full audit trail.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from ..adjustment import adjustment_sets
from ..consensus import selective_decision, verified_consensus
from ..graphs import children, creates_cycle, parents, to_adjacency
from ..results import AgentResult, CheckResult, Edit, PlanOutcome
from ..stats import Data
from ..verify.checks import CheckContext
from ..verify.ict import ict_test
from ..verify.markov import LocalMarkovVerifier

__all__ = ["GraphEngine", "CausalAgent", "as_matrix"]

_KIND = {"add": "add", "del": "delete", "rev": "reverse"}


def _logp(p: float) -> float:
    return float(np.log(max(p, 1e-300)))


class GraphEngine:
    """Index-based CausalAgent engine for linear-Gaussian graph plans.

    Parameters
    ----------
    D
        :class:`~causalagent.stats.Data` built from the observational sample.
    alpha_lmc, alpha_ict
        Levels of the L1 (local Markov) and L2 (ICT) checks.
    use_lmc, use_ict, repair
        Switch individual components on or off (ablations).
    lmc_mode
        ``'core'`` (query-targeted, default), ``'ancestral'`` or ``'global'``.
    aggregate
        Consensus rule over verified plans: ``'median'``, ``'mean'`` or ``'top1'``.
    max_steps, n_add_moves
        Repair budget (greedy edits per plan) and number of violated core nodes
        that propose edge additions per step.
    z_decide
        Critical value of the selective decision rule.
    prior_graphs, prior_weight
        Proposal ensemble used to estimate the Dirichlet-smoothed edge-state
        prior of the repair objective, and its weight ``lambda``.
    extra_checks
        Additional callables ``check(CheckContext) -> CheckResult``.
    variables
        Optional variable names passed to custom checks.
    """

    def __init__(
        self,
        D: Data,
        alpha_lmc: float = 0.05,
        alpha_ict: float = 0.05,
        use_lmc: bool = True,
        use_ict: bool = True,
        repair: bool = True,
        lmc_mode: str = "core",
        aggregate: str = "median",
        max_steps: int = 10,
        n_add_moves: int = 5,
        z_decide: float = 1.96,
        prior_graphs: Sequence[np.ndarray] | None = None,
        prior_weight: float = 1.0,
        extra_checks: Sequence[Any] = (),
        variables: Sequence[Any] | None = None,
    ):
        self.D = D
        self.prior_weight = prior_weight
        if prior_graphs is not None and len(prior_graphs) > 0:
            # Dirichlet-smoothed edge-state frequencies of the proposal ensemble
            K = len(prior_graphs)
            C = np.sum([g.astype(int) for g in prior_graphs], 0)
            none = K - C - C.T
            self.lp_fwd = np.log((C + 1.0) / (K + 3.0))
            self.lp_none = np.log((none + 1.0) / (K + 3.0))
        self.alpha_lmc = alpha_lmc
        self.alpha_ict = alpha_ict
        self.use_lmc = use_lmc
        self.use_ict = use_ict
        self.do_repair = repair
        self.lmc = LocalMarkovVerifier(D, mode=lmc_mode)
        self.aggregate = aggregate
        self.max_steps = max_steps
        self.n_add_moves = n_add_moves
        self.z_decide = z_decide
        self.extra_checks = list(extra_checks)
        self.variables = list(variables) if variables is not None else []
        self.n_verifications = 0
        self.n_cand = 0

    # ------------------------------------------------------------------ verify
    def verify(self, A: np.ndarray, T: int, Y: int) -> dict:
        """Issue the certificate of graph ``A`` for the query ``(T, Y)``."""
        self.n_verifications += 1
        c: dict[str, Any] = {}
        if self.use_lmc:
            p_lmc, lmc_res = self.lmc.run(A, T, Y)
        else:
            p_lmc, lmc_res = 1.0, {}
        ict = ict_test(self.D, A, T, Y)
        p_ict = ict["p"] if self.use_ict else 1.0
        c.update(p_lmc=p_lmc, lmc_res=lmc_res, p_ict=p_ict, ict=ict, tau=ict["tau"], se=ict["se"])
        passed = (p_lmc > self.alpha_lmc) and (p_ict > self.alpha_ict)
        score = min(_logp(p_lmc), _logp(p_ict))
        extra = {}
        if self.extra_checks:
            ctx = CheckContext(self.D, A, T, Y, None if ict["null_claim"] else ict["sets"], self.variables)
            for chk in self.extra_checks:
                r: CheckResult = chk(ctx)
                extra[r.name] = r
                passed = passed and r.p_value > self.alpha_ict
                score = min(score, r.log_p)
        c["extra"] = extra
        c["passed"] = passed
        c["score"] = score
        return c

    # ------------------------------------------------------------------ repair
    def _fam_bic(self, j: int, pa) -> float:
        S, n = self.D.S, self.D.n
        pa = list(pa)
        if pa:
            b = np.linalg.pinv(S[np.ix_(pa, pa)]) @ S[pa, j]
            rss = S[j, j] - S[pa, j] @ b
        else:
            rss = S[j, j]
        return n * np.log(max(rss, 1e-12)) + (len(pa) + 1) * np.log(n)

    def _delta_bic(self, A, B, fams) -> float:
        d = 0.0
        for j in fams:
            d += self._fam_bic(j, np.flatnonzero(B[:, j])) - self._fam_bic(j, np.flatnonzero(A[:, j]))
        return d

    def _delta_prior(self, A, B) -> float:
        if not hasattr(self, "lp_fwd"):
            return 0.0
        diff = np.argwhere((A != B) | (A.T != B.T))
        d = 0.0
        seen = set()
        for i, j in diff:
            a, b = (i, j) if i < j else (j, i)
            if (a, b) in seen:
                continue
            seen.add((a, b))

            def lp(G, a=a, b=b):
                if G[a, b]:
                    return self.lp_fwd[a, b]
                if G[b, a]:
                    return self.lp_fwd[b, a]
                return self.lp_none[a, b]

            d += lp(B) - lp(A)
        return d

    def _moves(self, A, T, Y, cert):
        """Verifier-proposed edits: ``(kind, a, b, new_graph, changed_families)``."""
        moves = []
        # (a) additions at the most strongly violated core nodes (always acyclic)
        viol = [
            (v[0], j, v[1]) for j, v in cert["lmc_res"].items() if v[0] <= self.alpha_lmc and len(v[1]) > 0
        ]
        viol.sort(key=lambda x: x[0])
        for _, j, diag in viol[: self.n_add_moves]:
            w, _t = max(diag, key=lambda d: abs(d[1]))
            if not A[w, j] and not creates_cycle(A, w, j):
                B = A.copy()
                B[w, j] = 1
                moves.append(("add", w, j, B, [j]))
            if not A[j, w] and not A[w, j] and not creates_cycle(A, j, w):
                B = A.copy()
                B[j, w] = 1
                moves.append(("add", j, w, B, [w]))
        # (b) query-local deletion and reversal of edges incident to T and Y
        for v in (T, Y):
            for u in set(parents(A, v).tolist()) | set(children(A, v).tolist()):
                a, b = (u, v) if A[u, v] else (v, u)
                B = A.copy()
                B[a, b] = 0
                moves.append(("del", a, b, B.copy(), [b]))
                if not creates_cycle(B, b, a):
                    B[b, a] = 1
                    moves.append(("rev", a, b, B, [a, b]))
        return moves

    def repair(self, A, T, Y, cert):
        """Greedy verification-guided repair under the penalised likelihood of Eq. (9).

        An edit is accepted only if it decreases
        ``0.5 * dBIC(changed families) - prior_weight * dlog-prior``, which prevents
        the loop from passing verification by deleting testable implications.
        """
        cur, ccur = A.copy(), cert
        trace = []
        for _ in range(self.max_steps):
            if ccur["passed"]:
                break
            scored = []
            for kind, a, b, B, fams in self._moves(cur, T, Y, ccur):
                self.n_cand += 1
                d = 0.5 * self._delta_bic(cur, B, fams) - self.prior_weight * self._delta_prior(cur, B)
                if d < -1e-6:
                    scored.append((d, kind, a, b, B))
            if not scored:
                break
            scored.sort(key=lambda x: x[0])
            d, kind, a, b, B = scored[0]
            cur = B
            ccur = self.verify(cur, T, Y)
            trace.append((kind, a, b))
        return cur, ccur, trace

    # ------------------------------------------------------------------ run
    def run(self, candidates: Sequence[np.ndarray], T: int, Y: int, threshold: float = 0.0) -> dict:
        """Verify, repair and aggregate ``candidates`` for the effect of ``T`` on ``Y``."""
        plans = []
        for k, A in enumerate(candidates):
            c = self.verify(A, T, Y)
            c0 = c
            init_passed = bool(c["passed"])
            rep = []
            Af = A
            if not c["passed"] and self.do_repair:
                Af, c2, rep = self.repair(A, T, Y, c)
                if c2["passed"] or c2["score"] > c["score"]:
                    c = c2
                else:
                    Af, rep = A, []
            plans.append(
                dict(
                    k=k, A=Af, cert=c, init_cert=c0, repaired=len(rep) > 0, trace=rep, init_passed=init_passed
                )
            )
        ver = [pl for pl in plans if pl["cert"]["passed"]]
        out = dict(
            plans=plans,
            n_verified=len(ver),
            n_candidates=len(plans),
            n_init_fail=sum(not pl["init_passed"] for pl in plans),
            n_repaired=sum((not pl["init_passed"]) and pl["cert"]["passed"] for pl in plans),
            n_edits=sum(len(pl["trace"]) for pl in plans),
        )
        if len(ver) == 0:
            best = max(plans, key=lambda pl: pl["cert"]["score"])
            out.update(tau=best["cert"]["tau"], se=best["cert"]["se"], verified=False, se_agg=np.inf)
        else:
            tau, se, se_agg = verified_consensus(
                [pl["cert"]["tau"] for pl in ver],
                [pl["cert"]["se"] for pl in ver],
                self.aggregate,
                [pl["cert"]["score"] for pl in ver],
            )
            out.update(tau=tau, se=se, verified=True, se_agg=se_agg)
        out["decision"] = selective_decision(
            out["tau"], out["se_agg"], threshold, self.z_decide, out["verified"]
        )
        return out


# ====================================================================== public API
def as_matrix(data: Any, variables: Sequence[Any] | None = None) -> tuple[np.ndarray, list[str]]:
    """Return ``(X, names)`` from a DataFrame, a structured mapping or an array."""
    if hasattr(data, "columns") and hasattr(data, "to_numpy"):
        cols = list(variables) if variables is not None else list(data.columns)
        X = data[cols].to_numpy(dtype=float)
        return X, [str(c) for c in cols]
    X = np.asarray(data, float)
    if X.ndim != 2:
        raise ValueError("data must be two-dimensional")
    names = [str(v) for v in variables] if variables is not None else [f"X{i}" for i in range(X.shape[1])]
    if len(names) != X.shape[1]:
        raise ValueError("number of variable names does not match the data")
    return X, names


class CausalAgent:
    """Verification-driven estimation of a total causal effect from candidate graphs.

    Every candidate graph (from an LLM, experts, discovery algorithms or any other
    proposer) becomes an executable plan.  A plan contributes to the estimate only
    after it passes the query-targeted local Markov test (L1) and the
    identification-consistency test (L2), possibly after verification-guided
    repair; verified plans are aggregated into a consensus whose uncertainty
    includes their disagreement, and a decision is issued only when that
    interval excludes the threshold.

    Parameters
    ----------
    alpha
        Level of every verification check.
    verifier_mode
        ``'core'`` (identification core, default), ``'ancestral'`` or ``'global'``.
    structural, identification, repair, use_prior
        Enable L1, L2, the repair loop and the proposal-ensemble prior.
    max_repair_steps, n_add_moves, prior_weight
        Repair budget, additions per step and the weight ``lambda`` of the prior.
    aggregate
        ``'median'`` (default), ``'mean'`` or ``'top1'``.
    z
        Critical value for intervals and decisions (1.96 for 95%).
    checks
        Extra user-defined checks, see :mod:`causalagent.verify.checks`.

    Examples
    --------
    >>> agent = CausalAgent(alpha=0.05)
    >>> result = agent.run(df, ["Z -> T\\nZ -> Y\\nT -> Y", "T -> Y"], "T", "Y")
    >>> print(result.summary())
    """

    def __init__(
        self,
        alpha: float = 0.05,
        *,
        verifier_mode: str = "core",
        structural: bool = True,
        identification: bool = True,
        repair: bool = True,
        use_prior: bool = True,
        max_repair_steps: int = 10,
        n_add_moves: int = 5,
        prior_weight: float = 1.0,
        aggregate: str = "median",
        z: float = 1.96,
        checks: Sequence[Any] = (),
    ):
        self.alpha = alpha
        self.verifier_mode = verifier_mode
        self.structural = structural
        self.identification = identification
        self.repair = repair
        self.use_prior = use_prior
        self.max_repair_steps = max_repair_steps
        self.n_add_moves = n_add_moves
        self.prior_weight = prior_weight
        self.aggregate = aggregate
        self.z = z
        self.checks = list(checks)
        self.last_engine_: GraphEngine | None = None

    def run(
        self,
        data: Any,
        candidates: Any,
        treatment: Any,
        outcome: Any,
        *,
        variables: Sequence[Any] | None = None,
        threshold: float = 0.0,
        prior_graphs: Sequence[Any] | None = None,
        candidate_names: Sequence[str] | None = None,
    ) -> AgentResult:
        """Estimate the total effect of ``treatment`` on ``outcome``.

        ``candidates`` is a list of graphs in any format accepted by
        :func:`causalagent.graphs.to_adjacency`, or a proposer exposing
        ``propose(variables, data)``.  ``prior_graphs`` defaults to the candidates.
        """
        X, names = as_matrix(data, variables)
        proposer_names = None
        if hasattr(candidates, "propose"):
            graphs = list(candidates.propose(names, X))
            proposer_names = getattr(candidates, "names_", None)
        else:
            graphs = list(candidates)
        if not graphs:
            raise ValueError("at least one candidate graph is required")
        mats = [to_adjacency(g, names) for g in graphs]
        T, Y = names.index(str(treatment)), names.index(str(outcome))
        prior = mats if prior_graphs is None else [to_adjacency(g, names) for g in prior_graphs]
        engine = GraphEngine(
            Data(X),
            alpha_lmc=self.alpha,
            alpha_ict=self.alpha,
            use_lmc=self.structural,
            use_ict=self.identification,
            repair=self.repair,
            lmc_mode=self.verifier_mode,
            aggregate=self.aggregate,
            max_steps=self.max_repair_steps,
            n_add_moves=self.n_add_moves,
            z_decide=self.z,
            prior_graphs=prior if self.use_prior else None,
            prior_weight=self.prior_weight,
            extra_checks=self.checks,
            variables=names,
        )
        out = engine.run(mats, T, Y, threshold=threshold)
        self.last_engine_ = engine
        if candidate_names is None and proposer_names is not None and len(proposer_names) == len(graphs):
            candidate_names = proposer_names
        labels = (
            list(candidate_names)
            if candidate_names is not None
            else [getattr(g, "name", None) or f"candidate {k}" for k, g in enumerate(graphs)]
        )
        plans = []

        def _checks(c):
            d = {}
            if self.structural:
                d["L1:local-Markov"] = float(c["p_lmc"])
            if self.identification:
                d["L2:ICT"] = float(c["p_ict"])
            for name, r in c.get("extra", {}).items():
                d[name] = float(r.p_value)
            return d

        for pl, lab in zip(out["plans"], labels):
            c = pl["cert"]
            checks = _checks(c)
            sets = adjustment_sets(pl["A"], T, Y)
            plans.append(
                PlanOutcome(
                    index=pl["k"],
                    name=str(lab),
                    passed=bool(c["passed"]),
                    initially_passed=bool(pl["init_passed"]),
                    checks=checks,
                    edits=[Edit(_KIND[k], names[a], names[b]) for k, a, b in pl["trace"]],
                    estimate=float(c["tau"]),
                    std_error=float(c["se"]),
                    adjustment_set=None if sets is None else [names[i] for i in sets["O"]],
                    null_effect_claim=bool(c["ict"]["null_claim"]),
                    score=float(c["score"]),
                    final_graph=pl["A"],
                    initial_checks=_checks(pl["init_cert"]),
                )
            )
        return AgentResult(
            estimate=float(out["tau"]),
            std_error=float(out["se_agg"]),
            decision=int(out["decision"]),
            threshold=threshold,
            verified=bool(out["verified"]),
            plans=plans,
            treatment=names[T],
            outcome=names[Y],
            estimand="total effect",
            alpha=self.alpha,
            z=self.z,
            stats=dict(
                n_verifications=engine.n_verifications,
                n_candidate_edits=engine.n_cand,
                n_initially_failing=out["n_init_fail"],
                n_repaired=out["n_repaired"],
                n_edits=out["n_edits"],
            ),
        )
