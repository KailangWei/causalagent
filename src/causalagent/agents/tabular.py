"""Verification-driven effect estimation from covariate-adjustment plans.

For tabular observational data with a binary treatment, a plan is an adjustment
set plus an estimator.  Verification levels:

* **L2 identification** -- ICT against the maximal pre-treatment reference set
  (paired doubly robust estimators, joint influence functions) and
  negative-control (pseudo-)outcome tests;
* **L3 estimation** -- agreement with the doubly robust estimate on the same set
  and a positivity/overlap check.

Repairs: augment the adjustment set with the omitted covariates ranked by
confounding relevance, trim comparison units with low propensity (ATT; the
estimand is unchanged because all treated units are kept), or switch a rejected
estimator to AIPW.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..consensus import selective_decision, verified_consensus
from ..estimators import (
    ATE_ESTIMATORS,
    ATT_ESTIMATORS,
    DOUBLY_ROBUST,
    _crossfit_mu,
    ate_aipw,
    ate_tlearner,
    propensity,
)
from ..results import AgentResult, Edit, PlanOutcome
from ..stats import se_of, wald_pvalue

__all__ = ["TabularEngine", "TabularCausalAgent", "AdjustmentPlan"]

_wald_p = wald_pvalue


class TabularEngine:
    """Index-based engine for covariate-adjustment plans (see module docstring).

    ``pseudo`` is a list of ``(pseudo_outcome_vector, excluded_column_indices)``
    pairs for negative-control tests; ``ref_set`` the indices of the maximal
    pre-treatment adjustment set (all columns by default).
    """

    def __init__(
        self,
        X,
        t,
        y,
        estimand="ATE",
        alpha=0.05,
        ref_set=None,
        pseudo=None,
        use_ict=True,
        use_agree=True,
        use_overlap=True,
        use_pseudo=True,
        repair=True,
        aggregate="median",
        z_decide=1.96,
        overlap_tol=0.10,
        max_aug_steps=3,
        trim_ladder=(0.02, 0.05, 0.10),
    ):
        if estimand not in ("ATE", "ATT"):
            raise ValueError("estimand must be 'ATE' or 'ATT'")
        self.X = np.asarray(X, float)
        self.t = np.asarray(t, float)
        self.y = np.asarray(y, float)
        self.n, self.p = self.X.shape
        self.estimand = estimand
        self.E = ATE_ESTIMATORS if estimand == "ATE" else ATT_ESTIMATORS
        self.dr = "AIPW"
        self.alpha = alpha
        self.ref = sorted(ref_set) if ref_set is not None else list(range(self.p))
        self.pseudo = pseudo
        self.flags = dict(ict=use_ict, agree=use_agree, overlap=use_overlap, pseudo=use_pseudo)
        self.do_repair = repair
        self.aggregate = aggregate
        self.z_decide = z_decide
        self.overlap_tol = overlap_tol
        self.max_aug_steps = max_aug_steps
        self.trim_ladder = trim_ladder
        self.cache: dict = {}
        self.n_exec = 0
        # confounding-relevance ranking used by the augmentation repair
        Xs = (self.X - self.X.mean(0)) / (self.X.std(0) + 1e-12)
        ct = np.abs(Xs.T @ (self.t - self.t.mean())) / self.n / (self.t.std() + 1e-12)
        ry = self.y - np.polyval(np.polyfit(self.t, self.y, 1), self.t)
        cy = np.abs(Xs.T @ (ry - ry.mean())) / self.n / (ry.std() + 1e-12)
        self.conf_score = ct * cy + 1e-3 * (ct + cy)

    # --------------------------------------------------------------- execute
    def _mask_all(self):
        return np.ones(self.n, bool)

    def execute(self, Z, m, mask=None, y=None, tag="y"):
        """Run estimator ``m`` on adjustment set ``Z`` (cached); returns ``(tau, IF, e)``."""
        Z = tuple(sorted(Z))
        mk = None if mask is None else hash(mask.tobytes())
        key = (Z, m, mk, tag)
        if key in self.cache:
            return self.cache[key]
        if m not in self.E:
            raise ValueError(f"unknown {self.estimand} estimator {m!r}; choose from {sorted(self.E)}")
        self.n_exec += 1
        mask = self._mask_all() if mask is None else mask
        yy = self.y if y is None else y
        Xz = self.X[mask][:, list(Z)]
        tt, yv = self.t[mask], yy[mask]
        ekey = ("e", Z, mk)
        if ekey not in self.cache:
            self.cache[ekey] = propensity(Xz, tt)
        e = self.cache[ekey]
        if self.estimand == "ATE":
            if m in ("AIPW", "T-learner"):
                mkey = ("mu", Z, mk, tag)
                if mkey not in self.cache:
                    self.cache[mkey] = _crossfit_mu(Xz, tt, yv)
                mus = self.cache[mkey]
                tau, IF = (
                    ate_aipw(Xz, tt, yv, e=e, mus=mus) if m == "AIPW" else ate_tlearner(Xz, tt, yv, mus=mus)
                )
            elif m == "IPW":
                tau, IF = self.E[m](Xz, tt, yv, e=e)
            else:
                tau, IF = self.E[m](Xz, tt, yv)
        else:
            if m in ("IPW", "AIPW", "Match"):
                tau, IF = self.E[m](Xz, tt, yv, e=e)
            else:
                tau, IF = self.E[m](Xz, tt, yv)
        full = np.zeros(self.n)
        full[mask] = IF * (self.n / mask.sum()) if mask.sum() < self.n else IF
        res = (tau, full, e)
        self.cache[key] = res
        return res

    # --------------------------------------------------------------- verify
    def verify(self, plan):
        Z, m, mask = plan["Z"], plan["m"], plan.get("mask")
        tau, IF, e = self.execute(Z, m, mask)
        c = dict(tau=tau, se=se_of(IF), checks={})
        if self.flags["ict"] and sorted(Z) != self.ref:
            ta, Ia, _ = self.execute(Z, self.dr, mask)
            tr, Ir, _ = self.execute(self.ref, self.dr, mask)
            c["checks"]["ict"] = _wald_p(Ia - Ir, ta - tr)
        if self.flags["pseudo"] and self.pseudo:
            ps = []
            for k, (yp, excl) in enumerate(self.pseudo):
                Zp = [z for z in Z if z not in excl]
                tp, Ip, _ = self.execute(Zp, m, mask, y=yp, tag=f"pseudo{k}")
                ps.append(_wald_p(Ip, tp))
            c["checks"]["pseudo"] = min(ps)
        if self.flags["agree"] and m not in DOUBLY_ROBUST:
            ta, Ia, _ = self.execute(Z, self.dr, mask)
            c["checks"]["agree"] = _wald_p(IF - Ia, tau - ta)
        if self.flags["overlap"]:
            mm = self._mask_all() if mask is None else mask
            tt = self.t[mm]
            if self.estimand == "ATE":
                bad = np.mean((e < 0.025) | (e > 0.975))
            else:
                bad = np.mean(e[tt == 1] > 0.975)
            c["checks"]["overlap"] = 1.0 if bad <= self.overlap_tol else 0.0
        c["passed"] = all(v > self.alpha for v in c["checks"].values())
        c["score"] = min([np.log(max(v, 1e-300)) for v in c["checks"].values()] + [0.0])
        return c

    # --------------------------------------------------------------- repair
    def repair(self, plan, cert):
        cur, cc = dict(plan), cert
        trace = []
        for _ in range(self.max_aug_steps + len(self.trim_ladder) + 3):
            if cc["passed"]:
                break
            ch = cc["checks"]
            nxt = None
            ident_fail = ch.get("ict", 1.0) <= self.alpha or ch.get("pseudo", 1.0) <= self.alpha
            missing = [j for j in self.ref if j not in cur["Z"]]
            if ident_fail and missing:
                missing.sort(key=lambda j: -self.conf_score[j])
                k = max(1, int(np.ceil(len(missing) / self.max_aug_steps)))
                nxt = dict(cur, Z=sorted(list(cur["Z"]) + missing[:k]))
                trace.append(f"augment+{k}")
            elif (
                (ident_fail or ch.get("overlap", 1.0) <= self.alpha)
                and self.estimand == "ATT"
                and cur.get("trim", -1) < len(self.trim_ladder) - 1
            ):
                lvl = cur.get("trim", -1) + 1
                _, _, e = self.execute(cur["Z"], self.dr, None)
                mask = (self.t == 1) | (e >= self.trim_ladder[lvl])
                nxt = dict(cur, mask=mask, trim=lvl)
                trace.append(f"trim{self.trim_ladder[lvl]}")
            elif ch.get("agree", 1.0) <= self.alpha and cur["m"] not in DOUBLY_ROBUST:
                nxt = dict(cur, m=self.dr)
                trace.append("to-DR")
            if nxt is None:
                break
            cur = nxt
            cc = self.verify(cur)
        return cur, cc, trace

    # --------------------------------------------------------------- run
    def run(self, plans):
        out_plans = []
        for k, pl in enumerate(plans):
            c = self.verify(pl)
            c0 = c
            trace = []
            final = pl
            if not c["passed"] and self.do_repair:
                p2, c2, trace = self.repair(pl, c)
                if c2["passed"] or c2["score"] > c["score"]:
                    final, c = p2, c2
                else:
                    trace = []
            out_plans.append(dict(k=k, plan=final, cert=c, init_cert=c0, trace=trace))
        ver = [o for o in out_plans if o["cert"]["passed"]]
        res = dict(plans=out_plans, n_verified=len(ver))
        if not ver:
            best = max(out_plans, key=lambda o: o["cert"]["score"])
            res.update(tau=best["cert"]["tau"], se_agg=np.inf, verified=False)
        else:
            tau, _, se_agg = verified_consensus(
                [o["cert"]["tau"] for o in ver],
                [o["cert"]["se"] for o in ver],
                self.aggregate,
                [o["cert"]["score"] for o in ver],
            )
            res.update(tau=tau, se_agg=se_agg, verified=True)
        return res

    def decide(self, res, c=0.0):
        """+1 (act), -1 (do not act) or 0 (abstain) for the rule 'act iff effect > c'."""
        return selective_decision(res["tau"], res["se_agg"], c, self.z_decide, res["verified"])


# ====================================================================== public API
@dataclass
class AdjustmentPlan:
    """A covariate-adjustment plan: adjustment set (column names) and estimator."""

    covariates: Sequence[str]
    estimator: str = "AIPW"
    name: str | None = None

    def label(self) -> str:
        return self.name or f"{len(self.covariates)} covariates | {self.estimator}"


_CHECK_NAMES = {
    "ict": "L2:ICT",
    "pseudo": "L2:negative-control",
    "agree": "L3:agreement",
    "overlap": "L3:overlap",
}


def _edit_from_trace(s: str) -> Edit:
    if s.startswith("augment+"):
        return Edit("augment", note=f"+{s.split('+')[1]} covariates")
    if s.startswith("trim"):
        return Edit("trim", note=f"controls with e < {s[4:]}")
    return Edit("switch-estimator", note="AIPW")


class TabularCausalAgent:
    """Verification-driven ATE/ATT estimation from competing adjustment plans.

    Parameters
    ----------
    estimand
        ``'ATE'`` or ``'ATT'``.
    alpha
        Level of every check.
    ict, negative_controls, agreement, overlap, repair
        Enable the individual checks and the repair loop.
    aggregate, z
        Consensus rule and critical value.
    overlap_tol, max_augment_steps, trim_ladder
        Overlap tolerance, number of augmentation blocks and the propensity
        thresholds of the trimming repair (ATT only).

    Estimators: ATE -- ``OLS``, ``IPW``, ``AIPW``, ``DML``, ``T-learner``;
    ATT -- ``Reg``, ``IPW``, ``AIPW``, ``Match``.
    """

    def __init__(
        self,
        estimand: str = "ATE",
        alpha: float = 0.05,
        *,
        ict: bool = True,
        negative_controls: bool = True,
        agreement: bool = True,
        overlap: bool = True,
        repair: bool = True,
        aggregate: str = "median",
        z: float = 1.96,
        overlap_tol: float = 0.10,
        max_augment_steps: int = 3,
        trim_ladder: Sequence[float] = (0.02, 0.05, 0.10),
    ):
        self.estimand = estimand
        self.alpha = alpha
        self.kw = dict(
            use_ict=ict,
            use_pseudo=negative_controls,
            use_agree=agreement,
            use_overlap=overlap,
            repair=repair,
            aggregate=aggregate,
            z_decide=z,
            overlap_tol=overlap_tol,
            max_aug_steps=max_augment_steps,
            trim_ladder=tuple(trim_ladder),
        )
        self.z = z
        self.last_engine_: TabularEngine | None = None

    def run(
        self,
        data: Any,
        treatment: str,
        outcome: str,
        plans: Sequence[AdjustmentPlan | Mapping],
        *,
        reference_covariates: Sequence[str] | None = None,
        negative_controls: Mapping[str, Sequence[str]] | None = None,
        threshold: float = 0.0,
    ) -> AgentResult:
        """Verify, repair and aggregate ``plans`` on ``data`` (a pandas DataFrame).

        ``reference_covariates`` is the maximal pre-treatment set used by ICT and
        by augmentation (default: the union of the plans' covariates, in order of
        appearance).  ``negative_controls`` maps a pseudo-outcome column to the
        columns that must be removed from an adjustment set before testing it,
        e.g. ``{"re75": ["re75", "u75"]}``.
        """
        plans = [p if isinstance(p, AdjustmentPlan) else AdjustmentPlan(**p) for p in plans]
        if reference_covariates is None:
            universe: list[str] = []
            for p in plans:
                universe += [c for c in p.covariates if c not in universe]
        else:
            universe = list(reference_covariates)
            extra = [c for p in plans for c in p.covariates if c not in universe]
            if extra:
                raise ValueError(f"plan covariates outside reference_covariates: {sorted(set(extra))}")
        X = data[universe].to_numpy(dtype=float)
        t = data[treatment].to_numpy(dtype=float)
        y = data[outcome].to_numpy(dtype=float)
        if not set(np.unique(t)) <= {0.0, 1.0}:
            raise ValueError("treatment must be binary (0/1)")
        pseudo = None
        if negative_controls:
            pseudo = [
                (data[col].to_numpy(dtype=float), [universe.index(c) for c in excl if c in universe])
                for col, excl in negative_controls.items()
            ]
        engine = TabularEngine(
            X,
            t,
            y,
            estimand=self.estimand,
            alpha=self.alpha,
            ref_set=list(range(len(universe))),
            pseudo=pseudo,
            **self.kw,
        )
        res = engine.run([dict(Z=[universe.index(c) for c in p.covariates], m=p.estimator) for p in plans])
        self.last_engine_ = engine
        outs = []
        for o, p in zip(res["plans"], plans):
            c, c0 = o["cert"], o["init_cert"]
            fin = o["plan"]
            mask = fin.get("mask")
            outs.append(
                PlanOutcome(
                    index=o["k"],
                    name=p.label(),
                    passed=bool(c["passed"]),
                    initially_passed=bool(c0["passed"]),
                    checks={_CHECK_NAMES[k]: float(v) for k, v in c["checks"].items()},
                    edits=[_edit_from_trace(s) for s in o["trace"]],
                    estimate=float(c["tau"]),
                    std_error=float(c["se"]),
                    adjustment_set=[universe[i] for i in sorted(fin["Z"])],
                    score=float(c["score"]),
                    info={"estimator": fin["m"], "n_trimmed": 0 if mask is None else int((~mask).sum())},
                    initial_checks={_CHECK_NAMES[k]: float(v) for k, v in c0["checks"].items()},
                )
            )
        decision = engine.decide(res, threshold)
        return AgentResult(
            estimate=float(res["tau"]),
            std_error=float(res["se_agg"]),
            decision=int(decision),
            threshold=threshold,
            verified=bool(res["verified"]),
            plans=outs,
            treatment=treatment,
            outcome=outcome,
            estimand=self.estimand,
            alpha=self.alpha,
            z=self.z,
            stats=dict(n_estimator_runs=engine.n_exec),
        )
