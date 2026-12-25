"""Typed result objects returned by the public API."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

__all__ = ["CheckResult", "Edit", "PlanOutcome", "AgentResult", "DECISION_LABELS"]

DECISION_LABELS = {1: "act", -1: "do not act", 0: "abstain"}


@dataclass(frozen=True)
class CheckResult:
    """Outcome of one verification check (higher p-value = less evidence against the plan)."""

    name: str
    p_value: float
    level: str = "custom"  # 'L1', 'L2', 'L3' or 'custom'
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def log_p(self) -> float:
        return math.log(max(self.p_value, 1e-300))


@dataclass(frozen=True)
class Edit:
    """One repair action applied to a plan."""

    kind: str  # add | delete | reverse | augment | trim | switch-estimator
    source: Any = None
    target: Any = None
    note: str = ""

    def describe(self) -> str:
        if self.kind in ("add", "delete", "reverse"):
            arrow = {"add": "+", "delete": "-", "reverse": "~"}[self.kind]
            return f"{arrow}({self.source} -> {self.target})"
        return f"{self.kind}{'(' + self.note + ')' if self.note else ''}"


@dataclass
class PlanOutcome:
    """Verification, repair and estimation record of one candidate plan."""

    index: int
    name: str
    passed: bool
    initially_passed: bool
    checks: dict[str, float]
    edits: list[Edit]
    estimate: float
    std_error: float
    adjustment_set: list[Any] | None = None
    null_effect_claim: bool = False
    score: float = 0.0
    final_graph: Any = None  # adjacency of the (repaired) graph, graph plans only
    info: dict[str, Any] = field(default_factory=dict)
    initial_checks: dict[str, float] = field(default_factory=dict)  # certificate before repair

    @property
    def repaired(self) -> bool:
        return len(self.edits) > 0


@dataclass
class AgentResult:
    """Output of a verification-driven analysis.

    ``estimate`` and ``std_error`` come from the verified consensus (median of the
    verified plans, with the between-plan dispersion added to the variance).
    ``decision`` is +1 (effect above the threshold), -1 (below) or 0 (abstain).
    """

    estimate: float
    std_error: float
    decision: int
    threshold: float
    verified: bool
    plans: list[PlanOutcome]
    treatment: Any = None
    outcome: Any = None
    estimand: str = "total effect"
    alpha: float = 0.05
    z: float = 1.96
    stats: dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------ views
    @property
    def interval(self) -> tuple[float, float]:
        """Dispersion-inflated interval ``estimate ± z * std_error`` (infinite if unverified)."""
        return (self.estimate - self.z * self.std_error, self.estimate + self.z * self.std_error)

    @property
    def decision_label(self) -> str:
        return DECISION_LABELS[int(self.decision)]

    @property
    def n_verified(self) -> int:
        return sum(p.passed for p in self.plans)

    @property
    def verified_plans(self) -> list[PlanOutcome]:
        return [p for p in self.plans if p.passed]

    def summary(self) -> str:
        """Human-readable audit report."""
        lo, hi = self.interval
        lines = [
            f"CausalAgent result: {self.estimand} of {self.treatment!s} on {self.outcome!s}",
            f"  estimate     : {self.estimate:.4g}",
            f"  95% interval : [{lo:.4g}, {hi:.4g}]"
            if self.verified
            else "  95% interval : unavailable (no verified plan)",
            f"  decision     : {self.decision_label} (threshold {self.threshold:g})",
            f"  verified     : {self.n_verified}/{len(self.plans)} plans",
            "",
            f"  {'#':>2}  {'plan':<22} {'status':<10} {'estimate':>10} {'s.e.':>9}  checks / repairs",
        ]
        for p in self.plans:
            status = "verified" if p.passed else "rejected"
            if p.passed and p.repaired:
                status = "repaired"
            checks = ", ".join(f"{k}={v:.3g}" for k, v in p.checks.items())
            edits = " ".join(e.describe() for e in p.edits)
            lines.append(
                f"  {p.index:>2}  {p.name[:22]:<22} {status:<10} {p.estimate:>10.4g} "
                f"{p.std_error:>9.3g}  {checks}{'  | ' + edits if edits else ''}"
            )
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        for p in d["plans"]:
            if isinstance(p.get("final_graph"), np.ndarray):
                p["final_graph"] = p["final_graph"].tolist()
        d["interval"] = list(self.interval)
        d["decision_label"] = self.decision_label
        return _jsonable(d)

    def to_json(self, **kwargs) -> str:
        return json.dumps(self.to_dict(), **kwargs)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"AgentResult(estimate={self.estimate:.4g}, std_error={self.std_error:.3g}, "
            f"decision={self.decision_label!r}, verified={self.n_verified}/{len(self.plans)})"
        )


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        v = float(x)
        return v if math.isfinite(v) else None
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    return x
