"""Extension point for user-defined verification checks.

A check is any callable that receives a :class:`CheckContext` and returns a
:class:`~causalagent.results.CheckResult`.  Checks added to an agent are run for
every plan after the built-in L1/L2 checks; a plan is verified only if every
check exceeds the agent's level ``alpha``.  Example::

    def no_edge_into_treatment_from(var):
        def check(ctx):
            j = ctx.index(var)
            bad = bool(ctx.adjacency[j, ctx.treatment])
            return CheckResult(f"forbid {var}->T", 0.0 if bad else 1.0, level="custom")
        return check
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from ..results import CheckResult
from ..stats import Data

__all__ = ["CheckContext", "Check", "forbidden_edge_check", "required_edge_check"]


@dataclass
class CheckContext:
    """Everything a custom check may inspect."""

    data: Data
    adjacency: np.ndarray
    treatment: int
    outcome: int
    adjustment_sets: dict[str, list[int]] | None
    variables: list[Any] = field(default_factory=list)

    def index(self, name: Any) -> int:
        return self.variables.index(name) if self.variables else int(name)


class Check(Protocol):
    def __call__(self, ctx: CheckContext) -> CheckResult: ...


def forbidden_edge_check(source: Any, target: Any) -> Callable[[CheckContext], CheckResult]:
    """Background-knowledge check: reject plans containing ``source -> target``."""

    def check(ctx: CheckContext) -> CheckResult:
        bad = bool(ctx.adjacency[ctx.index(source), ctx.index(target)])
        return CheckResult(f"forbid {source}->{target}", 0.0 if bad else 1.0, level="custom")

    return check


def required_edge_check(source: Any, target: Any) -> Callable[[CheckContext], CheckResult]:
    """Background-knowledge check: reject plans lacking ``source -> target``."""

    def check(ctx: CheckContext) -> CheckResult:
        ok = bool(ctx.adjacency[ctx.index(source), ctx.index(target)])
        return CheckResult(f"require {source}->{target}", 1.0 if ok else 0.0, level="custom")

    return check
