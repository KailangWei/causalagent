"""Verified consensus and the selective decision rule."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

__all__ = ["verified_consensus", "selective_decision"]

MAD_SCALE = 1.4826


def verified_consensus(
    taus: Sequence[float],
    ses: Sequence[float],
    aggregate: str = "median",
    scores: Sequence[float] | None = None,
) -> tuple[float, float, float]:
    """Aggregate the estimates of verified plans.

    Returns ``(estimate, typical_se, inflated_se)`` where
    ``inflated_se**2 = median(se**2) + (1.4826 * MAD(estimates))**2`` adds the
    between-plan dispersion to the typical within-plan variance.

    ``aggregate`` is ``'median'`` (default), ``'mean'`` or ``'top1'`` (the plan with
    the highest certificate ``scores``).
    """
    taus = np.asarray(taus, float)
    ses = np.asarray(ses, float)
    if aggregate == "median":
        tau = float(np.median(taus))
    elif aggregate == "top1":
        if scores is None:
            raise ValueError("aggregate='top1' requires certificate scores")
        tau = float(taus[int(np.argmax(np.asarray(scores, float)))])
    elif aggregate == "mean":
        tau = float(np.mean(taus))
    else:
        raise ValueError(f"unknown aggregate: {aggregate!r}")
    mad = MAD_SCALE * np.median(np.abs(taus - np.median(taus))) if len(taus) > 1 else 0.0
    se_agg = float(np.sqrt(np.median(ses**2) + mad**2))
    return tau, float(np.median(ses)), se_agg


def selective_decision(
    estimate: float, se: float, threshold: float = 0.0, z: float = 1.96, verified: bool = True
) -> int:
    """+1 if the interval lies above ``threshold``, -1 if below, 0 (abstain) otherwise."""
    if not verified or not np.isfinite(se):
        return 0
    d = estimate - threshold
    if abs(d) > z * se:
        return int(np.sign(d))
    return 0
