"""Simulated imperfect-expert proposals (the proposal model of the graph benchmark)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ..graphs import creates_cycle, to_adjacency

__all__ = ["perturb_graph", "omit_covariates", "NoisyExpertProposer"]


def perturb_graph(Atrue: np.ndarray, rho: float, rng: np.random.Generator) -> np.ndarray:
    """Imperfect-knowledge proposal: delete / reverse / add edges at rate ``rho``.

    Each true edge is deleted with probability ``rho/2`` or reversed with
    probability ``rho/2`` (when the reversal keeps the graph acyclic); then
    ``round(rho/2 * |E|)`` spurious edges are added without creating cycles.
    """
    A = Atrue.astype(bool).copy()
    edges = list(zip(*np.nonzero(A)))
    nE = len(edges)
    rng.shuffle(edges)
    for i, j in edges:
        u = rng.random()
        if u < rho / 2:
            A[i, j] = False
        elif u < rho:
            A[i, j] = False
            if not creates_cycle(A, j, i):
                A[j, i] = True
            else:
                A[i, j] = True
    n_add = int(round(rho / 2 * nE))
    p = A.shape[0]
    tries = 0
    while n_add > 0 and tries < 100 * p:
        tries += 1
        i, j = rng.integers(p), rng.integers(p)
        if i == j or A[i, j] or A[j, i]:
            continue
        if creates_cycle(A, i, j):
            continue
        A[i, j] = True
        n_add -= 1
    return A.astype(int)


def omit_covariates(
    covariates: Sequence[str], rho: float, rng: np.random.Generator, blind: Sequence[str] = ()
) -> list[str]:
    """Covariate-set proposal that omits each covariate w.p. ``rho`` and always omits ``blind``."""
    blind = set(blind)
    return [c for c in covariates if rng.random() > rho and c not in blind]


class NoisyExpertProposer:
    """Draw ``n_proposals`` independent perturbations of a reference graph.

    Useful for stress-testing an analysis pipeline against imperfect knowledge:
    the same error model (missing, reversed and spurious edges at rate ``rho``)
    produces the proposals in the graph benchmark.
    """

    def __init__(self, reference_graph, rho: float = 0.3, n_proposals: int = 5, seed=None):
        self.reference_graph = reference_graph
        self.rho = rho
        self.n_proposals = n_proposals
        self.rng = np.random.default_rng(seed)

    def propose(self, variables: Sequence[str], data=None) -> list[np.ndarray]:
        A = to_adjacency(self.reference_graph, list(variables))
        self.names_ = [f"expert-{k + 1}" for k in range(self.n_proposals)]
        return [perturb_graph(A, self.rho, self.rng) for _ in range(self.n_proposals)]
