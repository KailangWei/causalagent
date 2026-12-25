"""Data-driven proposals: the PC algorithm (via causal-learn) and DAG extensions."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ..graphs import creates_cycle, topo_order

__all__ = ["run_pc", "dag_extension", "PCProposer"]


def run_pc(X: np.ndarray, alpha: float = 0.01) -> tuple[np.ndarray, np.ndarray]:
    """Run PC with Fisher-z tests; returns ``(directed, undirected)`` adjacency matrices.

    Requires the optional dependency ``causal-learn`` (``pip install causalagent[discovery]``).
    """
    try:
        from causallearn.search.ConstraintBased.PC import pc
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ImportError("run_pc requires causal-learn: pip install 'causalagent[discovery]'") from exc
    cg = pc(X, alpha=alpha, indep_test="fisherz", show_progress=False)
    G = cg.G.graph
    p = G.shape[0]
    directed = np.zeros((p, p), int)
    undirected = np.zeros((p, p), int)
    for i in range(p):
        for j in range(p):
            if i == j:
                continue
            if G[j, i] == 1 and G[i, j] == -1:
                directed[i, j] = 1
            elif G[i, j] == -1 and G[j, i] == -1 and i < j:
                undirected[i, j] = undirected[j, i] = 1
            elif G[i, j] == 1 and G[j, i] == 1 and i < j:
                undirected[i, j] = undirected[j, i] = 1
    return directed, undirected


def dag_extension(directed: np.ndarray, undirected: np.ndarray) -> np.ndarray:
    """Orient a partially directed graph into a DAG following a topological order."""
    p = directed.shape[0]
    A = np.zeros((p, p), int)
    for i, j in zip(*np.nonzero(directed)):
        if not creates_cycle(A, i, j):
            A[i, j] = 1
    order = topo_order(A)
    pos = {v: k for k, v in enumerate(order)}
    for i in range(p):
        for j in range(i + 1, p):
            if undirected[i, j]:
                a, b = (i, j) if pos[i] < pos[j] else (j, i)
                if not creates_cycle(A, a, b):
                    A[a, b] = 1
                elif not creates_cycle(A, b, a):
                    A[b, a] = 1
    return A


class PCProposer:
    """Propose the DAG extension of the CPDAG estimated by PC from the data."""

    def __init__(self, alpha: float = 0.01):
        self.alpha = alpha
        self.cpdag_: tuple[np.ndarray, np.ndarray] | None = None

    def propose(self, variables: Sequence[str], data: np.ndarray) -> list[np.ndarray]:
        if data is None:
            raise ValueError("PCProposer needs data")
        self.cpdag_ = run_pc(np.asarray(data, float), self.alpha)
        self.names_ = ["pc"]
        return [dag_extension(*self.cpdag_)]
