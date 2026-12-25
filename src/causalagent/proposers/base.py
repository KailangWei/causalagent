"""Proposer protocol and simple proposers.

A proposer is any object with ``propose(variables, data) -> list[graph]``; the
graphs may use any format accepted by :func:`causalagent.graphs.to_adjacency`.
Proposers can wrap LLMs, domain experts, discovery algorithms or stored graphs,
and they can be combined with :class:`EnsembleProposer`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol

import numpy as np

from ..graphs import creates_cycle, to_adjacency

__all__ = ["Proposer", "StaticProposer", "EnsembleProposer", "majority_graph"]


class Proposer(Protocol):
    def propose(self, variables: Sequence[str], data: np.ndarray | None) -> list[Any]: ...


class StaticProposer:
    """Return a fixed list of graphs (e.g. expert-drawn or stored LLM outputs)."""

    def __init__(self, graphs: Sequence[Any], names: Sequence[str] | None = None):
        self.graphs = list(graphs)
        self.names_ = (
            list(names) if names is not None else [f"graph-{k + 1}" for k in range(len(self.graphs))]
        )

    def propose(self, variables: Sequence[str], data: np.ndarray | None = None) -> list[np.ndarray]:
        return [to_adjacency(g, list(variables)) for g in self.graphs]


def majority_graph(cands: Sequence[np.ndarray]) -> np.ndarray:
    """Self-consistency aggregate: edges present in a strict majority of the candidates.

    Orientation is decided by vote and cycles are broken by dropping the edges
    with the weakest support.
    """
    K = len(cands)
    S = np.sum([c.astype(int) for c in cands], 0)
    p = S.shape[0]
    edges = []
    for i in range(p):
        for j in range(p):
            if i < j:
                tot = S[i, j] + S[j, i]
                if tot > K / 2:
                    if S[i, j] >= S[j, i]:
                        edges.append((tot, S[i, j], i, j))
                    else:
                        edges.append((tot, S[j, i], j, i))
    edges.sort(reverse=True)
    A = np.zeros((p, p), int)
    for _tot, _v, i, j in edges:
        if not creates_cycle(A, i, j):
            A[i, j] = 1
    return A


class EnsembleProposer:
    """Concatenate the graphs of several proposers, optionally adding their majority graph.

    Mirrors the pool of the graph benchmark: knowledge proposals, their
    self-consistency aggregate and a data-driven (PC) graph.  ``majority_of``
    selects which member proposers feed the majority graph (default: all).
    """

    def __init__(self, *proposers: Any, add_majority: bool = True, majority_of: Sequence[int] | None = None):
        self.proposers = list(proposers)
        self.add_majority = add_majority
        self.majority_of = majority_of
        self.knowledge_graphs_: list[np.ndarray] = []

    def propose(self, variables: Sequence[str], data: np.ndarray | None = None) -> list[np.ndarray]:
        variables = list(variables)
        groups = [[to_adjacency(g, variables) for g in p.propose(variables, data)] for p in self.proposers]
        idx = range(len(groups)) if self.majority_of is None else self.majority_of
        knowledge = [g for k in idx for g in groups[k]]
        self.knowledge_graphs_ = knowledge
        out = [g for grp in groups for g in grp]
        names = []
        for p, grp in zip(self.proposers, groups):
            own = list(getattr(p, "names_", []) or [])
            names += own if len(own) == len(grp) else [f"{type(p).__name__}-{k + 1}" for k in range(len(grp))]
        if self.add_majority and knowledge:
            pos = sum(len(groups[k]) for k in idx if k < len(groups))
            out.insert(pos, majority_graph(knowledge))
            names.insert(pos, "majority")
        self.names_ = names
        return out
