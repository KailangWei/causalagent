"""Directed-acyclic-graph utilities and graph-format conversion.

Convention used throughout the package: an adjacency matrix ``A`` has
``A[i, j] == 1`` if and only if the graph contains the edge ``i -> j``.

Besides index-based helpers (ancestors, descendants, acyclicity, topological
order, structural Hamming distance), this module converts the graph formats that
users typically have at hand -- adjacency matrices, :mod:`networkx` digraphs,
edge lists over variable names and plain-text edge lists -- into adjacency
matrices aligned with a fixed variable order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np

__all__ = [
    "parents",
    "children",
    "ancestors",
    "descendants",
    "is_acyclic",
    "topo_order",
    "creates_cycle",
    "shd",
    "to_adjacency",
    "parse_edge_list",
    "adjacency_to_edges",
    "GraphLike",
]

GraphLike = Any  # np.ndarray | networkx.DiGraph | Iterable[tuple[str, str]] | str


# --------------------------------------------------------------------------- basics
def parents(A: np.ndarray, j: int) -> np.ndarray:
    """Indices of the parents of node ``j``."""
    return np.flatnonzero(A[:, j])


def children(A: np.ndarray, j: int) -> np.ndarray:
    """Indices of the children of node ``j``."""
    return np.flatnonzero(A[j, :])


def _reach(A: np.ndarray, start: Iterable[int], forward: bool = True) -> set[int]:
    M = A if forward else A.T
    start = list(start)
    seen = set(start)
    stack = list(start)
    while stack:
        v = stack.pop()
        for w in np.flatnonzero(M[v]):
            if w not in seen:
                seen.add(int(w))
                stack.append(int(w))
    return seen


def ancestors(A: np.ndarray, nodes: Iterable[int]) -> set[int]:
    """Ancestors of ``nodes`` (the nodes themselves included)."""
    return _reach(A, [int(n) for n in nodes], forward=False)


def descendants(A: np.ndarray, nodes: Iterable[int]) -> set[int]:
    """Descendants of ``nodes`` (the nodes themselves included)."""
    return _reach(A, [int(n) for n in nodes], forward=True)


def is_acyclic(A: np.ndarray) -> bool:
    """``True`` if the directed graph ``A`` has no directed cycle (Kahn's algorithm)."""
    A = A.astype(bool).copy()
    p = A.shape[0]
    indeg = A.sum(0).astype(int)
    q = [i for i in range(p) if indeg[i] == 0]
    cnt = 0
    while q:
        v = q.pop()
        cnt += 1
        for w in np.flatnonzero(A[v]):
            indeg[w] -= 1
            if indeg[w] == 0:
                q.append(w)
    return cnt == p


def topo_order(A: np.ndarray) -> list[int]:
    """A deterministic topological order (smallest available index first)."""
    A = A.astype(bool)
    p = A.shape[0]
    indeg = A.sum(0).astype(int)
    q = sorted([i for i in range(p) if indeg[i] == 0])
    order = []
    while q:
        v = q.pop(0)
        order.append(v)
        for w in np.flatnonzero(A[v]):
            indeg[w] -= 1
            if indeg[w] == 0:
                q.append(int(w))
    return order


def creates_cycle(A: np.ndarray, i: int, j: int) -> bool:
    """Would adding ``i -> j`` create a directed cycle?  (iff ``i`` is a descendant of ``j``)."""
    return i in descendants(A, [j])


def shd(A: np.ndarray, B: np.ndarray) -> int:
    """Structural Hamming distance: missing/extra adjacencies plus reversed edges."""
    A = A.astype(bool)
    Bt = B.astype(bool)
    skelA = A | A.T
    skelB = Bt | Bt.T
    d = 0
    p = A.shape[0]
    for i in range(p):
        for j in range(i + 1, p):
            if skelA[i, j] != skelB[i, j]:
                d += 1
            elif skelA[i, j] and (A[i, j] != Bt[i, j]):
                d += 1
    return d


# --------------------------------------------------------------------------- formats
_ARROW = r"-->|->|→|=>"


def _is_numeric_matrix(graph: Any) -> bool:
    if isinstance(graph, np.ndarray):
        return graph.ndim == 2
    if isinstance(graph, (str, Mapping)) or hasattr(graph, "edges"):
        return False
    try:
        arr = np.asarray(graph)
    except (ValueError, TypeError):
        return False
    return arr.ndim == 2 and arr.dtype.kind in "biuf" and arr.shape[0] == arr.shape[1]


def parse_edge_list(text: str) -> list[tuple[str, str]]:
    """Parse ``"A -> B"`` style edge lists (one edge per line or separated by ``;``).

    Lines starting with ``#`` are ignored; chains such as ``A -> B -> C`` are
    expanded into consecutive edges.
    """
    edges: list[tuple[str, str]] = []
    for raw in re.split(r"[\n;]", text):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        parts = [p.strip().strip("`'\"") for p in re.split(_ARROW, line)]
        parts = [p.rstrip(",.") for p in parts]
        if len(parts) < 2 or any(not p for p in parts):
            continue
        edges += list(zip(parts[:-1], parts[1:]))
    return edges


def to_adjacency(
    graph: GraphLike, variables: Sequence[str] | None = None, *, strict: bool = True
) -> np.ndarray:
    """Convert a graph in any supported format to an integer adjacency matrix.

    Parameters
    ----------
    graph
        One of: a ``(p, p)`` array-like adjacency matrix; a :class:`networkx.DiGraph`;
        an iterable of ``(parent, child)`` name pairs; a mapping ``child -> parents``;
        or a string with one ``"A -> B"`` edge per line.
    variables
        Variable order of the returned matrix (required for every format except a
        matrix).  Names not in ``variables`` raise ``KeyError`` when ``strict``;
        otherwise the corresponding edges are dropped.
    """
    if _is_numeric_matrix(graph):
        A = (np.asarray(graph) != 0).astype(int)
        if A.ndim != 2 or A.shape[0] != A.shape[1]:
            raise ValueError("adjacency matrix must be square")
        if variables is not None and len(variables) != A.shape[0]:
            raise ValueError("adjacency matrix size does not match the number of variables")
        np.fill_diagonal(A, 0)
        return A
    if variables is None:
        raise ValueError("`variables` is required for non-matrix graph formats")
    index = {str(v): i for i, v in enumerate(variables)}
    if hasattr(graph, "edges") and hasattr(graph, "nodes"):  # networkx-like
        edges = [(str(u), str(v)) for u, v in graph.edges()]
    elif isinstance(graph, str):
        edges = parse_edge_list(graph)
    elif isinstance(graph, Mapping):
        edges = [(str(pa), str(ch)) for ch, pas in graph.items() for pa in pas]
    else:
        edges = [(str(u), str(v)) for u, v in graph]
    A = np.zeros((len(variables), len(variables)), int)
    for u, v in edges:
        if u not in index or v not in index:
            if strict:
                missing = u if u not in index else v
                raise KeyError(f"unknown variable in graph: {missing!r}")
            continue
        if u != v:
            A[index[u], index[v]] = 1
    return A


def adjacency_to_edges(A: np.ndarray, variables: Sequence[str] | None = None) -> list[tuple[Any, Any]]:
    """List the edges of ``A`` as ``(parent, child)`` pairs (names if given)."""
    names = list(variables) if variables is not None else list(range(A.shape[0]))
    return [(names[i], names[j]) for i, j in zip(*np.nonzero(A))]
