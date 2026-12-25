"""Graphical adjustment sets for total-effect identification.

For a candidate DAG and a query ``(T, Y)`` the functions below return the
adjustment sets that the graph implies, following

* Perković, Textor, Kalisch and Maathuis (2018), JMLR 18(220): causal nodes,
  forbidden set and the canonical adjustment set;
* Henckel, Perković and Maathuis (2022), JRSS-B 84(2): the optimal set ``O``,
  which has the smallest asymptotic variance among valid adjustment sets in
  causal linear models.
"""

from __future__ import annotations

from .graphs import ancestors, descendants, parents

__all__ = ["causal_nodes", "forbidden", "adjustment_sets", "optimal_set"]


def causal_nodes(A, T: int, Y: int) -> set[int]:
    """``cn(T, Y)``: nodes on proper causal paths from ``T`` to ``Y`` (``T`` excluded)."""
    deT = descendants(A, [T]) - {T}
    anY = ancestors(A, [Y])
    return deT & anY


def forbidden(A, T: int, Y: int) -> set[int]:
    """Forbidden set: descendants of the causal nodes, together with ``T``."""
    cn = causal_nodes(A, T, Y)
    if not cn:
        return {T}
    return descendants(A, list(cn)) | {T}


def adjustment_sets(A, T: int, Y: int) -> dict[str, list[int]] | None:
    """Valid adjustment sets implied by ``A`` for the total effect of ``T`` on ``Y``.

    Returns a dictionary with keys ``'pa'`` (parents of ``T``, omitted when ``Y`` is a
    parent of ``T``), ``'anc'`` (ancestors of ``T``), ``'can'`` (canonical set) and
    ``'O'`` (optimal set), or ``None`` when ``T`` is not an ancestor of ``Y`` in
    ``A`` -- in that case the graph claims a null effect.
    """
    cn = causal_nodes(A, T, Y)
    if Y not in cn:
        return None
    forb = forbidden(A, T, Y)
    sets: dict[str, list[int]] = {}
    pa = set(parents(A, T).tolist())
    if Y not in pa:
        sets["pa"] = sorted(pa)
    sets["anc"] = sorted(ancestors(A, [T]) - {T})
    can = ancestors(A, [T, Y]) - forb - {T, Y}
    sets["can"] = sorted(can)
    O: set[int] = set()
    for c in cn:
        O |= set(parents(A, c).tolist())
    O = O - forb
    sets["O"] = sorted(O)
    return sets


def optimal_set(A, T: int, Y: int) -> list[int] | None:
    """The optimal adjustment set ``O(T, Y)`` (``None`` for a null-effect graph)."""
    sets = adjustment_sets(A, T, Y)
    return None if sets is None else sets["O"]
