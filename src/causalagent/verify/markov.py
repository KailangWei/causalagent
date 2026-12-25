"""L1 structural verification: query-targeted local Markov tests."""

from __future__ import annotations

from ..adjustment import adjustment_sets, causal_nodes
from ..graphs import ancestors, descendants, parents
from ..stats import Data, node_lmc_test, simes

__all__ = ["LocalMarkovVerifier"]


class LocalMarkovVerifier:
    """Falsify a candidate DAG through its local Markov conditions (LMCs).

    Modes
    -----
    ``'core'`` (default)
        Test the identification core ``K = {T, Y} ∪ pa(T) ∪ pa(Y) ∪ O(T, Y) ∪ cn(T, Y)``,
        with non-descendants taken inside the ancestral closure ``R = An({T, Y})``.
    ``'ancestral'``
        Test every node of ``R``.
    ``'global'``
        Test every node of the graph (whole-graph falsification).

    Node-wise exact F tests are combined with Simes' procedure.  ``run`` returns
    the combined p-value and, per tested node, ``(p_value, diagnostics)`` where the
    diagnostics are ``(non-descendant, t statistic)`` pairs used by the repair
    operator to localise a violation.
    """

    MODES = ("core", "ancestral", "global")

    def __init__(self, D: Data, mode: str = "core"):
        if mode not in self.MODES:
            raise ValueError(f"mode must be one of {self.MODES}")
        self.D = D
        self.mode = mode

    def tested_nodes(self, A, T: int, Y: int):
        p = A.shape[0]
        if self.mode == "global":
            return list(range(p)), list(range(p))
        R = sorted(ancestors(A, [T, Y]))
        if self.mode == "ancestral":
            return R, R
        K = {T, Y} | set(parents(A, T).tolist()) | set(parents(A, Y).tolist())
        sets = adjustment_sets(A, T, Y)
        if sets is not None:
            K |= set(sets["O"]) | causal_nodes(A, T, Y)
        return sorted(K), R

    def run(self, A, T: int, Y: int):
        K, R = self.tested_nodes(A, T, Y)
        res = {}
        for j in K:
            de = descendants(A, [j])
            pa = [int(v) for v in parents(A, j)]
            nd = [w for w in R if w not in de]
            res[j] = node_lmc_test(self.D, j, pa, nd)
        return simes([v[0] for v in res.values()]), res
