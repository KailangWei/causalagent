"""Evaluate your own method on the graph benchmark.

A benchmark method receives a :class:`BenchmarkInstance` (data, proposals, pool,
ground truth) and a query ``(T, Y)`` and returns ``(estimate, std_error, decision)``.
Requires ``pip install causalagent[discovery,datasets]``.
"""

import numpy as np

from causalagent.baselines import oset_estimate
from causalagent.benchmarks import GraphBenchmark, standard_methods, summarize


def lowest_bic_proposal(inst, T, Y):
    """Example custom method: execute the pool graph with the best BIC."""
    from causalagent.baselines import bic_score

    best = min(inst.pool, key=lambda A: bic_score(inst.data, A))
    est, se = oset_estimate(inst.data, best, T, Y)
    return est, se, int(np.sign(est)) if abs(est) > 1.96 * se else 0


methods = standard_methods()
methods["BIC-Select (custom)"] = lowest_bic_proposal

bench = GraphBenchmark("ecoli70", n=2000, rho=0.3, K=5, n_queries=10)
results = bench.evaluate(methods, seeds=[0, 1])
print(summarize(results).round(3).to_string())
