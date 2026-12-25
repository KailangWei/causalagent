"""Add background knowledge and custom checks to the verifier.

A check is any callable ``check(ctx) -> CheckResult``; ``ctx`` exposes the data,
the candidate adjacency matrix, the query and the implied adjustment sets.
"""

import numpy as np
import pandas as pd

from causalagent import CausalAgent, CheckResult, forbidden_edge_check
from causalagent.stats import ols_effect

rng = np.random.default_rng(2)
n = 3000
Z = rng.normal(size=n)
T = 0.8 * Z + rng.normal(size=n)
M = 0.7 * T + rng.normal(size=n)
Y = 0.5 * M + 0.6 * Z + rng.normal(size=n)
df = pd.DataFrame(dict(Z=Z, T=T, M=M, Y=Y))


def precise_enough(max_se: float):
    """Custom L3-style check: reject plans whose estimate is too imprecise."""

    def check(ctx):
        sets = ctx.adjustment_sets
        if sets is None:  # null-effect claim: nothing to estimate
            return CheckResult("precision", 1.0, level="custom")
        _, _, se = ols_effect(ctx.data, ctx.treatment, ctx.outcome, sets["O"])
        return CheckResult("precision", 1.0 if se <= max_se else 0.0, level="custom", details={"se": se})

    return check


candidates = ["Z -> T\nZ -> Y\nT -> M\nM -> Y", "T -> M\nM -> Y", "Y -> T\nZ -> T\nZ -> Y"]
agent = CausalAgent(
    checks=[
        forbidden_edge_check("Y", "T"),  # outcomes cannot cause the treatment
        precise_enough(max_se=0.05),
    ],
    verifier_mode="global",  # test every node: candidate 2 leaves Z disconnected
)
print(agent.run(df, candidates, "T", "Y").summary())
