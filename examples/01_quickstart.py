"""Quick start: verify, repair and aggregate competing causal graphs.

Ground truth:  Z -> T, Z -> Y, T -> M, M -> Y, W -> Y   (effect of T on Y = 0.35)
Three candidate graphs are proposed -- one correct, two with typical mistakes.
"""

import numpy as np
import pandas as pd

from causalagent import CausalAgent

rng = np.random.default_rng(0)
n = 3000
Z, W = rng.normal(size=n), rng.normal(size=n)
T = 0.8 * Z + rng.normal(size=n)
M = 0.7 * T + rng.normal(size=n)
Y = 0.5 * M + 0.6 * Z + 0.4 * W + rng.normal(size=n)
df = pd.DataFrame(dict(Z=Z, W=W, T=T, M=M, Y=Y))

candidates = {
    "expert": "Z -> T\nZ -> Y\nT -> M\nM -> Y\nW -> Y",
    "llm-sample-1": "Z -> T\nT -> M\nM -> Y\nW -> Y",  # forgets the confounding path Z -> Y
    "llm-sample-2": "Z -> T\nT -> Y\nW -> Y",  # skips the mediator and Z -> Y
}

agent = CausalAgent(alpha=0.05)
result = agent.run(
    df, list(candidates.values()), treatment="T", outcome="Y", candidate_names=list(candidates)
)

print(result.summary())
print("\ninterval:", np.round(result.interval, 3), "| decision:", result.decision_label)

# every plan carries its audit trail
for plan in result.plans:
    print(
        f"{plan.name:>13}: initial checks {plan.initial_checks} -> final {plan.checks}; "
        f"edits {[e.describe() for e in plan.edits]}; adjust for {plan.adjustment_set}"
    )

# machine-readable report
with open("quickstart_report.json", "w") as f:
    f.write(result.to_json(indent=2))
