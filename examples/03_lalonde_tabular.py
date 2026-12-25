"""LaLonde job-training study: verification-driven ATT estimation from adjustment plans.

The NSW treated units are compared with the CPS comparison group, a classic case
where observational estimators disagree with the experimental benchmark
(1.79 thousand US dollars).  Twenty plans (five covariate sets x four ATT
estimators) are verified with ICT, a negative-control test on 1975 earnings,
estimator agreement and overlap; failing plans are repaired.

Requires ``pip install causalagent[datasets]`` (downloads the data on first use).
Runtime: a few minutes (cross-fitted gradient boosting on 16,177 units).
"""

from causalagent import AdjustmentPlan, TabularCausalAgent
from causalagent.datasets import LALONDE_COVARIATES, load_lalonde

df, benchmark = load_lalonde("CPS")
demo = ["age", "educ", "black", "hisp", "married", "nodegree"]
sets = {
    "demographics": demo,
    "+re75": demo + ["re75"],
    "+re74,re75": demo + ["re74", "re75"],
    "+unemployment": demo + ["re74", "re75", "u74", "u75"],
    "Dehejia-Wahba": LALONDE_COVARIATES,
}
plans = [
    AdjustmentPlan(cov, est, f"{name} | {est}")
    for name, cov in sets.items()
    for est in ("Reg", "IPW", "AIPW", "Match")
]

agent = TabularCausalAgent(estimand="ATT", alpha=0.05)
result = agent.run(
    df,
    "treat",
    "re78",
    plans,
    reference_covariates=LALONDE_COVARIATES,
    negative_controls={"re75": ["re75", "u75", "re75sq"]},
    threshold=0.0,
)

print(result.summary())
print(
    f"\nexperimental benchmark: {benchmark:.2f} k$  |  CausalAgent: {result.estimate:.2f} k$ "
    f"(95% interval {result.interval[0]:.2f} to {result.interval[1]:.2f}) -> {result.decision_label}"
)
