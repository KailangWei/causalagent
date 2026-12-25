import numpy as np
import pandas as pd
import pytest

from causalagent import AdjustmentPlan, TabularCausalAgent
from causalagent.estimators import ATE_ESTIMATORS, ATT_ESTIMATORS, propensity, se_of


def simulate(n=3000, seed=0, effect=1.0):
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)  # strong confounder
    x2 = rng.normal(size=n)  # weak confounder
    x3 = rng.normal(size=n)  # outcome-only covariate
    lag = 0.8 * x1 + rng.normal(size=n)  # pre-treatment outcome (negative control)
    p = 1 / (1 + np.exp(-(0.9 * x1 + 0.3 * x2)))
    t = (rng.random(n) < p).astype(float)
    y = effect * t + 1.5 * x1 + 0.3 * x2 + 0.8 * x3 + rng.normal(size=n)
    return pd.DataFrame(dict(t=t, y=y, x1=x1, x2=x2, x3=x3, lag=lag))


@pytest.fixture
def data():
    return simulate()


def test_ate_estimators_recover_effect(data):
    X = data[["x1", "x2", "x3"]].to_numpy()
    t, y = data.t.to_numpy(), data.y.to_numpy()
    for name, est in ATE_ESTIMATORS.items():
        tau, IF = est(X, t, y)
        assert tau == pytest.approx(1.0, abs=0.2), name
        assert se_of(IF) > 0 and abs(IF.mean()) < 0.05
    for name, est in ATT_ESTIMATORS.items():
        tau, IF = est(X, t, y)
        assert tau == pytest.approx(1.0, abs=0.25), name
    e = propensity(X, t)
    assert e.min() >= 0.01 and e.max() <= 0.99


def test_omitted_confounder_is_detected_and_repaired(data):
    plans = [
        AdjustmentPlan(["x2", "x3"], "OLS", "omits x1"),
        AdjustmentPlan(["x1", "x2", "x3"], "AIPW", "full"),
    ]
    res = TabularCausalAgent("ATE").run(data, "t", "y", plans)
    bad = res.plans[0]
    assert not bad.initially_passed and bad.passed
    assert "x1" in bad.adjustment_set and any(e.kind == "augment" for e in bad.edits)
    assert res.estimate == pytest.approx(1.0, abs=0.15)
    assert res.decision == 1


def test_without_repair_biased_plan_is_excluded(data):
    plans = [AdjustmentPlan(["x2"], "OLS"), AdjustmentPlan(["x1", "x2", "x3"], "AIPW")]
    res = TabularCausalAgent("ATE", repair=False).run(data, "t", "y", plans)
    assert [p.passed for p in res.plans] == [False, True]
    assert res.estimate == pytest.approx(res.plans[1].estimate)


def test_negative_control_and_att(data):
    plans = [AdjustmentPlan(["x2", "x3", "lag"], "Reg"), AdjustmentPlan(["x1", "x2", "x3", "lag"], "AIPW")]
    res = TabularCausalAgent("ATT").run(
        data,
        "t",
        "y",
        plans,
        reference_covariates=["x1", "x2", "x3", "lag"],
        negative_controls={"lag": ["lag"]},
    )
    first = res.plans[0]
    # x1 omitted: the pre-treatment variable 'responds' to t, so the design is falsified ...
    assert first.initial_checks["L2:negative-control"] < 1e-3
    # ... and repaired by adding x1, after which the negative control passes
    assert "x1" in first.adjustment_set and first.checks["L2:negative-control"] > 0.05
    assert res.verified and res.estimate == pytest.approx(1.0, abs=0.2)


def test_dict_plans_and_validation(data):
    res = TabularCausalAgent().run(data, "t", "y", [{"covariates": ["x1", "x2", "x3"]}])
    assert res.verified
    with pytest.raises(ValueError):
        TabularCausalAgent().run(data, "t", "y", [AdjustmentPlan(["x1"], "Reg")])  # ATT-only estimator
    with pytest.raises(ValueError):
        TabularCausalAgent().run(data, "y", "t", [AdjustmentPlan(["x1"])])  # non-binary treatment
    with pytest.raises(ValueError):
        TabularCausalAgent().run(data, "t", "y", [AdjustmentPlan(["x1", "x9"])], reference_covariates=["x1"])
    with pytest.raises(ValueError):
        TabularCausalAgent("ATC").run(data, "t", "y", [AdjustmentPlan(["x1"])])
