import json

import numpy as np
import pytest

from causalagent import (
    CausalAgent,
    CheckResult,
    Data,
    GraphEngine,
    StaticProposer,
    forbidden_edge_check,
    to_adjacency,
)
from causalagent.consensus import selective_decision, verified_consensus
from conftest import TRUE_EDGES, TRUE_EFFECT, simulate

WRONG_1 = "T -> Y\nZ -> T\nW -> Y"  # mediator missing, Z -> Y missing
WRONG_2 = "Z -> T\nT -> M\nM -> Y\nW -> Y"  # confounding edge Z -> Y missing
CANDS = [TRUE_EDGES, WRONG_1, WRONG_2]


def test_recovers_effect_and_repairs(df):
    res = CausalAgent().run(df, CANDS, "T", "Y")
    assert res.verified and res.n_verified >= 2
    assert res.estimate == pytest.approx(TRUE_EFFECT, abs=0.05)
    lo, hi = res.interval
    assert lo < TRUE_EFFECT < hi
    assert res.decision == 1 and res.decision_label == "act"
    repaired = [p for p in res.plans if p.repaired]
    assert repaired, "the wrong candidates should be repaired"
    assert any(e.source == "Z" and e.target == "Y" for p in repaired for e in p.edits)
    assert res.plans[0].initially_passed and res.plans[0].adjustment_set == ["Z", "W"]
    assert res.plans[2].initial_checks["L1:local-Markov"] < 1e-6  # rejected before repair


def test_wrong_only_candidates_are_rejected_without_repair(df):
    res = CausalAgent(repair=False).run(df, [WRONG_1, WRONG_2], "T", "Y")
    assert not res.verified and res.decision == 0
    assert not np.isfinite(res.std_error)
    assert "no verified plan" in res.summary()


def test_threshold_and_selective_decision(df):
    res = CausalAgent().run(df, CANDS, "T", "Y", threshold=1.0)
    assert res.decision == -1  # effect clearly below the threshold
    res = CausalAgent().run(df, CANDS, "T", "Y", threshold=res.estimate)
    assert res.decision == 0  # interval contains the threshold


def test_facade_matches_engine(df):
    V = list(df.columns)
    mats = [to_adjacency(c, V) for c in CANDS]
    T, Y = V.index("T"), V.index("Y")
    out = GraphEngine(Data(df.to_numpy()), prior_graphs=mats).run(mats, T, Y)
    res = CausalAgent().run(df, CANDS, "T", "Y")
    assert res.estimate == out["tau"] and res.std_error == out["se_agg"]
    assert res.decision == out["decision"]


def test_accepts_arrays_networkx_and_proposers(df):
    X = df.to_numpy()
    V = list(df.columns)
    mats = [to_adjacency(c, V) for c in CANDS]
    r1 = CausalAgent().run(X, mats, "T", "Y", variables=V)
    r2 = CausalAgent().run(df, StaticProposer(CANDS), "T", "Y")
    assert r1.estimate == pytest.approx(r2.estimate)


@pytest.mark.parametrize(
    "kw",
    [
        dict(structural=False),
        dict(identification=False),
        dict(use_prior=False),
        dict(verifier_mode="global"),
        dict(aggregate="mean"),
        dict(aggregate="top1"),
    ],
)
def test_ablation_switches_run(df, kw):
    res = CausalAgent(**kw).run(df, CANDS, "T", "Y")
    assert np.isfinite(res.estimate)


def test_custom_checks(df):
    # background knowledge: the mediator must not cause the treatment
    res = CausalAgent(checks=[forbidden_edge_check("Z", "T")]).run(df, CANDS, "T", "Y")
    assert all("forbid Z->T" in p.checks for p in res.plans)
    assert not any(p.passed for p in res.plans)  # every candidate contains Z -> T

    def always_ok(ctx):
        return CheckResult("always-ok", 1.0)

    res = CausalAgent(checks=[always_ok]).run(df, CANDS, "T", "Y")
    assert res.verified


def test_global_mode_handles_disconnected_confounder():
    df = simulate(n=3000, seed=3)
    disconnected = "T -> M\nM -> Y"  # Z and W not connected at all
    res = CausalAgent(verifier_mode="global").run(df, [disconnected], "T", "Y")
    assert res.estimate == pytest.approx(TRUE_EFFECT, abs=0.06)


def test_result_serialisation(df):
    res = CausalAgent().run(df, CANDS, "T", "Y", candidate_names=["truth", "w1", "w2"])
    d = json.loads(res.to_json())
    assert d["decision_label"] == "act" and len(d["plans"]) == 3
    assert d["plans"][0]["name"] == "truth"
    assert "estimate" in res.summary()


def test_input_validation(df):
    with pytest.raises(ValueError):
        CausalAgent().run(df, [], "T", "Y")
    with pytest.raises(ValueError):
        CausalAgent().run(np.zeros(5), CANDS, "T", "Y")


def test_consensus_helpers():
    tau, se, se_agg = verified_consensus([1.0, 1.2, 3.0], [0.1, 0.1, 0.1])
    assert tau == 1.2 and se == pytest.approx(0.1)
    assert se_agg == pytest.approx(np.sqrt(0.01 + (1.4826 * 0.2) ** 2))
    assert verified_consensus([1.0, 2.0], [0.1, 0.1], "top1", scores=[0, 1])[0] == 2.0
    assert verified_consensus([1.0, 2.0], [0.1, 0.1], "mean")[0] == 1.5
    with pytest.raises(ValueError):
        verified_consensus([1.0], [0.1], "mode")
    with pytest.raises(ValueError):
        verified_consensus([1.0], [0.1], "top1")
    assert selective_decision(1.0, 0.1) == 1
    assert selective_decision(-1.0, 0.1) == -1
    assert selective_decision(0.1, 0.1) == 0
    assert selective_decision(1.0, np.inf) == 0
    assert selective_decision(1.0, 0.1, verified=False) == 0
