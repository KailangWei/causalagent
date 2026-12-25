import numpy as np
import pandas as pd
import pytest

from causalagent import AdjustmentPlan, TabularCausalAgent
from causalagent.benchmarks import GraphBenchmark, select_queries, standard_methods, summarize
from causalagent.datasets import LinearGaussianNetwork, data_home, load_ihdp, load_lgbn


def toy_network():
    # chain with confounding: 0 -> 1 -> 2 -> 3, 0 -> 3, 4 -> 3, 4 -> 1
    B = np.zeros((5, 5))
    B[0, 1], B[1, 2], B[2, 3], B[0, 3], B[4, 3], B[4, 1] = 0.8, 0.9, 0.7, 0.6, 0.5, 0.7
    return LinearGaussianNetwork("toy", [f"v{i}" for i in range(5)], B, np.ones(5), np.zeros(5))


def test_query_selection():
    net = toy_network()
    qs, TE, s = select_queries(net.B, net.sd, Q=10)
    assert (1, 3) in qs and all(net.B[:, T].any() for T, _ in qs)
    assert TE[1, 3] == pytest.approx(0.9 * 0.7)


@pytest.mark.parametrize("hide", [0.0, 0.2])
def test_benchmark_harness_runs_offline(hide):
    bench = GraphBenchmark(toy_network(), n=1500, rho=0.3, K=3, hide_frac=hide, with_pc=False)
    inst = bench.instance(0)
    assert len(inst.pool) == 4 and inst.X.shape[1] == len(inst.variables)
    df = bench.evaluate(standard_methods(), seeds=[0, 1])
    summ = summarize(df)
    assert {"CausalAgent", "Direct", "Oracle-True"} <= set(summ.index)
    if hide == 0.0:  # with latent variables even the restricted true graph can be confounded
        assert summ.loc["Oracle-True", "mRAE"] < 0.2
    assert np.isfinite(summ.loc["CausalAgent", "mRAE"])


def test_network_sampling_and_cache(tmp_path, monkeypatch):
    net = toy_network()
    X = net.sample(500, rng=1)
    assert X.shape == (500, 5) and np.allclose(net.total_effects()[0, 3], 0.6 + 0.8 * 0.9 * 0.7)
    monkeypatch.setenv("CAUSALAGENT_DATA", str(tmp_path))
    assert data_home() == tmp_path
    np.savez(tmp_path / "lgbn_ecoli70.npz", B=net.B, sd=net.sd, mu=net.mu, nodes=np.array(net.variables))
    loaded = load_lgbn("ecoli70")
    assert loaded.variables == net.variables and np.array_equal(loaded.adjacency, net.adjacency)
    with pytest.raises(ValueError):
        load_lgbn("alarm")
    with pytest.raises(ValueError):
        load_ihdp(0)


@pytest.mark.network
def test_ihdp_download(tmp_path, monkeypatch):
    monkeypatch.setenv("CAUSALAGENT_DATA", str(tmp_path))
    try:
        r = load_ihdp(1)
    except OSError as exc:  # offline
        pytest.skip(f"no network: {exc}")
    assert r.X.shape == (747, 25) and r.to_frame().shape == (747, 27)
    assert r.ate == pytest.approx(4.016, abs=1e-3)


def test_att_trimming_repair():
    rng = np.random.default_rng(0)
    n = 4000
    x = rng.normal(size=n)
    t = (rng.random(n) < 1 / (1 + np.exp(-(3.0 * x - 3.0)))).astype(float)  # few, extreme treated units
    lag = x + 0.3 * rng.normal(size=n)
    y = 1.0 * t + x + rng.normal(size=n)
    df = pd.DataFrame(dict(t=t, y=y, x=x, lag=lag))
    res = TabularCausalAgent("ATT", overlap_tol=0.0).run(
        df, "t", "y", [AdjustmentPlan(["x"], "IPW")], negative_controls={"lag": ["lag"]}
    )
    plan = res.plans[0]
    assert "L3:overlap" in plan.checks
    if plan.edits:
        assert any(e.kind in ("trim", "switch-estimator") for e in plan.edits)
    assert np.isfinite(res.estimate)
