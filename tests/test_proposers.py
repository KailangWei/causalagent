import numpy as np
import pytest

from causalagent import CausalAgent, EnsembleProposer, LLMGraphProposer, NoisyExpertProposer, StaticProposer
from causalagent.graphs import is_acyclic, to_adjacency
from causalagent.proposers import PCProposer, edges_to_dag, majority_graph, parse_llm_edges, perturb_graph
from conftest import TRUE_EDGES, TRUE_EFFECT, requires_causallearn

V = ["Z", "W", "T", "M", "Y"]


def test_parse_llm_edges_formats():
    text = "Sure! Here are the edges:\n1. z -> T\n- `T` → m\n* M -> Y.\nUnknown -> Y"
    edges, unknown = parse_llm_edges(text, V)
    assert edges == [("Z", "T"), ("T", "M"), ("M", "Y")]
    assert unknown == ["Unknown"]
    js = 'Result: {"edges": [["Z", "Y"], {"cause": "W", "effect": "Y"}]}'
    assert parse_llm_edges(js, V)[0] == [("Z", "Y"), ("W", "Y")]
    assert parse_llm_edges('[["T", "M"]]', V)[0] == [("T", "M")]


def test_edges_to_dag_drops_cycles():
    A, dropped = edges_to_dag([("Z", "T"), ("T", "M"), ("M", "Z"), ("M", "T")], V)
    assert is_acyclic(A) and set(dropped) == {("M", "Z"), ("M", "T")}


def test_llm_proposer_with_fake_model(df):
    responses = [TRUE_EDGES, "T -> Y\nZ -> T", "Z -> T\nT -> M\nM -> Y\nW -> Y\nZ -> Y"]
    prompts = []

    def fake_llm(prompt, k):
        prompts.append(prompt)
        return responses[k % len(responses)]

    prop = LLMGraphProposer(fake_llm, descriptions={"T": "treatment"}, n_samples=3, domain="testing")
    graphs = prop.propose(V)
    assert len(graphs) == 3 and all(is_acyclic(g) for g in graphs)
    assert "- T: treatment" in prompts[0] and "expert in testing" in prompts[0]
    assert prop.diagnostics_[1]["n_edges"] == 2
    res = CausalAgent().run(df, prop, "T", "Y")
    assert res.estimate == pytest.approx(TRUE_EFFECT, abs=0.05)


def test_llm_proposer_single_argument_callable():
    prop = LLMGraphProposer(lambda prompt: "Z -> T", n_samples=2)
    assert [g.sum() for g in prop.propose(V)] == [1, 1]


def test_noisy_expert_proposer_is_reproducible():
    A = to_adjacency(TRUE_EDGES, V)
    g1 = NoisyExpertProposer(A, rho=0.5, n_proposals=4, seed=7).propose(V)
    g2 = NoisyExpertProposer(TRUE_EDGES, rho=0.5, n_proposals=4, seed=7).propose(V)
    assert all(np.array_equal(a, b) for a, b in zip(g1, g2))
    assert all(is_acyclic(g) for g in g1)
    assert np.array_equal(perturb_graph(A, 0.0, np.random.default_rng(0)), A)


def test_majority_and_ensemble():
    A = to_adjacency(TRUE_EDGES, V)
    B = to_adjacency("Z -> T\nT -> M", V)
    maj = majority_graph([A, A, B])
    assert np.array_equal(maj, A)
    ens = EnsembleProposer(StaticProposer([A, A, B]), StaticProposer(["T -> Y"]), majority_of=[0])
    out = ens.propose(V)
    assert len(out) == 5 and np.array_equal(out[3], A) and out[4].sum() == 1
    assert ens.names_ == ["graph-1", "graph-2", "graph-3", "majority", "graph-1"]


@requires_causallearn
def test_pc_proposer(df):
    prop = PCProposer(alpha=0.01)
    (G,) = prop.propose(V, df[V].to_numpy())
    assert is_acyclic(G) and prop.cpdag_ is not None
    with pytest.raises(ValueError):
        prop.propose(V, None)
