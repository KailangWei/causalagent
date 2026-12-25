"""Reproduce the stored reference results exactly (requires causal-learn and the ecoli70 network).

The network is built with pgmpy on first use (``pip install causalagent[datasets]``) or
read from the cache ``$CAUSALAGENT_DATA``.  The test is skipped when neither is available.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from conftest import has

REF = Path(__file__).resolve().parents[1] / "experiments" / "reference_results" / "exp1_main.csv"


def _network_available():
    from causalagent.datasets import data_home

    return has("pgmpy") or (data_home() / "lgbn_ecoli70.npz").exists()


pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not has("causallearn"), reason="causal-learn not installed"),
    pytest.mark.skipif(not REF.exists(), reason="reference results not found"),
]


@pytest.mark.skipif(not _network_available(), reason="ecoli70 network not available")
def test_ecoli70_seed0_matches_reference_results():
    from causalagent.benchmarks import GraphBenchmark, standard_methods

    ref = pd.read_csv(REF)
    ref = ref[(ref.net == "ecoli70") & (ref.seed == 0)]
    df = GraphBenchmark("ecoli70").evaluate(standard_methods(), seeds=[0])
    for method in ["CausalAgent", "Direct", "Self-Consistency", "Oracle-True"]:
        a = ref[ref.method == method].sort_values(["T", "Y"])
        b = df[df.method == method].sort_values(["T", "Y"])
        assert len(a) == len(b) == 10
        np.testing.assert_allclose(b.est.to_numpy(), a.est.to_numpy(), rtol=0, atol=1e-10)
        assert (b.dec.to_numpy() == a.dec.to_numpy()).all()
