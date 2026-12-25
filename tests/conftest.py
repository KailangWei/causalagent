import importlib.util

import numpy as np
import pandas as pd
import pytest

# Ground truth used across tests:  Z -> T, Z -> Y, T -> M, M -> Y, W -> Y
TRUE_EDGES = "Z -> T\nZ -> Y\nT -> M\nM -> Y\nW -> Y"
TRUE_EFFECT = 0.7 * 0.5  # T -> M -> Y


def simulate(n=3000, seed=0, laplace=False):
    rng = np.random.default_rng(seed)
    e = (lambda: rng.laplace(size=n) / np.sqrt(2)) if laplace else (lambda: rng.normal(size=n))
    Z = e()
    W = e()
    T = 0.8 * Z + e()
    M = 0.7 * T + e()
    Y = 0.5 * M + 0.6 * Z + 0.4 * W + e()
    return pd.DataFrame(dict(Z=Z, W=W, T=T, M=M, Y=Y))


@pytest.fixture
def df():
    return simulate()


@pytest.fixture
def variables():
    return ["Z", "W", "T", "M", "Y"]


def has(module):
    return importlib.util.find_spec(module) is not None


requires_causallearn = pytest.mark.skipif(not has("causallearn"), reason="causal-learn not installed")
requires_networkx = pytest.mark.skipif(not has("networkx"), reason="networkx not installed")
