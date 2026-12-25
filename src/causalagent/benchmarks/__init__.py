"""Benchmark harness for graph-based causal effect estimation.

:class:`GraphBenchmark` implements the experimental protocol on the bnlearn
linear-Gaussian networks: query selection, data generation, simulated imperfect
proposals, the seven-graph pool (five proposals, their majority graph and a
PC estimate) and ground-truth total effects.  Any method with the signature
``method(instance, T, Y) -> (estimate, std_error, decision)`` can be evaluated
and summarised with :func:`summarize`.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field

import numpy as np

from ..datasets import LinearGaussianNetwork, load_lgbn
from ..graphs import ancestors, parents
from ..lsem import population_cov, sample_lsem, total_effects
from ..proposers.base import majority_graph
from ..proposers.discovery import dag_extension, run_pc
from ..proposers.noisy import perturb_graph
from ..stats import Data

__all__ = ["select_queries", "BenchmarkInstance", "GraphBenchmark", "summarize", "standard_methods"]


def select_queries(
    B: np.ndarray,
    sd: np.ndarray,
    Q: int,
    seed: int = 12345,
    min_std_effect: float = 0.1,
    min_conf: float = 0.2,
):
    """Queries ``(T, Y)`` with a non-trivial, confounded total effect.

    ``T`` must be an ancestor of ``Y`` with at least one parent, the standardised
    effect must be at least ``min_std_effect`` and the unadjusted regression must
    be biased by at least ``min_conf`` (relative).  At most ``Q`` queries are
    drawn with a fixed seed.
    """
    A = (B != 0).astype(int)
    p = B.shape[0]
    TE = total_effects(B)
    Sig = population_cov(B, sd)
    s = np.sqrt(np.diag(Sig))
    qs = []
    for T in range(p):
        for Y in range(p):
            if T == Y:
                continue
            tau = TE[T, Y]
            if abs(tau) * s[T] / s[Y] < min_std_effect:
                continue
            if T not in ancestors(A, [Y]):
                continue
            naive = Sig[T, Y] / Sig[T, T]
            if abs(naive - tau) / abs(tau) < min_conf:
                continue
            if len(parents(A, T)) == 0:
                continue
            qs.append((T, Y))
    rng = np.random.default_rng(seed)
    if len(qs) > Q:
        idx = rng.choice(len(qs), Q, replace=False)
        qs = [qs[i] for i in sorted(idx)]
    return qs, TE, s


@dataclass
class BenchmarkInstance:
    """One replication: data, ground truth, queries and the proposal pool."""

    network: str
    seed: int
    X: np.ndarray
    variables: list[str]
    true_graph: np.ndarray
    total_effects: np.ndarray
    queries: list[tuple[int, int]]
    proposals: list[np.ndarray]
    pool: list[np.ndarray]
    cpdag: tuple[np.ndarray, np.ndarray] | None = None
    cache: dict = field(default_factory=dict)

    @property
    def data(self) -> Data:
        if "D" not in self.cache:
            self.cache["D"] = Data(self.X)
        return self.cache["D"]


class GraphBenchmark:
    """Graph benchmark on a linear-Gaussian network.

    Parameters mirror the experimental protocol: ``n`` samples, proposal error
    rate ``rho``, ``K`` proposals, ``n_queries`` queries per network, error
    distribution ``noise`` and the fraction ``hide_frac`` of latent variables.
    """

    def __init__(
        self,
        network: str | LinearGaussianNetwork,
        n: int = 2000,
        rho: float = 0.3,
        K: int = 5,
        n_queries: int = 10,
        noise: str = "gauss",
        hide_frac: float = 0.0,
        pc_alpha: float = 0.01,
        with_pc: bool = True,
    ):
        self.net = network if isinstance(network, LinearGaussianNetwork) else load_lgbn(network)
        self.n, self.rho, self.K, self.Q = n, rho, K, n_queries
        self.noise, self.hide_frac = noise, hide_frac
        self.pc_alpha, self.with_pc = pc_alpha, with_pc

    def instance(self, seed: int) -> BenchmarkInstance:
        B, sd = self.net.B, self.net.sd
        Atrue = (B != 0).astype(int)
        queries, TE, _ = select_queries(B, sd, self.Q)
        rng = np.random.default_rng(1000 + seed)
        X = sample_lsem(B, sd, self.n, rng, noise=self.noise)
        p_all = B.shape[0]
        variables = list(self.net.variables)
        cands = [perturb_graph(Atrue, self.rho, rng) for _ in range(self.K)]
        if self.hide_frac > 0:
            qn = {a for q in queries for a in q}
            pool_h = [v for v in range(p_all) if v not in qn]
            H = set(rng.choice(pool_h, int(round(self.hide_frac * p_all)), replace=False).tolist())
            obs = [v for v in range(p_all) if v not in H]
            mp = {v: i for i, v in enumerate(obs)}
            X = X[:, obs]
            Atrue = Atrue[np.ix_(obs, obs)]
            cands = [c[np.ix_(obs, obs)] for c in cands]
            TE = TE[np.ix_(obs, obs)]
            variables = [variables[v] for v in obs]
            queries = [(mp[a], mp[b]) for a, b in queries]
        cpdag = None
        pool = cands + [majority_graph(cands)]
        if self.with_pc:
            cpdag = run_pc(X, self.pc_alpha)
            pool.append(dag_extension(*cpdag))
        return BenchmarkInstance(self.net.name, seed, X, variables, Atrue, TE, queries, cands, pool, cpdag)

    def evaluate(self, methods: Mapping[str, Callable], seeds: Iterable[int] = range(5)):
        """Run ``methods`` on every query of every seed; returns a pandas DataFrame."""
        import pandas as pd

        rows = []
        for seed in seeds:
            inst = self.instance(seed)
            for T, Y in inst.queries:
                tau = inst.total_effects[T, Y]
                for name, fn in methods.items():
                    t0 = time.time()
                    est, se, dec = fn(inst, T, Y)
                    rows.append(
                        dict(
                            network=self.net.name,
                            seed=seed,
                            T=T,
                            Y=Y,
                            tau=tau,
                            method=name,
                            est=est,
                            se=se,
                            dec=dec,
                            runtime=time.time() - t0,
                        )
                    )
        return pd.DataFrame(rows)


def summarize(df, cap: float = 2.0):
    """Accuracy and decision-reliability metrics per method."""
    import pandas as pd

    out = {}
    for m, g in df.groupby("method"):
        rae = np.abs(g.est - g.tau) / np.abs(g.tau)
        dec = g.dec.to_numpy()
        truth = np.sign(g.tau.to_numpy())
        decided = dec != 0
        wrong = decided & (dec != truth)
        se = g.se.to_numpy(dtype=float)
        fin = np.isfinite(se)
        cover = (g.tau.to_numpy() >= g.est.to_numpy() - 1.96 * se) & (
            g.tau.to_numpy() <= g.est.to_numpy() + 1.96 * se
        )
        out[m] = dict(
            mRAE=float(np.mean(np.minimum(rae, cap))),
            medRAE=float(np.median(rae)),
            success=float(np.mean(rae < 0.25)),
            sign=float(np.mean(np.sign(g.est) == np.sign(g.tau))),
            coverage=float(decided.mean()),
            harm=float(wrong.mean()),
            selective_risk=float(wrong.sum() / decided.sum()) if decided.sum() else float("nan"),
            interval_coverage=float(cover[fin].mean()) if fin.any() else float("nan"),
            n=int(len(g)),
        )
    return pd.DataFrame(out).T.sort_values("mRAE")


def standard_methods(alpha: float = 0.05) -> dict[str, Callable]:
    """CausalAgent and the main baselines as benchmark methods."""
    from ..agents.graph import GraphEngine
    from ..baselines.selection import oset_estimate

    def _dec(est, se):
        # baselines decide with their nominal 95% interval (sign only if no s.e. is available)
        if np.isfinite(se) and se > 0:
            return int(np.sign(est)) if abs(est) > 1.96 * se else 0
        return int(np.sign(est))

    def causalagent(inst, T, Y):
        eng = GraphEngine(inst.data, alpha_lmc=alpha, alpha_ict=alpha, prior_graphs=inst.proposals)
        out = eng.run(inst.pool, T, Y)
        return out["tau"], out["se_agg"], out["decision"]

    def direct(inst, T, Y):
        est, se = oset_estimate(inst.data, inst.proposals[0], T, Y)
        return est, se, _dec(est, se)

    def self_consistency(inst, T, Y):
        est, se = oset_estimate(inst.data, majority_graph(inst.proposals), T, Y)
        return est, se, _dec(est, se)

    def oracle_true(inst, T, Y):
        est, se = oset_estimate(inst.data, inst.true_graph, T, Y)
        return est, se, _dec(est, se)

    return {
        "CausalAgent": causalagent,
        "Direct": direct,
        "Self-Consistency": self_consistency,
        "Oracle-True": oracle_true,
    }
