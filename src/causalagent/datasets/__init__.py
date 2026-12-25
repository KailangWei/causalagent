"""Loaders for public benchmark data.

Nothing is redistributed with the package: every loader downloads from the
original source on first use and caches the result under
``$CAUSALAGENT_DATA`` (default ``~/.causalagent_data``).

* :func:`load_lgbn` -- linear-Gaussian Bayesian networks from the bnlearn
  repository (ecoli70, magic-niab, magic-irri, arth150), built through pgmpy;
* :func:`load_ihdp` -- the IHDP semi-synthetic replications (Hill 2011) as
  distributed with the Dragonnet code (Shi, Blei and Veitch 2019);
* :func:`load_lalonde` -- the LaLonde/Dehejia-Wahba NSW treated units with the
  CPS or PSID comparison groups and the experimental benchmark.
"""

from __future__ import annotations

import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..lsem import population_cov, sample_lsem, total_effects

__all__ = [
    "data_home",
    "LGBN_NETWORKS",
    "LinearGaussianNetwork",
    "load_lgbn",
    "IHDPReplication",
    "load_ihdp",
    "load_lalonde",
    "LALONDE_COVARIATES",
]

LGBN_NETWORKS = ("ecoli70", "magic-niab", "magic-irri", "arth150")
IHDP_URL = "https://raw.githubusercontent.com/claudiashi57/dragonnet/master/dat/ihdp/csv/ihdp_npci_{i}.csv"
PSID_URL = "https://raw.githubusercontent.com/kosukeimai/MatchIt/master/data/lalonde.tab"
LALONDE_COVARIATES = [
    "age",
    "educ",
    "black",
    "hisp",
    "married",
    "nodegree",
    "re74",
    "re75",
    "u74",
    "u75",
    "age2",
    "educ2",
    "re74sq",
    "re75sq",
]


def data_home(path: str | os.PathLike | None = None) -> Path:
    """Cache directory (created if needed)."""
    p = Path(path or os.environ.get("CAUSALAGENT_DATA", Path.home() / ".causalagent_data"))
    p.mkdir(parents=True, exist_ok=True)
    return p


def _download(url: str, dest: Path, timeout: float = 60.0) -> Path:
    if not dest.exists():
        tmp = dest.with_suffix(dest.suffix + ".part")
        req = urllib.request.Request(url, headers={"User-Agent": "causalagent-datasets"})
        with urllib.request.urlopen(req, timeout=timeout) as r, open(tmp, "wb") as f:
            f.write(r.read())
        if tmp.stat().st_size < 100:
            tmp.unlink()
            raise OSError(f"download from {url} returned an empty file")
        tmp.replace(dest)
    return dest


# ----------------------------------------------------------------------------- LGBN
@dataclass
class LinearGaussianNetwork:
    """A linear-Gaussian SEM: ``X_j = mu_j + sum_i B[i, j] X_i + sd_j * eps_j``."""

    name: str
    variables: list[str]
    B: np.ndarray
    sd: np.ndarray
    mu: np.ndarray

    @property
    def adjacency(self) -> np.ndarray:
        return (self.B != 0).astype(int)

    def total_effects(self) -> np.ndarray:
        return total_effects(self.B)

    def covariance(self) -> np.ndarray:
        return population_cov(self.B, self.sd)

    def sample(
        self, n: int, rng: np.random.Generator | int | None = None, noise: str = "gauss"
    ) -> np.ndarray:
        """Centred samples (the intercepts do not affect any effect or test)."""
        rng = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
        return sample_lsem(self.B, self.sd, n, rng, noise=noise)


def _build_lgbn_with_pgmpy(name: str):
    try:
        from pgmpy.utils import get_example_model
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError(
            "building the bnlearn networks requires pgmpy: pip install 'causalagent[datasets]'"
        ) from exc
    m = get_example_model(name)
    nodes = sorted(m.nodes())
    idx = {v: i for i, v in enumerate(nodes)}
    p = len(nodes)
    B, sd, mu = np.zeros((p, p)), np.zeros(p), np.zeros(p)
    for c in m.get_cpds():
        j = idx[c.variable]
        beta = np.asarray(c.beta, float)
        mu[j] = beta[0]
        for k, e in enumerate(list(c.evidence)):
            B[idx[e], j] = beta[k + 1]
        sd[j] = float(c.std)
    return B, sd, mu, nodes


def load_lgbn(name: str, data_home_path: str | os.PathLike | None = None) -> LinearGaussianNetwork:
    """Load one of :data:`LGBN_NETWORKS` (cached as ``lgbn_<name>.npz``)."""
    if name not in LGBN_NETWORKS:
        raise ValueError(f"unknown network {name!r}; choose from {LGBN_NETWORKS}")
    f = data_home(data_home_path) / f"lgbn_{name}.npz"
    if not f.exists():
        B, sd, mu, nodes = _build_lgbn_with_pgmpy(name)
        np.savez(f, B=B, sd=sd, mu=mu, nodes=np.array(nodes))
    z = np.load(f)
    return LinearGaussianNetwork(name, [str(v) for v in z["nodes"]], z["B"], z["sd"], z["mu"])


# ----------------------------------------------------------------------------- IHDP
@dataclass
class IHDPReplication:
    X: np.ndarray
    t: np.ndarray
    y: np.ndarray
    mu0: np.ndarray
    mu1: np.ndarray

    @property
    def ate(self) -> float:
        """Sample average treatment effect (the benchmark target)."""
        return float(np.mean(self.mu1 - self.mu0))

    def to_frame(self):
        import pandas as pd

        df = pd.DataFrame(self.X, columns=[f"x{j + 1}" for j in range(self.X.shape[1])])
        df.insert(0, "y", self.y)
        df.insert(0, "t", self.t)
        return df


def load_ihdp(replication: int, data_home_path: str | os.PathLike | None = None) -> IHDPReplication:
    """IHDP replication ``1..100`` (columns: t, y_factual, y_cfactual, mu0, mu1, x1..x25)."""
    if not 1 <= replication <= 100:
        raise ValueError("replication must be in 1..100")
    d = data_home(data_home_path) / "ihdp"
    d.mkdir(exist_ok=True)
    f = _download(IHDP_URL.format(i=replication), d / f"ihdp_npci_{replication}.csv")
    import pandas as pd

    a = pd.read_csv(f, header=None).values  # same parser as the experiment scripts
    return IHDPReplication(X=a[:, 5:], t=a[:, 0], y=a[:, 1], mu0=a[:, 3], mu1=a[:, 4])


# ----------------------------------------------------------------------------- LaLonde
def load_lalonde(sample: str = "CPS", data_home_path: str | os.PathLike | None = None):
    """NSW treated units with the ``'CPS'`` or ``'PSID'`` comparison group (or ``'NSW'``).

    Returns ``(df, benchmark_att)``: a DataFrame with ``treat``, ``re78`` and the
    covariates :data:`LALONDE_COVARIATES` (earnings in thousands of US dollars),
    and the experimental difference in means of the NSW trial.
    """
    import pandas as pd

    try:
        from causaldata import cps_mixtape, nsw_mixtape
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError("load_lalonde requires causaldata: pip install 'causalagent[datasets]'") from exc
    nsw = nsw_mixtape.load_pandas().data
    exp_att = nsw[nsw.treat == 1].re78.mean() - nsw[nsw.treat == 0].re78.mean()
    tr = nsw[nsw.treat == 1].rename(columns={"marr": "married"})
    if sample == "CPS":
        co = cps_mixtape.load_pandas().data.rename(columns={"marr": "married"})
        df = pd.concat([tr, co], ignore_index=True)
    elif sample == "PSID":
        f = _download(PSID_URL, data_home(data_home_path) / "lalonde_psid.tab")
        raw = pd.read_csv(f, sep=r"\s+")
        raw["black"] = (raw.race == "black").astype(int)
        raw["hisp"] = (raw.race == "hispan").astype(int)
        df = raw.copy()
    elif sample == "NSW":
        df = nsw.rename(columns={"marr": "married"})
    else:
        raise ValueError("sample must be 'CPS', 'PSID' or 'NSW'")
    df = df.copy()
    for c in ["re74", "re75", "re78"]:
        df[c] = df[c] / 1000.0
    df["u74"] = (df.re74 == 0).astype(float)
    df["u75"] = (df.re75 == 0).astype(float)
    df["age2"] = df.age**2
    df["educ2"] = df.educ**2
    df["re74sq"] = df.re74**2
    df["re75sq"] = df.re75**2
    df["treat"] = df["treat"].astype(float)
    return df[["treat", "re78"] + LALONDE_COVARIATES].reset_index(drop=True), float(exp_att / 1000.0)
