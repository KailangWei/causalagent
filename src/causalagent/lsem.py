"""Linear structural equation models: sampling and ground-truth effects."""

from __future__ import annotations

import numpy as np

__all__ = ["total_effects", "sample_lsem", "population_cov"]


def total_effects(B: np.ndarray) -> np.ndarray:
    """Total-effect matrix ``(I - B)^{-1}`` of a linear SEM with weights ``B[i, j]`` for ``i -> j``.

    Entry ``[i, j]`` is the total causal effect of ``X_i`` on ``X_j``.
    """
    p = B.shape[0]
    return np.linalg.inv(np.eye(p) - B)


def sample_lsem(
    B: np.ndarray, sd: np.ndarray, n: int, rng: np.random.Generator, noise: str = "gauss"
) -> np.ndarray:
    """Draw ``n`` samples from ``X = B^T X + E`` with independent errors of scale ``sd``.

    ``noise`` is ``'gauss'``, ``'laplace'`` or ``'uniform'``; all three have unit
    variance before scaling by ``sd``.
    """
    p = B.shape[0]
    if noise == "gauss":
        E = rng.standard_normal((n, p))
    elif noise == "laplace":
        E = rng.laplace(size=(n, p)) / np.sqrt(2.0)
    elif noise == "uniform":
        E = rng.uniform(-np.sqrt(3), np.sqrt(3), size=(n, p))
    else:
        raise ValueError(f"unknown noise distribution: {noise!r}")
    E = E * sd[None, :]
    return E @ np.linalg.inv(np.eye(p) - B)


def population_cov(B: np.ndarray, sd: np.ndarray) -> np.ndarray:
    """Population covariance matrix of the linear SEM."""
    p = B.shape[0]
    M = np.linalg.inv(np.eye(p) - B)
    return M.T @ np.diag(sd**2) @ M
