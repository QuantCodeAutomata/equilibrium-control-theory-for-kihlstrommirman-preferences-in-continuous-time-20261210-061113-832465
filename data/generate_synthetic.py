"""Synthetic inputs for the Monte Carlo experiments: Gaussian shocks driving the Brownian motions."""

from __future__ import annotations

import numpy as np


def make_rng(seed: int) -> np.random.Generator:
    """Seeded random generator; the same seed gives the same shock sequence across experiments."""
    return np.random.default_rng(seed)


def normal_shocks(rng: np.random.Generator, n_paths: int, antithetic: bool = False) -> np.ndarray:
    """Standard normal shocks Z ~ N(0,1) for one time step; with antithetic=True the second half mirrors the first."""
    if n_paths <= 0:
        raise ValueError("n_paths must be positive")
    if not antithetic:
        return rng.standard_normal(n_paths)
    if n_paths % 2:
        raise ValueError("antithetic sampling needs an even number of paths")
    half = rng.standard_normal(n_paths // 2)
    return np.concatenate([half, -half])
