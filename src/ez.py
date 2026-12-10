"""Epstein-Zin (CRRA-CES) benchmark in the Black-Scholes market, closed form of Section 4.1 and Online Appendix OA.

Public signatures
-----------------
ez_nu(alpha, rho, r, lam, sigma, delta) -> float
ez_annuity(t, alpha, rho, r, lam, sigma, delta, T) -> ndarray     a(t) = 1/nu + (1 - 1/nu) exp(nu (t - T))
"""

from __future__ import annotations

import numpy as np


def ez_nu(alpha: float, rho: float, r: float, lam: float, sigma: float, delta: float) -> float:
    """nu = delta/(1-rho) + (1 - 1/(1-rho)) (r + lam^2/(2 alpha sigma^2)) (Section 4.1)."""
    return delta / (1.0 - rho) + (1.0 - 1.0 / (1.0 - rho)) * (r + lam**2 / (2 * alpha * sigma**2))


def ez_annuity(t: np.ndarray | float, alpha: float, rho: float, r: float, lam: float, sigma: float,
               delta: float, T: float) -> np.ndarray:
    """EZ annuity factor a(t) = 1/nu + (1 - 1/nu) e^{nu (t-T)}, the solution of a' = nu a - 1, a(T) = 1."""
    nu = ez_nu(alpha, rho, r, lam, sigma, delta)
    t = np.asarray(t, dtype=float)
    return 1.0 / nu + (1.0 - 1.0 / nu) * np.exp(nu * (t - T))
