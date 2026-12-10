"""KM versus EZ consumption rules in the Black-Scholes market (Online Appendix OA).

Public signatures
-----------------
k1_const(alpha, rho, r, lam, sigma, delta) -> float                   K_1 = r + lam^2/(2 alpha sigma^2) - delta/rho
nu_from_k1(alpha, rho, r, lam, sigma, delta) -> float                 nu = -rho/(1-rho) K_1 (equals ez_nu)
power_exponents(alpha, rho, k_bar) -> ndarray                         p_k = (q-k)(1-rho), k = 0..k_bar, q = (1-alpha)/rho
representation_residuals(t, alpha, rho, r, lam, sigma, delta, T) -> ndarray (k_bar, len(t))
    residual of the k-th KM equation (k = 0..k_bar-1) evaluated at A^{(k)} = a_EZ^{p_k}
closed_form_residuals(t, alpha, rho, r, lam, sigma, delta, T) -> ndarray (k_bar, len(t))
    -k (q-k) rho^2 lam^2/(2 alpha^2 sigma^2) a_EZ^{p_k}
terminal_derivative_gap_closed_form(alpha, rho, lam, sigma) -> float
terminal_derivative_gap_from_odes(alpha, rho, r, lam, sigma, delta) -> float   d_t a_KM(T) - d_t a_EZ(T) from (4.11) at t = T
"""

from __future__ import annotations

import numpy as np

from src.ez import ez_annuity, ez_nu
from src.km_ode import k_bar_of, ode_coefficients


def k1_const(alpha: float, rho: float, r: float, lam: float, sigma: float, delta: float) -> float:
    """K_1 = r + lam^2/(2 alpha sigma^2) - delta/rho."""
    return r + lam**2 / (2 * alpha * sigma**2) - delta / rho


def nu_from_k1(alpha: float, rho: float, r: float, lam: float, sigma: float, delta: float) -> float:
    """nu = -rho/(1-rho) K_1, the rate in d_t a_EZ = nu a_EZ - 1."""
    return -rho / (1.0 - rho) * k1_const(alpha, rho, r, lam, sigma, delta)


def power_exponents(alpha: float, rho: float, k_bar: int) -> np.ndarray:
    """p_k = (q-k)(1-rho) with q = (1-alpha)/rho; p_{k_bar} = 0, i.e. A^{(k_bar)} = 1."""
    q = (1.0 - alpha) / rho
    return (q - np.arange(k_bar + 1)) * (1.0 - rho)


def representation_residuals(t: np.ndarray, alpha: float, rho: float, r: float, lam: float, sigma: float,
                             delta: float, T: float) -> np.ndarray:
    """Residual 0 = d_t A^k + b_k A^k + c_k R A^k + d_k R^rho A^{k+1} at A^k = a^{p_k}, R = 1/a, k = 0..k_bar-1.

    The time derivative is exact: d_t a^{p} = p a^{p-1} (nu a - 1).
    """
    kb = k_bar_of(alpha, rho)
    t = np.asarray(t, dtype=float)
    a = ez_annuity(t, alpha, rho, r, lam, sigma, delta, T)
    nu = ez_nu(alpha, rho, r, lam, sigma, delta)
    p = power_exponents(alpha, rho, kb)
    out = np.empty((kb, t.size))
    for k in range(kb):
        b, c, d = ode_coefficients(k, alpha, rho, r, lam, sigma, delta)
        dA = p[k] * a ** (p[k] - 1.0) * (nu * a - 1.0)
        out[k] = dA + b * a ** p[k] + c * a ** (p[k] - 1.0) + d * a ** (-rho) * a ** p[k + 1]
    return out


def closed_form_residuals(t: np.ndarray, alpha: float, rho: float, r: float, lam: float, sigma: float,
                          delta: float, T: float) -> np.ndarray:
    """-k (q-k) rho^2 lam^2/(2 alpha^2 sigma^2) a_EZ(t)^{p_k}, k = 0..k_bar-1 (Online Appendix OA)."""
    kb = k_bar_of(alpha, rho)
    a = ez_annuity(np.asarray(t, dtype=float), alpha, rho, r, lam, sigma, delta, T)
    p = power_exponents(alpha, rho, kb)
    q = (1.0 - alpha) / rho
    return np.array([-k * (q - k) * rho**2 * lam**2 / (2 * alpha**2 * sigma**2) * a ** p[k] for k in range(kb)])


def terminal_derivative_gap_closed_form(alpha: float, rho: float, lam: float, sigma: float) -> float:
    """-((1-alpha)/rho - 1) (rho^2/(1-rho)) lam^2/(2 alpha^2 sigma^2)."""
    return -((1.0 - alpha) / rho - 1.0) * rho**2 / (1.0 - rho) * lam**2 / (2 * alpha**2 * sigma**2)


def terminal_derivative_gap_from_odes(alpha: float, rho: float, r: float, lam: float, sigma: float,
                                      delta: float) -> float:
    """d_t a_KM(T) - d_t a_EZ(T), with all A^{(k)}(T) = 1 inserted in the ODEs of (4.11).

    d_t a_KM = (A'/A - A1'/A1)/(1-rho) at T; A' = -(b_0 + c_0 + d_0); A1' = -(b_1 + c_1 + d_1) when k_bar >= 2 and
    0 when k_bar = 1 (A^{(1)} == 1). d_t a_EZ(T) = nu - 1.
    """
    kb = k_bar_of(alpha, rho)
    b0, c0, d0 = ode_coefficients(0, alpha, rho, r, lam, sigma, delta)
    dA = -(b0 + c0 + d0)
    if kb >= 2:
        b1, c1, d1 = ode_coefficients(1, alpha, rho, r, lam, sigma, delta)
        dA1 = -(b1 + c1 + d1)
    else:
        dA1 = 0.0
    da_km = (dA - dA1) / (1.0 - rho)
    return da_km - (ez_nu(alpha, rho, r, lam, sigma, delta) - 1.0)
