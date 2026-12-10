"""Equilibrium ODE system (4.11) for CRRA-CES Kihlstrom-Mirman preferences in a Black-Scholes market.

Public signatures
-----------------
k_bar_of(alpha, rho) -> int
prop47_constant(k, alpha, r, lam, sigma, delta) -> float                      # C_k of Proposition 4.7
solve_km_system(alpha, rho, r, lam, sigma, delta, T, method, rtol, atol) -> KMSolution
KMSolution.coefficients(t) -> ndarray (k_bar + 1, len(t))   rows A^{(0)}..A^{(k_bar)}, row k_bar == 1
KMSolution.kappa(t)   -> (A/A^{(1)})^{1/(rho-1)}   consumption-wealth ratio
KMSolution.annuity(t) -> (A/A^{(1)})^{1/(1-rho)}   annuity factor a_KM(t) = 1/kappa(t)
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp, OdeSolution


def k_bar_of(alpha: float, rho: float) -> int:
    """Return k_bar = (1-alpha)/rho, which must be a positive integer for the hierarchy to terminate (Remark 4.3)."""
    if rho == 0 or alpha == 1:
        raise ValueError("rho must be non-zero and alpha != 1")
    q = (1.0 - alpha) / rho
    k = int(round(q))
    if k < 1 or abs(q - k) > 1e-12:
        raise ValueError(f"k_bar=(1-alpha)/rho={q} is not a positive integer")
    return k


def prop47_constant(k: int, alpha: float, r: float, lam: float, sigma: float, delta: float) -> float:
    """C_k = r + lam^2/(2 alpha sigma^2) + delta + k lam^2/(2 alpha^2 sigma^2) (Proposition 4.7)."""
    return r + lam**2 / (2 * alpha * sigma**2) + delta + k * lam**2 / (2 * alpha**2 * sigma**2)


def ode_coefficients(k: int, alpha: float, rho: float, r: float, lam: float, sigma: float, delta: float) -> tuple[float, float, float]:
    """Coefficients (b_k, c_k, d_k) of the k-th equation of (4.11) written as
    0 = dA^k/dt + b_k A^k + c_k A^k (A/A1)^{1/(rho-1)} + d_k A^{k+1} (A/A1)^{rho/(rho-1)} (Appendix A.5)."""
    m = r + lam**2 / (2 * alpha * sigma**2) - delta / rho
    b = (1 - alpha - k * rho) * (m - k * rho * lam**2 / (2 * alpha**2 * sigma**2))
    c = -(1 - alpha - k * rho)
    d = (1 - alpha) / rho - k
    return b, c, d


class KMSolution:
    """Solution of the finite hierarchy, stored in reversed time s = T - t (initial value problem)."""

    def __init__(self, sol: OdeSolution, k_bar: int, T: float, rho: float, params: dict, success: bool) -> None:
        self._sol = sol
        self.k_bar = k_bar
        self.T = T
        self.rho = rho
        self.params = params
        self.success = success

    def coefficients(self, t: np.ndarray | float) -> np.ndarray:
        """Rows A^{(0)}(t), ..., A^{(k_bar)}(t) with A^{(k_bar)} == 1; shape (k_bar + 1, len(t))."""
        t = np.atleast_1d(np.asarray(t, dtype=float))
        if np.any(t < -1e-12) or np.any(t > self.T + 1e-12):
            raise ValueError("t outside [0, T]")
        s = np.clip(self.T - t, 0.0, self.T)
        y = self._sol(s)
        return np.vstack([y, np.ones((1, t.size))])

    def kappa(self, t: np.ndarray | float) -> np.ndarray:
        """Consumption-wealth ratio kappa(t) = (A/A^{(1)})^{1/(rho-1)} (equilibrium consumption c = kappa x)."""
        y = self.coefficients(t)
        return (y[0] / y[1]) ** (1.0 / (self.rho - 1.0))

    def annuity(self, t: np.ndarray | float) -> np.ndarray:
        """Annuity factor (A/A^{(1)})^{1/(1-rho)} = 1/kappa(t)."""
        y = self.coefficients(t)
        return (y[0] / y[1]) ** (1.0 / (1.0 - self.rho))


def solve_km_system(alpha: float, rho: float, r: float, lam: float, sigma: float, delta: float, T: float,
                    method: str = "DOP853", rtol: float = 1e-10, atol: float = 1e-10) -> KMSolution:
    """Solve (4.11) with closure A^{(k_bar)} = 1 as the time-reversed IVP s = T - t, y^{(k)}(0) = 1 (Appendix A.5, (A.30)).

    d y^{(k)}/ds = b_k y^k + c_k y^k Rg + d_k y^{k+1} Rg^rho,   Rg = (y^0/y^1)^{1/(rho-1)},  k = 0..k_bar-1.
    For rho = -1 this is the system of Proposition 4.7's proof:
    dy0/ds = k_bar y0 (2R - C_0), dy^k/ds = (k_bar-k)[y^k (R - C_k) + y^{k+1}/R], R = (y1/y0)^{1/2}.
    """
    kb = k_bar_of(alpha, rho)
    coef = np.array([ode_coefficients(k, alpha, rho, r, lam, sigma, delta) for k in range(kb)])
    b, c, d = coef[:, 0], coef[:, 1], coef[:, 2]

    def rhs(_s: float, y: np.ndarray) -> np.ndarray:
        y1 = y[1] if kb > 1 else 1.0
        rg = (y[0] / y1) ** (1.0 / (rho - 1.0))
        nxt = np.append(y[1:], 1.0)
        return b * y + c * y * rg + d * nxt * rg**rho

    res = solve_ivp(rhs, (0.0, T), np.ones(kb), method=method, rtol=rtol, atol=atol, dense_output=True)
    if not res.success:
        raise RuntimeError(f"ODE integration failed: {res.message}")
    params = dict(alpha=alpha, rho=rho, r=r, lam=lam, sigma=sigma, delta=delta)
    return KMSolution(res.sol, kb, T, rho, params, res.success)


def check_positivity_and_ordering(sol: KMSolution, n_grid: int = 2001) -> dict[str, float | bool]:
    """Check A^{(k)} > 0 and y^{(0)} >= y^{(1)} >= ... >= y^{(k_bar)} = 1 on [0, T] (proof of Proposition 4.7)."""
    t = np.linspace(0.0, sol.T, n_grid)
    y = sol.coefficients(t)
    return {
        "min_coefficient": float(y.min()),
        "positive": bool(y.min() > 0.0),
        "ordered": bool(np.all(np.diff(y, axis=0) <= 1e-9)),
        "max_ordering_violation": float(max(0.0, np.diff(y, axis=0).max())),
    }
