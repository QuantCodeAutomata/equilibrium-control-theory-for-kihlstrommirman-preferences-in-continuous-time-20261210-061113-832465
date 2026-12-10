"""Candidate KM equilibrium strategies and the Epstein-Zin benchmark under the Heston model (Section 5, Online Appendix OB).

Method of lines in the variance variable nu on a uniform grid [0, nu_max]; the time-reversed problem s = T - t is
integrated with a stiff solver (BDF, banded Jacobian sparsity). Drift terms kappa (theta - nu) use first-order upwinding,
the nu-dependent hedging terms use central differences; nu = 0 uses one-sided differences (the diffusion vanishes
there) and nu_max a zero-slope (mirror) boundary for the second derivative.

Public signatures
-----------------
solve_km_heston(alpha, rho, r, lam, kappa, theta, xi, corr, delta, T, nu_max, n_nu, rtol, atol) -> HestonKMSolution
HestonKMSolution.B(t) -> ndarray (k_bar + 1, n_nu)      rows B^{(0)}..B^{(k_bar)} (last row is 1)
HestonKMSolution.pi_hat(t) -> ndarray (n_nu,)           lam/alpha + (xi corr/alpha) d_nu B / B           (eq. (5.2))
HestonKMSolution.cons_ratio(t) -> ndarray (n_nu,)       (B/B^{(1)})^{1/(rho-1)}                          (eq. (5.3))
solve_ez_heston(alpha, rho, r, lam, kappa, theta, xi, corr, delta, T, nu_max, n_nu, rtol, atol) -> HestonEZSolution
HestonEZSolution.pi_star(t), .cons_ratio(t) -> ndarray (n_nu,)
k2_const(alpha, corr) -> float                           K_2 = alpha/(alpha + (1-alpha) corr^2)
feller_satisfied(kappa, theta, xi) -> bool
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.integrate import OdeSolution, solve_ivp

from src.km_ode import k_bar_of


def feller_satisfied(kappa: float, theta: float, xi: float) -> bool:
    """Feller condition 2 kappa theta > xi^2 (Section 5)."""
    return 2.0 * kappa * theta > xi**2


def k2_const(alpha: float, corr: float) -> float:
    """K_2 = alpha / (alpha + (1 - alpha) corr^2), corr being the correlation of the Brownian motions."""
    return alpha / (alpha + (1.0 - alpha) * corr**2)


def _grid(nu_max: float, n_nu: int) -> tuple[np.ndarray, float]:
    nu = np.linspace(0.0, nu_max, n_nu)
    return nu, nu[1] - nu[0]


def _d1_central(n: int, h: float) -> sp.csr_matrix:
    """Central first derivative; second-order one-sided at nu = 0, zero slope at nu_max."""
    m = sp.lil_matrix((n, n))
    for j in range(1, n - 1):
        m[j, j - 1], m[j, j + 1] = -0.5 / h, 0.5 / h
    m[0, 0], m[0, 1], m[0, 2] = -1.5 / h, 2.0 / h, -0.5 / h
    return m.tocsr()


def _d2(n: int, h: float) -> sp.csr_matrix:
    """Second derivative; mirror (zero-slope) at nu_max, one-sided at nu = 0 (multiplied by nu = 0 downstream)."""
    m = sp.lil_matrix((n, n))
    for j in range(1, n - 1):
        m[j, j - 1], m[j, j], m[j, j + 1] = 1.0 / h**2, -2.0 / h**2, 1.0 / h**2
    m[0, 0], m[0, 1], m[0, 2] = 1.0 / h**2, -2.0 / h**2, 1.0 / h**2
    m[n - 1, n - 1], m[n - 1, n - 2] = -2.0 / h**2, 2.0 / h**2
    return m.tocsr()


def _d1_upwind(coef: np.ndarray, h: float) -> sp.csr_matrix:
    """First derivative taken forward where coef >= 0 and backward where coef < 0 (coef is the transport velocity)."""
    n = coef.size
    m = sp.lil_matrix((n, n))
    for j in range(n):
        if coef[j] >= 0 and j < n - 1:
            m[j, j], m[j, j + 1] = -1.0 / h, 1.0 / h
        else:
            m[j, j], m[j, j - 1] = 1.0 / h, -1.0 / h
    return m.tocsr()


def _band_sparsity(n_var: int, n_nu: int, width: int = 2) -> sp.csr_matrix:
    band = sp.diags([np.ones(n_nu - abs(o)) for o in range(-width, width + 1)], list(range(-width, width + 1)))
    return sp.kron(sp.csr_matrix(np.ones((n_var, n_var))), band, format="csr")


class _MolSolution:
    def __init__(self, sol: OdeSolution, T: float, nu: np.ndarray, n_var: int) -> None:
        self._sol, self.T, self.nu, self._n_var = sol, T, nu, n_var

    def _y(self, t: float) -> np.ndarray:
        if t < -1e-12 or t > self.T + 1e-12:
            raise ValueError("t outside [0, T]")
        s = min(max(self.T - t, 0.0), self.T)
        return self._sol(s).reshape(self._n_var, self.nu.size)


class HestonKMSolution(_MolSolution):
    """Solution B^{(k)}(t, nu), k = 0..k_bar - 1 stored; B^{(k_bar)} = 1."""

    def __init__(self, sol: OdeSolution, T: float, nu: np.ndarray, k_bar: int, params: dict) -> None:
        super().__init__(sol, T, nu, k_bar)
        self.k_bar, self.params = k_bar, params
        self._d1c = _d1_central(nu.size, nu[1] - nu[0])

    def B(self, t: float) -> np.ndarray:
        return np.vstack([self._y(t), np.ones((1, self.nu.size))])

    def pi_hat(self, t: float) -> np.ndarray:
        p = self.params
        b0 = self._y(t)[0]
        return p["lam"] / p["alpha"] + p["xi"] * p["corr"] / p["alpha"] * (self._d1c @ b0) / b0

    def cons_ratio(self, t: float) -> np.ndarray:
        b = self.B(t)
        return (b[0] / b[1]) ** (1.0 / (self.params["rho"] - 1.0))


def solve_km_heston(alpha: float, rho: float, r: float, lam: float, kappa: float, theta: float, xi: float,
                    corr: float, delta: float, T: float, nu_max: float, n_nu: int, rtol: float = 1e-8,
                    atol: float = 1e-10) -> HestonKMSolution:
    """Solve (OB.4) for B, B^{(1)}, ..., B^{(k_bar-1)} with B^{(k_bar)} = 1 and B^{(k)}(T, nu) = 1."""
    kb = k_bar_of(alpha, rho)
    nu, h = _grid(nu_max, n_nu)
    d1c, d2, d1u = _d1_central(n_nu, h), _d2(n_nu, h), _d1_upwind(kappa * (theta - nu), h)
    drift_op = sp.diags(kappa * (theta - nu)) @ d1u
    diff_op = sp.diags(0.5 * xi**2 * nu) @ d2
    gen = drift_op + diff_op  # generator of the variance process acting on B^{(k)}
    ks = np.arange(kb)

    def rhs(_s: float, y: np.ndarray) -> np.ndarray:
        b = y.reshape(kb, n_nu)
        b1 = b[1] if kb > 1 else np.ones(n_nu)
        rg = (b[0] / b1) ** (1.0 / (rho - 1.0))
        pi = lam / alpha + xi * corr / alpha * (d1c @ b[0]) / b[0]
        out = np.empty_like(b)
        out[0] = (gen @ b[0] + (1 - alpha) * r * b[0] + (1 - alpha) * 0.5 * alpha * nu * pi**2 * b[0]
                  + (1 - alpha) * (1 - rho) / rho * b[0] * rg - delta * (1 - alpha) / rho * b[0])
        for k in ks[1:]:
            nxt = b[k + 1] if k + 1 < kb else np.ones(n_nu)
            e = 1 - alpha - k * rho
            out[k] = (gen @ b[k] + e * (r + pi * lam * nu - rg - 0.5 * (alpha + k * rho) * pi**2 * nu) * b[k]
                      + e * xi * nu * corr * pi * (d1c @ b[k]) + ((1 - alpha) / rho - k) * nxt * rg**rho
                      - delta * ((1 - alpha) / rho - k) * b[k])
        return out.ravel()

    res = solve_ivp(rhs, (0.0, T), np.ones(kb * n_nu), method="BDF", rtol=rtol, atol=atol, dense_output=True,
                    jac_sparsity=_band_sparsity(kb, n_nu))
    if not res.success:
        raise RuntimeError(f"Heston KM integration failed: {res.message}")
    params = dict(alpha=alpha, rho=rho, r=r, lam=lam, kappa=kappa, theta=theta, xi=xi, corr=corr, delta=delta)
    return HestonKMSolution(res.sol, T, nu, kb, params)


class HestonEZSolution(_MolSolution):
    """Solution g(t, nu) of the EZ PDE with the strategies pi*_EZ and c*_EZ / x."""

    def __init__(self, sol: OdeSolution, T: float, nu: np.ndarray, params: dict) -> None:
        super().__init__(sol, T, nu, 1)
        self.params = params
        self._d1c = _d1_central(nu.size, nu[1] - nu[0])

    def g(self, t: float) -> np.ndarray:
        return self._y(t)[0]

    def pi_star(self, t: float) -> np.ndarray:
        p = self.params
        g = self.g(t)
        return p["lam"] / p["alpha"] + p["K2"] * p["xi"] * p["corr"] / p["alpha"] * (self._d1c @ g) / g

    def cons_ratio(self, t: float) -> np.ndarray:
        p = self.params
        return p["delta"] ** (1.0 / (1.0 - p["rho"])) * self.g(t) ** (-p["K2"] * p["rho"] / ((1 - p["alpha"]) * (1 - p["rho"])))

    def annuity(self, t: float) -> np.ndarray:
        return 1.0 / self.cons_ratio(t)


def solve_ez_heston(alpha: float, rho: float, r: float, lam: float, kappa: float, theta: float, xi: float,
                    corr: float, delta: float, T: float, nu_max: float, n_nu: int, rtol: float = 1e-8,
                    atol: float = 1e-10) -> HestonEZSolution:
    """Solve the EZ g-PDE of Online Appendix OB on the same grid.

    The terminal value g(T, nu) = delta^{(1-alpha)/(rho K_2)} gives c*_EZ(T, x) = x, the normalisation a_EZ(T) = 1 of
    Section 4.1 (the paper does not state the terminal condition of g).
    """
    k2 = k2_const(alpha, corr)
    nu, h = _grid(nu_max, n_nu)
    d2 = _d2(n_nu, h)
    vel = kappa * (theta - nu) + (1 - alpha) / alpha * lam * xi * corr * nu
    gen = sp.diags(vel) @ _d1_upwind(vel, h) + sp.diags(0.5 * xi**2 * nu) @ d2
    expo = 1.0 - k2 * rho / ((1 - alpha) * (1 - rho))
    lin = (r * (1 - alpha) - delta * (1 - alpha) / rho + (1 - alpha) / (2 * alpha) * lam**2 * nu) / k2
    coef = (1 - rho) / k2 * (1 - alpha) / rho * delta ** (1.0 / (1.0 - rho))

    def rhs(_s: float, g: np.ndarray) -> np.ndarray:
        return gen @ g + lin * g + coef * g**expo

    g0 = np.full(n_nu, delta ** ((1 - alpha) / (rho * k2)))
    res = solve_ivp(rhs, (0.0, T), g0, method="BDF", rtol=rtol, atol=atol, dense_output=True,
                    jac_sparsity=_band_sparsity(1, n_nu))
    if not res.success:
        raise RuntimeError(f"Heston EZ integration failed: {res.message}")
    params = dict(alpha=alpha, rho=rho, r=r, lam=lam, kappa=kappa, theta=theta, xi=xi, corr=corr, delta=delta, K2=k2)
    return HestonEZSolution(res.sol, T, nu, params)
