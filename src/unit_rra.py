"""Unit relative risk aversion (alpha = 1) KM equilibrium, Phi(x) = (1/rho) ln x (Online Appendix OC.2).

System: B == 1 (d_t B = 0); with m = r + lam^2/(2 sigma^2), g = (B/B1)^{1/(rho-1)}, h = (B/B1)^{rho/(rho-1)}:
  0 = d_t L + B (m - g) + (1/rho) B1 h - delta/rho,   L(T) = 0
  0 = d_t B^k - k rho B^k (m - g) + (1/2) k^2 rho^2 B^k lam^2/sigma^2 + k delta B^k - k B^{k+1} h,  B^k(T) = 1, k >= 1.
The hierarchy does not terminate, so it is truncated at level K with a closure for B^{(K+1)}.
Equilibrium: pi = lam/sigma^2, c(t, x) = x (B1)^{1/(1-rho)}.

Public signatures
-----------------
solve_unit_rra(K, closure, rho, r, lam, sigma, delta, T, rtol, atol) -> UnitRRASolution
UnitRRASolution.B1(t), .kappa(t) = B1^{1/(1-rho)}, .L(t), .coefficients(t) -> (K, len(t)) rows B^{(1)}..B^{(K)}
simulate_value_check(sol, t, x, n_paths, dt, seed, chunk) -> dict   MC estimate of E[(1/rho) ln Y] and E[Y^p] summaries
backward_mc_equilibrium(rho, r, lam, sigma, delta, T, n_paths, step, seed, orders) -> TabulatedEquilibrium
    Moment-based reference: B^{(k)}(t) = E[(Y_t x^{-rho})^{-k}] and L(t) = -E[ln(Y_t x^{-rho})] (rho = -1), computed by backward
    induction in t with common random numbers; kappa(t) = (B^{(1)}(t))^{1/(1-rho)} needs no truncation of the hierarchy.
ode_residuals(eq, rho, r, lam, sigma, delta, orders) -> DataFrame   finite-difference check of the OC.2 system on the reference
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.integrate import OdeSolution, solve_ivp

from data.generate_synthetic import make_rng, normal_shocks

CLOSURES = ("unity", "geometric", "lognormal")


class UnitRRASolution:
    """Solution in reversed time s = T - t; state (B^{(1)}, ..., B^{(K)}, L)."""

    def __init__(self, sol: OdeSolution, K: int, T: float, rho: float, params: dict) -> None:
        self._sol, self.K, self.T, self.rho, self.params = sol, K, T, rho, params

    def _y(self, t: np.ndarray | float) -> np.ndarray:
        t = np.atleast_1d(np.asarray(t, dtype=float))
        if np.any(t < -1e-12) or np.any(t > self.T + 1e-12):
            raise ValueError("t outside [0, T]")
        return self._sol(np.clip(self.T - t, 0.0, self.T))

    def coefficients(self, t) -> np.ndarray:
        """Rows B^{(1)}(t), ..., B^{(K)}(t)."""
        return np.exp(self._y(t)[: self.K])

    def B1(self, t) -> np.ndarray:
        return np.exp(self._y(t)[0])

    def L(self, t) -> np.ndarray:
        """L(t); the value function is V(t, x) = ln x + L(t)."""
        return self._y(t)[self.K]

    def kappa(self, t) -> np.ndarray:
        """Consumption-wealth ratio (B^{(1)})^{1/(1-rho)}."""
        return self.B1(t) ** (1.0 / (1.0 - self.rho))


def _closure_log(u: np.ndarray, closure: str) -> float:
    """ln B^{(K+1)} from the log-coefficients u = (ln B^{(1)}, ..., ln B^{(K)}); B^{(0)} = B = 1."""
    if closure == "unity":
        return 0.0
    if closure == "geometric":
        return 2.0 * u[-1] - (u[-2] if u.size > 1 else 0.0)
    if closure == "lognormal":
        # ln B^{(k)} quadratic in k (exact for lognormal moments); u_0 = 0
        w = np.concatenate([np.zeros(max(0, 3 - u.size)), u])
        return 3.0 * w[-1] - 3.0 * w[-2] + w[-3]
    raise ValueError(f"unknown closure {closure}")


def solve_unit_rra(K: int, closure: str, rho: float, r: float, lam: float, sigma: float, delta: float, T: float,
                   rtol: float = 1e-10, atol: float = 1e-12) -> UnitRRASolution:
    """Integrate the K-truncated hierarchy as an initial value problem in s = T - t.

    The coefficients B^{(k)} shrink geometrically with k and with time-to-go, so the state holds
    u_k = ln B^{(k)} (u_k(0) = 0) and L; the right-hand side is the paper's system divided by B^{(k)}.
    """
    if K < 1:
        raise ValueError("K must be >= 1")
    m = r + lam**2 / (2 * sigma**2)
    ks = np.arange(1, K + 1, dtype=float)

    def rhs(_s: float, state: np.ndarray) -> np.ndarray:
        u = state[:K]
        g = np.exp(u[0] / (1.0 - rho))  # (B/B^{(1)})^{1/(rho-1)}
        h = np.exp(u[0] * rho / (1.0 - rho))  # (B/B^{(1)})^{rho/(rho-1)}
        u_next = np.append(u[1:], _closure_log(u, closure))
        du = (-ks * rho * (m - g) + 0.5 * ks**2 * rho**2 * lam**2 / sigma**2 + ks * delta) - ks * h * np.exp(u_next - u)
        dL = (m - g) + np.exp(u[0]) * h / rho - delta / rho
        return np.append(du, dL)

    res = solve_ivp(rhs, (0.0, T), np.zeros(K + 1), method="Radau", rtol=rtol, atol=atol, dense_output=True)
    if not res.success:
        raise RuntimeError(f"ODE integration failed: {res.message}")
    return UnitRRASolution(res.sol, K, T, rho, dict(r=r, lam=lam, sigma=sigma, delta=delta, closure=closure))


def simulate_value_check(sol: UnitRRASolution, t: float, x: float, n_paths: int, dt: float, seed: int,
                         chunk: int = 50_000) -> dict[str, float]:
    """Monte Carlo of Y = int_t^T e^{-delta(s-t)} c^rho ds + e^{-delta(T-t)} X_T^rho under (pi, c) = (lam/sigma^2, kappa x).

    Wealth: exact log-normal steps of size dt with kappa averaged by the midpoint; the running integral uses the
    trapezoid rule on the step grid. Returns E[(1/rho) ln Y], its standard error, min Y, and E[Y^p] (p = -1, -2).
    """
    p = sol.params
    rho, r, lam, sigma, delta, T = sol.rho, p["r"], p["lam"], p["sigma"], p["delta"], sol.T
    pi = lam / sigma**2
    n_steps = max(1, int(round((T - t) / dt)))
    h = (T - t) / n_steps
    times = t + h * np.arange(n_steps + 1)
    kap_mid = sol.kappa(0.5 * (times[:-1] + times[1:]))
    kap_grid = sol.kappa(times)
    rng = make_rng(seed)
    vals, ymin, mom = [], np.inf, {-1: [], -2: []}
    done = 0
    while done < n_paths:
        n = min(chunk, n_paths - done)
        logx = np.full(n, np.log(x))
        integrand_prev = np.exp(-delta * 0.0) * (kap_grid[0] * x) ** rho
        integral = np.zeros(n)
        for j in range(n_steps):
            z = normal_shocks(rng, n)
            logx += (r + lam * pi - kap_mid[j] - 0.5 * (pi * sigma) ** 2) * h + pi * sigma * np.sqrt(h) * z
            integrand = np.exp(-delta * (times[j + 1] - t)) * (kap_grid[j + 1] * np.exp(logx)) ** rho
            integral += 0.5 * h * (integrand_prev + integrand)
            integrand_prev = integrand
        y = integral + np.exp(-delta * (T - t)) * np.exp(rho * logx)
        vals.append(np.log(y) / rho)
        ymin = min(ymin, float(y.min()))
        for q in mom:
            mom[q].append(y**q)
        done += n
    v = np.concatenate(vals)
    return dict(mean=float(v.mean()), se=float(v.std(ddof=1) / np.sqrt(v.size)), y_min=ymin,
                moment_m1=float(np.concatenate(mom[-1]).mean()), moment_m2=float(np.concatenate(mom[-2]).mean()))


class TabulatedEquilibrium:
    """Equilibrium coefficients tabulated on a time grid; interface of UnitRRASolution used by simulate_value_check."""

    def __init__(self, times: np.ndarray, kappa: np.ndarray, L: np.ndarray, B: dict[int, np.ndarray], rho: float,
                 params: dict) -> None:
        self.times, self._kappa, self._L, self.B, self.rho, self.params = times, kappa, L, B, rho, params
        self.T = float(times[-1])

    def kappa(self, t) -> np.ndarray:
        """Consumption-wealth ratio, linear interpolation of ln kappa on the grid."""
        return np.exp(np.interp(np.atleast_1d(np.asarray(t, dtype=float)), self.times, np.log(self._kappa)))

    def L(self, t) -> np.ndarray:
        return np.interp(np.atleast_1d(np.asarray(t, dtype=float)), self.times, self._L)


def backward_mc_equilibrium(rho: float, r: float, lam: float, sigma: float, delta: float, T: float, n_paths: int,
                            step: float, seed: int, orders: tuple[int, ...] = (1, 2, 3)) -> TabulatedEquilibrium:
    """Equilibrium of the alpha = 1, rho = -1 problem without truncating the hierarchy (Online Appendix OC.2).

    With B == 1 the first-order condition gives kappa(t) = (B^{(1)}(t))^{1/(1-rho)} and, for rho = -1,
    B^{(k)}(t) = E[Yhat_t^{-k}], Yhat_t = int_t^T e^{-delta(s-t)} (kappa(s) X_s/x)^{-1} ds + e^{-delta(T-t)} (X_T/x)^{-1}
    (Y_t x^{-rho} for unit initial wealth). Yhat_t depends only on kappa(s), s >= t, so kappa is obtained backward from T on a
    grid: trapezoid quadrature, antithetic common normal shocks for all t, and a fixed point for kappa(t) inside its own step.
    L(t) = -E[ln Yhat_t] so that V(t, x) = ln x + L(t).
    """
    if rho != -1.0:
        raise ValueError("the moment representation implemented here is for rho = -1")
    n = int(round(T / step))
    h = T / n
    t = h * np.arange(n + 1)
    pi = lam / sigma**2
    rng = make_rng(seed)
    z = rng.standard_normal((n_paths // 2, n))
    z = np.vstack([z, -z])
    # log-wealth of the uncontrolled-consumption part; consumption enters through the deterministic integral K'
    P = np.concatenate([np.zeros((n_paths, 1)), np.cumsum((r + lam * pi - 0.5 * (pi * sigma) ** 2) * h
                                                         + pi * sigma * np.sqrt(h) * z, axis=1)], axis=1)
    del z
    kappa = np.empty(n + 1)
    kappa[n] = 1.0
    Kp = np.zeros(n + 1)  # K'_j = int_{t_j}^T kappa ds (trapezoid)
    terminal = np.exp(-delta * T - P[:, n])
    B = {k: np.empty(n + 1) for k in orders}
    L = np.empty(n + 1)
    running = np.zeros(n_paths)
    for j in range(n, -1, -1):
        if j == n:
            yhat = np.ones(n_paths)
        else:
            if j == n - 1:
                running = 0.5 * h * terminal
            else:
                running = running + h * np.exp(-delta * t[j + 1] - P[:, j + 1] - Kp[j + 1]) / kappa[j + 1]
            k_j = kappa[j + 1]
            for _ in range(8):
                Kp_j = Kp[j + 1] + 0.5 * h * (k_j + kappa[j + 1])
                own = 0.5 * h * np.exp(-delta * t[j] - P[:, j] - Kp_j) / k_j
                yhat = np.exp(delta * t[j] + P[:, j] + Kp_j) * (terminal + running + own)
                k_j = np.mean(1.0 / yhat) ** (1.0 / (1.0 - rho))
            kappa[j], Kp[j] = k_j, Kp_j
        for k in orders:
            B[k][j] = np.mean(yhat ** (-float(k)))
        L[j] = -np.mean(np.log(yhat))
    return TabulatedEquilibrium(t, kappa, L, B, rho, dict(r=r, lam=lam, sigma=sigma, delta=delta, closure="moments"))


def ode_residuals(eq: TabulatedEquilibrium, rho: float, r: float, lam: float, sigma: float, delta: float,
                  orders: tuple[int, ...], times: tuple[float, ...]) -> pd.DataFrame:
    """Compare d/ds ln B^{(k)} and dL/ds (central differences of the moment reference) with the right-hand sides of OC.2.

    Rows: time, order (0 for L), finite-difference derivative, system right-hand side, absolute difference.
    """
    m = r + lam**2 / (2 * sigma**2)
    rows = []
    for tj in times:
        j = int(round(tj / (eq.times[1] - eq.times[0])))
        dt = eq.times[j + 1] - eq.times[j - 1]
        b1 = eq.B[1][j]
        g, hh = b1 ** (1.0 / (1.0 - rho)), b1 ** (rho / (1.0 - rho))
        for k in orders[:-1]:
            num = -(np.log(eq.B[k][j + 1]) - np.log(eq.B[k][j - 1])) / dt
            rhs = (-k * rho * (m - g) + 0.5 * k**2 * rho**2 * lam**2 / sigma**2 + k * delta
                   - k * hh * eq.B[k + 1][j] / eq.B[k][j])
            rows.append(dict(t=tj, order=k, fd_derivative=num, system_rhs=rhs, abs_diff=abs(num - rhs)))
        num = -(eq._L[j + 1] - eq._L[j - 1]) / dt
        rhs = (m - g) + b1 * hh / rho - delta / rho
        rows.append(dict(t=tj, order=0, fd_derivative=num, system_rhs=rhs, abs_diff=abs(num - rhs)))
    return pd.DataFrame(rows)
