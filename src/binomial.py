"""Three-period binomial consumption-investment problem under CRRA-CES KM preferences (Online Appendix OA).

Wealth X_{t+1} = X_t (1-c_t)(r_f + pi_t lambda_t), lambda_t in {lambda_u, lambda_d}, C_t = c_t X_t, C_3 = X_3.
Everything is homothetic, so each period's problem is solved per unit of wealth.

Public signatures
-----------------
pi_bounds(rf, lam_u, lam_d) -> (lo, hi)                  admissible interval of pi (both gross returns positive)
period2_objective(c, pi, alpha, rho, rf, lam_u, lam_d, p, beta) -> ndarray      F_2 (broadcasting over c, pi)
period1_objective(c, pi, c2, pi2, alpha, rho, rf, lam_u, lam_d, p, beta) -> ndarray   F_1 (four branches)
recursive_objective(pi, alpha, rf, lam_u, lam_d, p) -> ndarray          (1/(1-alpha)) E[(rf+pi lambda)^{1-alpha}]
maximize(fun, pi_range, n_pi, n_c) -> (c*, pi*, value)           grid search followed by L-BFGS-B refinement
solve_period2(alpha, rho, rf, lam_u, lam_d, p, beta, n_pi) -> (c2*, pi2*)
solve_period1(alpha, rho, c2, pi2, rf, lam_u, lam_d, p, beta, n_pi) -> (c1*, pi1*)
recursive_pi(alpha, rf, lam_u, lam_d, p, n_pi) -> pi*
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from scipy.optimize import minimize

EPS = 1e-6  # distance kept from the open boundaries of the admissible set


def pi_bounds(rf: float, lam_u: float, lam_d: float) -> tuple[float, float]:
    """Interval of pi with r_f + pi lambda_u > 0 and r_f + pi lambda_d > 0 (requires lambda_u > 0 > lambda_d)."""
    if not (rf > 0 and lam_u > 0 > lam_d):
        raise ValueError("need r_f > 0 and lambda_u > 0 > lambda_d")
    lo, hi = -rf / lam_u, rf / (-lam_d)
    w = hi - lo
    return lo + EPS * w, hi - EPS * w


def _ces(c: np.ndarray, rho: float) -> np.ndarray:
    return np.asarray(c, dtype=float) ** rho


def period2_objective(c, pi, alpha: float, rho: float, rf: float, lam_u: float, lam_d: float, p: float,
                      beta: float) -> np.ndarray:
    """F_2(c_2, pi_2) = 1/(1-alpha) sum_i P_i (c^rho + beta ((1-c)(r_f + pi lambda_i))^rho)^{(1-alpha)/rho}."""
    c, pi = np.asarray(c, dtype=float), np.asarray(pi, dtype=float)
    q = (1.0 - alpha) / rho
    total = 0.0
    for prob, lam in ((p, lam_u), (1.0 - p, lam_d)):
        y = _ces(c, rho) + beta * _ces((1.0 - c) * (rf + pi * lam), rho)
        total = total + prob * y**q
    return total / (1.0 - alpha)


def period1_objective(c, pi, c2: float, pi2: float, alpha: float, rho: float, rf: float, lam_u: float,
                      lam_d: float, p: float, beta: float) -> np.ndarray:
    """F_1(c_1, pi_1) given (c_2*, pi_2*): sum over the four branches (i, j) of
    P_i P_j (c1^rho + beta (c2 (1-c1)(rf+pi lam_i))^rho + beta^2 ((1-c1)(rf+pi lam_i)(1-c2)(rf+pi2 lam_j))^rho)^q/(1-alpha)."""
    c, pi = np.asarray(c, dtype=float), np.asarray(pi, dtype=float)
    q = (1.0 - alpha) / rho
    total = 0.0
    for pi_i, lam_i in ((p, lam_u), (1.0 - p, lam_d)):
        x2 = (1.0 - c) * (rf + pi * lam_i)
        for pj, lam_j in ((p, lam_u), (1.0 - p, lam_d)):
            x3 = x2 * (1.0 - c2) * (rf + pi2 * lam_j)
            y = _ces(c, rho) + beta * _ces(c2 * x2, rho) + beta**2 * _ces(x3, rho)
            total = total + pi_i * pj * y**q
    return total / (1.0 - alpha)


def recursive_objective(pi, alpha: float, rf: float, lam_u: float, lam_d: float, p: float) -> np.ndarray:
    """Recursive-utility benchmark (Remark OA.1): (1/(1-alpha)) E[(r_f + pi lambda)^{1-alpha}]."""
    pi = np.asarray(pi, dtype=float)
    return (p * (rf + pi * lam_u) ** (1 - alpha) + (1 - p) * (rf + pi * lam_d) ** (1 - alpha)) / (1.0 - alpha)


def maximize(fun: Callable[[np.ndarray, np.ndarray], np.ndarray], pi_range: tuple[float, float],
             n_pi: int = 801, n_c: int = 199) -> tuple[float, float, float]:
    """Global maximisation of fun(c, pi) over c in (0,1), pi in pi_range: grid search then L-BFGS-B refinement."""
    cs = np.linspace(0.0, 1.0, n_c + 2)[1:-1]
    pis = np.linspace(pi_range[0], pi_range[1], n_pi)
    vals = fun(cs[:, None], pis[None, :])
    vals = np.where(np.isfinite(vals), vals, -np.inf)
    i, j = np.unravel_index(np.argmax(vals), vals.shape)
    x0 = np.array([cs[i], pis[j]])
    res = minimize(lambda x: -float(fun(x[0], x[1])), x0, method="L-BFGS-B",
                   bounds=[(EPS, 1 - EPS), pi_range], options=dict(ftol=1e-16, gtol=1e-10))
    if res.success and -res.fun >= vals[i, j]:
        return float(res.x[0]), float(res.x[1]), float(-res.fun)
    return float(x0[0]), float(x0[1]), float(vals[i, j])


def solve_period2(alpha: float, rho: float, rf: float, lam_u: float, lam_d: float, p: float, beta: float,
                  n_pi: int = 801) -> tuple[float, float]:
    """Period-2 decision (c_2*, pi_2*): maximise F_2."""
    c, pi, _ = maximize(lambda c, pi: period2_objective(c, pi, alpha, rho, rf, lam_u, lam_d, p, beta),
                        pi_bounds(rf, lam_u, lam_d), n_pi)
    return c, pi


def solve_period1(alpha: float, rho: float, c2: float, pi2: float, rf: float, lam_u: float, lam_d: float,
                  p: float, beta: float, n_pi: int = 801) -> tuple[float, float]:
    """Period-1 best response (c_1*, pi_1*) to the period-2 equilibrium (c_2*, pi_2*)."""
    c, pi, _ = maximize(lambda c, pi: period1_objective(c, pi, c2, pi2, alpha, rho, rf, lam_u, lam_d, p, beta),
                        pi_bounds(rf, lam_u, lam_d), n_pi)
    return c, pi


def recursive_pi(alpha: float, rf: float, lam_u: float, lam_d: float, p: float, n_pi: int = 801) -> float:
    """pi* of the recursive-utility benchmark; depends only on alpha."""
    lo, hi = pi_bounds(rf, lam_u, lam_d)
    grid = np.linspace(lo, hi, n_pi)
    j = int(np.argmax(np.where(np.isfinite(v := recursive_objective(grid, alpha, rf, lam_u, lam_d, p)), v, -np.inf)))
    res = minimize(lambda x: -float(recursive_objective(x[0], alpha, rf, lam_u, lam_d, p)), [grid[j]],
                   method="L-BFGS-B", bounds=[(lo, hi)], options=dict(ftol=1e-16, gtol=1e-10))
    return float(res.x[0])
