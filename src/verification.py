"""Monte Carlo verification of the KM equilibrium (Theorem 3.10, Lemma 3.9, Definition 3.2) for rho = -1 and k_bar in N.

Closed forms (Appendix A.4, eq. (A.23)):
  f(t,x,z,tau) = 1/(1-alpha) sum_{k=0}^{k_bar} C(k_bar,k) z^k e^{delta (tau-t)(k_bar-k)} x^{rho (k_bar-k)} A^{(k)}(t),
  V(t,x) = A(t) x^{1-alpha}/(1-alpha) = f(t,x,0,t).

Public signatures
-----------------
closed_form_f(sol, t, x, z, tau, alpha, delta) -> ndarray          (x, z arrays or scalars; t, tau scalars)
closed_form_V(sol, t, x, alpha) -> ndarray
simulate_controls(sol, controls, t0, t1, x, n_paths, n_steps, tau, r, lam, sigma, delta, seed, antithetic=True)
    -> list of (X_end, I) per control; controls = [(pi, c_mult), ...]; common random numbers across controls;
       I = int_{t0}^{t1} e^{-delta (s - tau)} (c_mult kappa(s) X_s)^rho ds (trapezoid rule)
index_moments(sol, t, x, alpha, ..., n_paths, chunk, n_steps, seed) -> dict       V = J and f checks
feynman_kac_check(sol, t, x, z, tau, h, ...) -> dict
equilibrium_quotients(sol, t, x, h, d_pi, d_c, ...) -> dict
"""

from __future__ import annotations

from math import comb

import numpy as np

from data.generate_synthetic import make_rng, normal_shocks
from src.km_ode import KMSolution
from src.lifecycle import integrated_kappa

Control = tuple[float, float]  # (risky share pi, consumption multiplier m: c = m kappa(t) x)


def closed_form_f(sol: KMSolution, t: float, x: np.ndarray | float, z: np.ndarray | float, tau: float,
                  alpha: float, delta: float) -> np.ndarray:
    """Binomial representation (A.23) of the auxiliary function f."""
    kb, rho = sol.k_bar, sol.rho
    a = sol.coefficients(t)[:, 0]
    x, z = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(z, dtype=float))
    total = np.zeros_like(x)
    for k in range(kb + 1):
        total = total + comb(kb, k) * z**k * np.exp(delta * (tau - t) * (kb - k)) * x ** (rho * (kb - k)) * a[k]
    return total / (1.0 - alpha)


def closed_form_V(sol: KMSolution, t: float, x: np.ndarray | float, alpha: float) -> np.ndarray:
    """Equilibrium value function V(t,x) = A(t) x^{1-alpha}/(1-alpha) (Theorem 3.10 (R2))."""
    return sol.coefficients(t)[0, 0] * np.asarray(x, dtype=float) ** (1.0 - alpha) / (1.0 - alpha)


def simulate_controls(sol: KMSolution, controls: list[Control], t0: float, t1: float, x: float, n_paths: int,
                      n_steps: int, tau: float, r: float, lam: float, sigma: float, delta: float, seed: int,
                      antithetic: bool = True) -> list[tuple[np.ndarray, np.ndarray]]:
    """Simulate wealth under several controls driven by the same Brownian increments on [t0, t1]."""
    rho = sol.rho
    dt = (t1 - t0) / n_steps
    grid = t0 + dt * np.arange(n_steps + 1)
    kap = sol.kappa(grid)
    kbar = np.array([integrated_kappa(lambda s: sol.kappa(s), grid[j], grid[j + 1], 16) / dt for j in range(n_steps)])
    disc = np.exp(-delta * (grid - tau))
    rng = make_rng(seed)
    logx = [np.full(n_paths, np.log(x)) for _ in controls]
    integ = [np.zeros(n_paths) for _ in controls]
    prev = [disc[0] * (m * kap[0]) ** rho * np.exp(rho * lx) for (_, m), lx in zip(controls, logx)]
    for j in range(n_steps):
        z = normal_shocks(rng, n_paths, antithetic)
        for i, (pi, m) in enumerate(controls):
            logx[i] += (r + lam * pi - m * kbar[j] - 0.5 * (pi * sigma) ** 2) * dt + pi * sigma * np.sqrt(dt) * z
            cur = disc[j + 1] * (m * kap[j + 1]) ** rho * np.exp(rho * logx[i])
            integ[i] += 0.5 * dt * (prev[i] + cur)
            prev[i] = cur
    return [(np.exp(lx), I) for lx, I in zip(logx, integ)]


def _mean_se(v: np.ndarray, weights: tuple[float, float] | None = None) -> tuple[float, float]:
    return float(v.mean()), float(v.std(ddof=1) / np.sqrt(v.size))


def index_moments(sol: KMSolution, t: float, x: float, alpha: float, r: float, lam: float, sigma: float,
                  delta: float, T: float, n_paths: int, chunk: int, n_steps: int, seed: int,
                  z_mult: tuple[float, ...], tau_frac: tuple[float, ...]) -> dict:
    """Checks (R1) and (R2): J(t,x,u_hat) and f^{u_hat}(t,x,z,tau) by Monte Carlo against closed forms.

    Y_tau = int_t^T e^{-delta(s-tau)} c^rho ds + e^{-delta(T-tau)} X_T^rho and f = E[(Y_tau + z)^{k_bar}]/(1-alpha);
    z is given in multiples of x^rho a(t), the scale of Y.
    """
    pi_hat = lam / (alpha * sigma**2)
    kb, rho = sol.k_bar, sol.rho
    zs = [zm * x**rho * float(sol.annuity(t)[0]) for zm in z_mult]
    taus = [tf * t for tf in tau_frac]
    sums = {"J": [0.0, 0.0]}
    for zi in range(len(zs)):
        for ti in range(len(taus)):
            sums[(zi, ti)] = [0.0, 0.0]
    done = 0
    for c in range(int(np.ceil(n_paths / chunk))):
        n = min(chunk, n_paths - done)
        n += n % 2
        (xt, i_t), = simulate_controls(sol, [(pi_hat, 1.0)], t, T, x, n, n_steps, t, r, lam, sigma, delta, seed + c)
        y_t = i_t + np.exp(-delta * (T - t)) * xt**rho
        vals = {"J": y_t**kb / (1.0 - alpha)}
        for zi, z in enumerate(zs):
            for ti, tau in enumerate(taus):
                vals[(zi, ti)] = (np.exp(delta * (tau - t)) * y_t + z) ** kb / (1.0 - alpha)
        for key, v in vals.items():
            sums[key][0] += v.sum()
            sums[key][1] += (v**2).sum()
        done += n
    def stat(key):
        s1, s2 = sums[key]
        mean = s1 / done
        return mean, np.sqrt(max(s2 / done - mean**2, 0.0) / done)
    jm, jse = stat("J")
    rows = [dict(kind="J_vs_V", t=t, x=x, z=np.nan, tau=np.nan, mc=jm, se=jse, closed_form=float(closed_form_V(sol, t, x, alpha)))]
    for zi, z in enumerate(zs):
        for ti, tau in enumerate(taus):
            m, se = stat((zi, ti))
            rows.append(dict(kind="f", t=t, x=x, z=z, tau=tau, mc=m, se=se,
                             closed_form=float(closed_form_f(sol, t, x, z, tau, alpha, delta))))
    return {"rows": rows, "n_paths": done}


def feynman_kac_check(sol: KMSolution, t: float, x: float, z: float, tau: float, h: float, alpha: float, r: float,
                      lam: float, sigma: float, delta: float, n_paths: int, n_steps: int, seed: int) -> dict:
    """Lemma 3.9: f(t,x,z,tau) = E[f(t+h, X_{t+h}, int_t^{t+h} H ds + z, tau)] under u_hat."""
    pi_hat = lam / (alpha * sigma**2)
    (xh, ih), = simulate_controls(sol, [(pi_hat, 1.0)], t, t + h, x, n_paths, n_steps, tau, r, lam, sigma, delta, seed)
    inner = closed_form_f(sol, t + h, xh, ih + z, tau, alpha, delta)
    m, se = _mean_se(inner)
    return dict(t=t, x=x, z=z, tau=tau, h=h, mc=m, se=se, closed_form=float(closed_form_f(sol, t, x, z, tau, alpha, delta)))


def equilibrium_quotients(sol: KMSolution, t: float, x: float, h: float, perturbations: list[Control], alpha: float,
                          r: float, lam: float, sigma: float, delta: float, n_paths: int, n_steps: int,
                          seed: int) -> list[dict]:
    """Weak-equilibrium difference quotients [J(t,x,u_hat) - J(t,x,u_h)]/h via the single-level identity (A.8).

    J(t,x,u_h) = E[V(t+h,X) + f(t+h,X,int_t^{t+h} H(.,t) ds,t) - f(t+h,X,0,t+h)], X simulated under the perturbed
    control on [t,t+h); common random numbers and antithetic shocks are shared by all controls.
    """
    pi_hat = lam / (alpha * sigma**2)
    controls = [(pi_hat, 1.0)] + list(perturbations)
    sims = simulate_controls(sol, controls, t, t + h, x, n_paths, n_steps, t, r, lam, sigma, delta, seed)
    j_paths = [closed_form_V(sol, t + h, xh, alpha) + closed_form_f(sol, t + h, xh, ih, t, alpha, delta)
               - closed_form_f(sol, t + h, xh, 0.0, t + h, alpha, delta) for xh, ih in sims]
    v0 = float(closed_form_V(sol, t, x, alpha))
    out = []
    for (pi, m), jp in zip(controls[1:], j_paths[1:]):
        diff = (j_paths[0] - jp) / h
        mean, se = _mean_se(diff)
        out.append(dict(t=t, x=x, h=h, d_pi=pi - pi_hat, c_mult=m, quotient=mean, se=se,
                        J_hat_mc=float(j_paths[0].mean()), V_closed_form=v0, J_pert_mc=float(jp.mean())))
    return out
