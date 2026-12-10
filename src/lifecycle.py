"""Lifecycle Monte Carlo of the controlled wealth process under (pi_hat, kappa(t)) (Section 4.1).

Under pi = lam/(alpha sigma^2) and c = kappa(t) x the wealth obeys dX/X = (r + lam pi - kappa(t)) dt + pi sigma dW,
a GBM with deterministic time-dependent drift, simulated with exact log-normal increments.

Public signatures
-----------------
equilibrium_pi(alpha, lam, sigma) -> float
integrated_kappa(kappa_fn, t0, t1, n_nodes) -> float                      # int_{t0}^{t1} kappa(s) ds
exact_mean_wealth(kappa_fn, t, x0, r, lam, pi, n_nodes) -> ndarray       # x0 exp(int_0^t (r + lam pi - kappa) ds)
simulate_lifecycle(kappa_fn, pi, r, lam, sigma, x0, T, grid_times, steps_per_year, n_paths, seed, n_nodes)
    -> dict with keys: times, mean_wealth, se_wealth, mean_cons, se_cons, exact_wealth, exact_cons, kappa
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from data.generate_synthetic import make_rng, normal_shocks

KappaFn = Callable[[np.ndarray], np.ndarray]


def equilibrium_pi(alpha: float, lam: float, sigma: float) -> float:
    """Equilibrium (and Merton / EZ) investment rule pi = lam/(alpha sigma^2) (Section 4)."""
    return lam / (alpha * sigma**2)


def integrated_kappa(kappa_fn: KappaFn, t0: float, t1: float, n_nodes: int = 64) -> float:
    """Gauss-Legendre integral of kappa over [t0, t1]."""
    x, w = np.polynomial.legendre.leggauss(n_nodes)
    nodes = 0.5 * (t1 - t0) * x + 0.5 * (t1 + t0)
    return float(0.5 * (t1 - t0) * np.sum(w * kappa_fn(nodes)))


def exact_mean_wealth(kappa_fn: KappaFn, t: np.ndarray, x0: float, r: float, lam: float, pi: float,
                      n_nodes: int = 64) -> np.ndarray:
    """E[X_t] = x0 exp(int_0^t (r + lam pi - kappa(s)) ds), valid because the wealth is a GBM with deterministic drift."""
    t = np.atleast_1d(np.asarray(t, dtype=float))
    return np.array([x0 * np.exp((r + lam * pi) * ti - integrated_kappa(kappa_fn, 0.0, ti, n_nodes)) if ti > 0 else x0
                     for ti in t])


def simulate_lifecycle(kappa_fn: KappaFn, pi: float, r: float, lam: float, sigma: float, x0: float, T: float,
                       grid_times: np.ndarray, steps_per_year: int, n_paths: int, seed: int,
                       n_nodes: int = 64) -> dict[str, np.ndarray]:
    """Simulate X on a uniform grid with `steps_per_year` exact log-normal steps per year.

    X_{t+d} = X_t exp((r + lam pi - kbar - pi^2 sigma^2/2) d + pi sigma sqrt(d) Z), kbar = mean of kappa over the step.
    Consumption is evaluated pointwise, c(t) = kappa(t) X_t; its mean is kappa(t) E[X_t].
    Reporting times must lie on the simulation grid.
    """
    grid_times = np.asarray(grid_times, dtype=float)
    n_steps = int(round(T * steps_per_year))
    dt = T / n_steps
    report_idx = np.rint(grid_times / dt).astype(int)
    if not np.allclose(report_idx * dt, grid_times):
        raise ValueError("reporting times are not on the simulation grid")
    rng = make_rng(seed)
    logx = np.full(n_paths, np.log(x0))
    mean_w = np.empty(grid_times.size)
    se_w = np.empty(grid_times.size)
    drift = r + lam * pi - 0.5 * (pi * sigma) ** 2
    lookup = {int(i): k for k, i in enumerate(report_idx)}

    def record(step: int) -> None:
        if step in lookup:
            x = np.exp(logx)
            mean_w[lookup[step]] = x.mean()
            se_w[lookup[step]] = x.std(ddof=1) / np.sqrt(n_paths)

    record(0)
    for j in range(n_steps):
        kbar = integrated_kappa(kappa_fn, j * dt, (j + 1) * dt, n_nodes) / dt
        z = normal_shocks(rng, n_paths)
        logx += (drift - kbar) * dt + pi * sigma * np.sqrt(dt) * z
        record(j + 1)
    kap = np.asarray(kappa_fn(grid_times), dtype=float)
    exact_w = exact_mean_wealth(kappa_fn, grid_times, x0, r, lam, pi, n_nodes)
    return {
        "times": grid_times,
        "mean_wealth": mean_w,
        "se_wealth": se_w,
        "mean_cons": kap * mean_w,
        "se_cons": kap * se_w,
        "exact_wealth": exact_w,
        "exact_cons": kap * exact_w,
        "kappa": kap,
    }


def table1_rows(out: dict[str, np.ndarray], alpha: int, times: tuple[float, ...], paper_cons: tuple[float, ...],
                paper_wealth: tuple[float, ...], paper_annuity: tuple[float, ...]) -> list[dict]:
    """Rows (one per alpha and Table-1 time) of replicated vs paper E[c], E[X] and annuity, with MC standard errors."""
    rows = []
    for t, pc, pw, pa in zip(times, paper_cons, paper_wealth, paper_annuity):
        i = int(np.argmin(np.abs(out["times"] - t)))
        rows.append(dict(alpha=alpha, t=t, mean_cons=out["mean_cons"][i], se_cons=out["se_cons"][i], paper_cons=pc,
                         mean_wealth=out["mean_wealth"][i], se_wealth=out["se_wealth"][i], paper_wealth=pw,
                         exact_cons=out["exact_cons"][i], exact_wealth=out["exact_wealth"][i],
                         annuity=1.0 / out["kappa"][i], paper_annuity=pa))
    return rows
