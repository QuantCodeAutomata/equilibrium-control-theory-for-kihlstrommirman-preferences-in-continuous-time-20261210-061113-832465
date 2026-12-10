"""Experiment 1: numerical solution of the equilibrium ODE system (4.11) for CRRA-CES KM preferences (Section 4.1)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config as cfg
from src.ez import ez_annuity
from src.km_ode import check_positivity_and_ordering, k_bar_of, ode_coefficients, prop47_constant, solve_km_system
from src.lifecycle import equilibrium_pi
from src.reporting import compare_table, results_path, save_table


def merton_ode_residual(alpha: float, t: np.ndarray, sol) -> float:
    """Max finite-difference residual of the alpha=2 equation of (4.11) (k_bar=1, A^(1)=1), i.e. Merton's CRRA ODE:
    0 = A' + (1-alpha) A m - (1-alpha)(1-1/rho) A^{rho/(rho-1)},  m = r + lam^2/(2 alpha sigma^2) - delta/rho."""
    rho = cfg.RHO
    m = cfg.R + cfg.LAMBDA**2 / (2 * alpha * cfg.SIGMA**2) - cfg.DELTA / rho
    A = sol.coefficients(t)[0]
    dA = np.gradient(A, t, edge_order=2)
    res = dA + (1 - alpha) * A * m - (1 - alpha) * (1 - 1 / rho) * A ** (rho / (rho - 1))
    return float(np.max(np.abs(res)))


def main() -> None:
    grid = np.arange(0.0, cfg.T_HORIZON + 1e-9, cfg.GRID_STEP)
    rows, strat, comp, checks = [], [], [], []
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    tt = np.linspace(0, cfg.T_HORIZON, 401)
    for alpha in cfg.ALPHAS:
        sol = solve_km_system(alpha, cfg.RHO, cfg.R, cfg.LAMBDA, cfg.SIGMA, cfg.DELTA, cfg.T_HORIZON,
                              cfg.ODE_METHOD, cfg.ODE_RTOL, cfg.ODE_ATOL)
        ck = prop47_constant(sol.k_bar - 1, alpha, cfg.R, cfg.LAMBDA, cfg.SIGMA, cfg.DELTA)
        chk = check_positivity_and_ordering(sol)
        ann_t = sol.annuity(grid)
        kap = sol.kappa(grid)
        monotone = bool(np.all(np.diff(sol.annuity(tt)) < 0))
        checks.append(dict(alpha=alpha, k_bar=sol.k_bar, C_kbar_minus_1=ck, C_paper=cfg.PROP47_C_EXPECTED[alpha],
                           C_below_2=ck < 2, positive=chk["positive"], ordered=chk["ordered"],
                           min_coefficient=chk["min_coefficient"], annuity_monotone_decreasing=monotone,
                           A_k_bar_equals_one=bool(np.all(sol.coefficients(tt)[-1] == 1.0)),
                           pi_hat=equilibrium_pi(alpha, cfg.LAMBDA, cfg.SIGMA)))
        for t, a, k in zip(grid, ann_t, kap):
            rows.append(dict(alpha=alpha, t=t, annuity=a, kappa=k))
        comp.append(dict(label=f"alpha={alpha}, t=0", replicated=float(ann_t[0]), paper=cfg.FIG1_ANNUITY_T0[alpha]))
        for t, p in zip(cfg.TABLE1_TIMES, cfg.TABLE1_KM_ANNUITY[alpha]):
            comp.append(dict(label=f"alpha={alpha}, t={t:g}", replicated=float(sol.annuity(t)[0]), paper=p))
        axes[0].plot(tt, sol.annuity(tt), label=f"alpha={alpha}")
        axes[1].plot(tt, sol.kappa(tt), label=f"alpha={alpha}")
        axes[2].plot(tt, sol.coefficients(tt)[0], label=f"alpha={alpha}")
        if alpha == 2:
            strat.append(dict(check="alpha=2: max|A^(1)-1|", value=float(np.max(np.abs(sol.coefficients(tt)[1] - 1)))))
            strat.append(dict(check="alpha=2: max residual of Merton ODE (finite differences)",
                              value=merton_ode_residual(2, tt, sol)))
            strat.append(dict(check="alpha=2: max|a_KM - a_EZ| (Merton annuity)",
                              value=float(np.max(np.abs(sol.annuity(tt) - ez_annuity(tt, 2, cfg.RHO, cfg.R, cfg.LAMBDA, cfg.SIGMA, cfg.DELTA, cfg.T_HORIZON))))))
    for ax, ttl in zip(axes, ["Annuity factor (A/A1)^(1/(1-rho))", "Consumption-wealth ratio kappa(t)", "A(t)"]):
        ax.set_title(ttl); ax.set_xlabel("t (years)"); ax.legend()
    fig.suptitle("KM equilibrium coefficients, rho=-1")
    fig.tight_layout()
    fig.savefig(results_path("exp1_coefficients.png"), dpi=120)

    save_table(pd.DataFrame(checks), "exp1_checks.csv")
    save_table(pd.DataFrame(strat), "exp1_merton_checks.csv")
    cmp_df = compare_table(comp)
    save_table(cmp_df, "exp1_table1_annuity_comparison.csv")

    # Table-1 style annuity grid with consumption-wealth ratio (deterministic coefficients, no time series of market data)
    save_table(pd.DataFrame(rows), "exp1_annuity_grid.csv")

    # Sensitivity of the annuity to a coarse fixed-step integrator (the paper does not state its solver)
    sens = []
    for alpha in (3, 4, 10):
        for dt in (1.0, 0.5, 0.25, 0.1):
            for t, a in zip(cfg.TABLE1_TIMES, fixed_step_annuity(alpha, dt)):
                sens.append(dict(alpha=alpha, dt=dt, t=t, annuity_heun=a,
                                 paper=cfg.TABLE1_KM_ANNUITY[alpha][cfg.TABLE1_TIMES.index(t)]))
    save_table(pd.DataFrame(sens), "exp1_solver_sensitivity.csv")
    print(pd.DataFrame(checks).to_string())
    print(cmp_df.to_string())
    print(pd.DataFrame(strat).to_string())


def fixed_step_annuity(alpha: int, dt: float) -> list[float]:
    """Annuity at Table-1 times from a fixed-step Heun (RK2) integration of the reversed-time system (sensitivity only)."""
    rho = cfg.RHO
    kb = k_bar_of(alpha, rho)
    coef = np.array([ode_coefficients(k, alpha, rho, cfg.R, cfg.LAMBDA, cfg.SIGMA, cfg.DELTA) for k in range(kb)])

    def f(y: np.ndarray) -> np.ndarray:
        rg = (y[0] / (y[1] if kb > 1 else 1.0)) ** (1.0 / (rho - 1.0))
        nxt = np.append(y[1:], 1.0)
        return coef[:, 0] * y + coef[:, 1] * y * rg + coef[:, 2] * nxt * rg**rho

    y = np.ones(kb)
    targets = {round(cfg.T_HORIZON - t, 9): t for t in cfg.TABLE1_TIMES}
    out = {}
    n = int(round(cfg.T_HORIZON / dt))
    for i in range(1, n + 1):
        k1 = f(y)
        k2 = f(y + dt * k1)
        y = y + 0.5 * dt * (k1 + k2)
        s = round(i * dt, 9)
        if s in targets:
            out[targets[s]] = float((y[0] / (y[1] if kb > 1 else 1.0)) ** (1.0 / (1.0 - rho)))
    return [out[t] for t in cfg.TABLE1_TIMES]


if __name__ == "__main__":
    main()
