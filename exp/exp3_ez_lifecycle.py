"""Experiment 3: Epstein-Zin lifecycle benchmark with closed-form consumption rule (Section 4.1, Figure 1 right column,
Table 1 EZ panel)."""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config as cfg
from src.ez import ez_annuity, ez_nu
from src.km_ode import solve_km_system
from src.lifecycle import equilibrium_pi, simulate_lifecycle, table1_rows
from src.reporting import results_path, save_table, verdict


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="use the paper's number of paths")
    n_paths = cfg.N_PATHS_PAPER if parser.parse_args().full else cfg.N_PATHS_RUN
    grid = np.arange(0.0, cfg.T_HORIZON + 1e-9, cfg.GRID_STEP)
    rows, checks, res = [], [], {}
    for alpha in cfg.ALPHAS:
        def kappa(t: np.ndarray, a: int = alpha) -> np.ndarray:
            return 1.0 / ez_annuity(t, a, cfg.RHO, cfg.R, cfg.LAMBDA, cfg.SIGMA, cfg.DELTA, cfg.T_HORIZON)

        pi = equilibrium_pi(alpha, cfg.LAMBDA, cfg.SIGMA)
        out = simulate_lifecycle(kappa, pi, cfg.R, cfg.LAMBDA, cfg.SIGMA, cfg.X0, cfg.T_HORIZON, grid,
                                 cfg.STEPS_PER_YEAR, n_paths, cfg.MC_SEED, cfg.KAPPA_QUAD_NODES)
        res[alpha] = out
        rows += table1_rows(out, alpha, cfg.TABLE1_TIMES, cfg.TABLE1_EZ_CONS[alpha], cfg.TABLE1_EZ_WEALTH[alpha],
                            cfg.TABLE1_EZ_ANNUITY[alpha])
        # a(T) = 1 and ODE a' = nu a - 1 (central differences on a fine grid)
        tt = np.linspace(0, cfg.T_HORIZON, 4001)
        a = ez_annuity(tt, alpha, cfg.RHO, cfg.R, cfg.LAMBDA, cfg.SIGMA, cfg.DELTA, cfg.T_HORIZON)
        nu = ez_nu(alpha, cfg.RHO, cfg.R, cfg.LAMBDA, cfg.SIGMA, cfg.DELTA)
        ode_res = np.max(np.abs(np.gradient(a, tt, edge_order=2)[2:-2] - (nu * a - 1)[2:-2]))
        km = solve_km_system(alpha, cfg.RHO, cfg.R, cfg.LAMBDA, cfg.SIGMA, cfg.DELTA, cfg.T_HORIZON,
                             cfg.ODE_METHOD, cfg.ODE_RTOL, cfg.ODE_ATOL)
        checks.append(dict(alpha=alpha, nu=nu, a_T=float(a[-1]), a_0=float(a[0]), ode_residual_max=float(ode_res),
                           max_abs_diff_vs_KM_annuity=float(np.max(np.abs(a - km.annuity(tt)))),
                           max_rel_diff_vs_KM_annuity=float(np.max(np.abs(a / km.annuity(tt) - 1)))))
    df = pd.DataFrame(rows)
    for col, pcol in (("mean_cons", "paper_cons"), ("mean_wealth", "paper_wealth"), ("annuity", "paper_annuity")):
        df[f"rel_diff_{col}"] = (df[col] - df[pcol]) / df[pcol]
        df[f"verdict_{col}"] = [verdict(x, y) for x, y in zip(df[col], df[pcol])]
    df["z_wealth_vs_exact"] = (df["mean_wealth"] - df["exact_wealth"]) / df["se_wealth"].replace(0, np.nan)
    save_table(df, "exp3_ez_table1.csv")
    save_table(pd.DataFrame(checks), "exp3_ez_checks.csv")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for alpha, out in res.items():
        axes[0].plot(out["times"], out["mean_cons"], marker="o", label=f"alpha={alpha}")
        axes[1].plot(out["times"], 1.0 / out["kappa"], marker="o", label=f"alpha={alpha}")
        axes[2].plot(out["times"], out["mean_wealth"], marker="o", label=f"alpha={alpha}")
    for ax, ttl in zip(axes, ["Average consumption", "Annuity demand", "Average wealth"]):
        ax.set_title(ttl + " (EZ)"); ax.set_xlabel("t (years)"); ax.legend()
    fig.tight_layout()
    fig.savefig(results_path("exp3_ez_lifecycle.png"), dpi=120)
    print(pd.DataFrame(checks).to_string())
    print(df[["alpha", "t", "mean_cons", "paper_cons", "mean_wealth", "paper_wealth", "annuity", "paper_annuity"]].to_string())


if __name__ == "__main__":
    main()
