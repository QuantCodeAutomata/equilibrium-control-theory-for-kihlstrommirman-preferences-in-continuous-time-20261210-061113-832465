"""Experiment 2: Monte Carlo lifecycle of average consumption, annuity demand and wealth under KM equilibrium
strategies (Section 4.1, Figure 1 left column, Table 1 KM panel)."""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config as cfg
from src.km_ode import solve_km_system
from src.lifecycle import equilibrium_pi, simulate_lifecycle, table1_rows
from src.reporting import results_path, save_table, verdict


def run(n_paths: int, seed: int, steps: int, alphas=cfg.ALPHAS) -> dict[int, dict]:
    """Simulate the KM equilibrium lifecycle for each alpha on the grid t = 0, 5, ..., 40."""
    grid = np.arange(0.0, cfg.T_HORIZON + 1e-9, cfg.GRID_STEP)
    out = {}
    for alpha in alphas:
        sol = solve_km_system(alpha, cfg.RHO, cfg.R, cfg.LAMBDA, cfg.SIGMA, cfg.DELTA, cfg.T_HORIZON,
                              cfg.ODE_METHOD, cfg.ODE_RTOL, cfg.ODE_ATOL)
        pi = equilibrium_pi(alpha, cfg.LAMBDA, cfg.SIGMA)
        out[alpha] = simulate_lifecycle(sol.kappa, pi, cfg.R, cfg.LAMBDA, cfg.SIGMA, cfg.X0, cfg.T_HORIZON, grid,
                                        steps, n_paths, seed, cfg.KAPPA_QUAD_NODES)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="use the paper's number of paths")
    n_paths = cfg.N_PATHS_PAPER if parser.parse_args().full else cfg.N_PATHS_RUN
    res = run(n_paths, cfg.MC_SEED, cfg.STEPS_PER_YEAR)

    rows, comp = [], []
    for alpha, out in res.items():
        rows += table1_rows(out, alpha, cfg.TABLE1_TIMES, cfg.TABLE1_KM_CONS[alpha], cfg.TABLE1_KM_WEALTH[alpha],
                            cfg.TABLE1_KM_ANNUITY[alpha])
    df = pd.DataFrame(rows)
    for col, pcol in (("mean_cons", "paper_cons"), ("mean_wealth", "paper_wealth"), ("annuity", "paper_annuity")):
        df[f"rel_diff_{col}"] = (df[col] - df[pcol]) / df[pcol]
        df[f"verdict_{col}"] = [verdict(a, b) for a, b in zip(df[col], df[pcol])]
    df["z_wealth_vs_exact"] = (df["mean_wealth"] - df["exact_wealth"]) / df["se_wealth"].replace(0, np.nan)
    save_table(df, "exp2_km_table1.csv")

    # Robustness: other seeds and a finer time grid (alpha-wise summary of the E[X] spread at t = 25, 35)
    rob = []
    for seed in cfg.ROBUSTNESS_SEEDS:
        for alpha, out in run(n_paths, seed, cfg.STEPS_PER_YEAR).items():
            for t in (25.0, 35.0):
                i = int(np.argmin(np.abs(out["times"] - t)))
                rob.append(dict(setting=f"seed={seed}, steps/yr={cfg.STEPS_PER_YEAR}", alpha=alpha, t=t,
                                mean_cons=out["mean_cons"][i], mean_wealth=out["mean_wealth"][i]))
    for alpha, out in run(n_paths, cfg.MC_SEED, cfg.ROBUSTNESS_STEPS_PER_YEAR).items():
        for t in (25.0, 35.0):
            i = int(np.argmin(np.abs(out["times"] - t)))
            rob.append(dict(setting=f"seed={cfg.MC_SEED}, steps/yr={cfg.ROBUSTNESS_STEPS_PER_YEAR}", alpha=alpha,
                            t=t, mean_cons=out["mean_cons"][i], mean_wealth=out["mean_wealth"][i]))
    save_table(pd.DataFrame(rob), "exp2_km_robustness.csv")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for alpha, out in res.items():
        axes[0].plot(out["times"], out["mean_cons"], marker="o", label=f"alpha={alpha}")
        axes[1].plot(out["times"], 1.0 / out["kappa"], marker="o", label=f"alpha={alpha}")
        axes[2].plot(out["times"], out["mean_wealth"], marker="o", label=f"alpha={alpha}")
    for ax, ttl in zip(axes, ["Average consumption", "Annuity demand", "Average wealth"]):
        ax.set_title(ttl + " (KM)"); ax.set_xlabel("t (years)"); ax.legend()
    fig.tight_layout()
    fig.savefig(results_path("exp2_km_lifecycle.png"), dpi=120)
    print(df[["alpha", "t", "mean_cons", "paper_cons", "mean_wealth", "paper_wealth", "annuity", "paper_annuity"]].to_string())
    print(pd.DataFrame(rob).groupby(["setting", "alpha"]).mean(numeric_only=True).to_string())


if __name__ == "__main__":
    main()
