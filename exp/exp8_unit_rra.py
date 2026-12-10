"""Experiment 8: unit relative risk aversion (alpha = 1), logarithmic transform of the CES index (Online Appendix OC.2)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config as cfg
from src.reporting import results_path, save_table
from src.unit_rra import backward_mc_equilibrium, ode_residuals, simulate_value_check, solve_unit_rra

TIMES = np.arange(0.0, cfg.UNIT_T + 1e-9, cfg.GRID_STEP)


def _solve(K: int, closure: str):
    return solve_unit_rra(K, closure, cfg.UNIT_RHO, cfg.UNIT_R, cfg.UNIT_LAMBDA, cfg.UNIT_SIGMA, cfg.UNIT_DELTA, cfg.UNIT_T)


def truncation_study() -> tuple[pd.DataFrame, dict]:
    """Annuity 1/kappa(t) = (B1)^{-1/(1-rho)} and L(0) per (closure, K); failures are recorded, not hidden."""
    rows, sols = [], {}
    for closure in cfg.UNIT_CLOSURES:
        for K in cfg.UNIT_K_LIST:
            row = dict(closure=closure, K=K)
            try:
                sol = _solve(K, closure)
                b1 = sol.B1(np.linspace(0, cfg.UNIT_T, 801))
                for t in TIMES:
                    row[f"annuity_t{t:g}"] = float(1.0 / sol.kappa(t)[0])
                row.update(L_0=float(sol.L(0.0)[0]), B1_min=float(b1.min()), B1_positive=bool(b1.min() > 0),
                           B1_monotone_in_t=bool(np.all(np.diff(b1) >= -1e-12)), status="ok")
                sols[(closure, K)] = sol
            except RuntimeError as err:
                row.update(status=f"failed: {err}")
            rows.append(row)
    return pd.DataFrame(rows), sols


def monte_carlo_check(sol) -> pd.DataFrame:
    rows = []
    for t in cfg.UNIT_MC_POINTS:
        if t >= cfg.UNIT_T:
            continue
        for x in cfg.UNIT_MC_X_POINTS:
            mc = simulate_value_check(sol, t, x, cfg.UNIT_MC_PATHS, cfg.UNIT_MC_DT, cfg.UNIT_MC_SEED)
            v = float(np.log(x) + sol.L(t)[0])
            rows.append(dict(t=t, x=x, V_ode=v, V_mc=mc["mean"], se=mc["se"], diff=mc["mean"] - v,
                             z=(mc["mean"] - v) / mc["se"], Y_min=mc["y_min"], E_Y_inv=mc["moment_m1"],
                             E_Y_inv2=mc["moment_m2"]))
    return pd.DataFrame(rows)


def closure_dependence(sols: dict) -> pd.DataFrame:
    """MC value error at t = 0 for every solved truncation: isolates whether the ODE/MC gap is a truncation effect."""
    rows = []
    for (closure, K), sol in sols.items():
        mc = simulate_value_check(sol, 0.0, cfg.X0, cfg.UNIT_MC_PATHS, cfg.UNIT_MC_DT, cfg.UNIT_MC_SEED)
        v = float(np.log(cfg.X0) + sol.L(0.0)[0])
        rows.append(dict(closure=closure, K=K, V_ode=v, V_mc=mc["mean"], se=mc["se"], diff=mc["mean"] - v))
    return pd.DataFrame(rows)


def moment_reference() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Untruncated equilibrium via the moment representation B^(k)(t) = E[Y^{-k}] (rho = -1): annuity tables, ODE residuals, MC value check."""
    rows, res, checks = [], [], []
    for seed in cfg.UNIT_REF_SEEDS:
        eq = backward_mc_equilibrium(cfg.UNIT_RHO, cfg.UNIT_R, cfg.UNIT_LAMBDA, cfg.UNIT_SIGMA, cfg.UNIT_DELTA, cfg.UNIT_T,
                                     cfg.UNIT_REF_PATHS, cfg.UNIT_REF_STEP, seed, cfg.UNIT_REF_ORDERS)
        row = dict(seed=seed)
        for t in TIMES:
            row[f"annuity_t{t:g}"] = float(1.0 / eq.kappa(t)[0])
        row["L_0"] = float(eq.L(0.0)[0])
        rows.append(row)
        r = ode_residuals(eq, cfg.UNIT_RHO, cfg.UNIT_R, cfg.UNIT_LAMBDA, cfg.UNIT_SIGMA, cfg.UNIT_DELTA,
                          cfg.UNIT_REF_ORDERS, cfg.UNIT_REF_CHECK_TIMES)
        r.insert(0, "seed", seed)
        res.append(r)
        for t in cfg.UNIT_MC_POINTS:
            if t >= cfg.UNIT_T:
                continue
            mc = simulate_value_check(eq, t, cfg.X0, cfg.UNIT_MC_PATHS, cfg.UNIT_MC_DT, cfg.UNIT_MC_SEED)
            v = float(np.log(cfg.X0) + eq.L(t)[0])
            checks.append(dict(seed=seed, t=t, V_ref=v, V_mc=mc["mean"], se=mc["se"], z=(mc["mean"] - v) / mc["se"],
                               Y_min=mc["y_min"], E_Y_inv=mc["moment_m1"], E_Y_inv2=mc["moment_m2"]))
    return pd.DataFrame(rows), pd.concat(res, ignore_index=True), pd.DataFrame(checks)


def main() -> None:
    ref, resid, ref_check = moment_reference()
    save_table(ref, "exp8_moment_reference.csv")
    save_table(resid, "exp8_moment_reference_ode_residuals.csv")
    save_table(ref_check, "exp8_moment_reference_value_check.csv")
    print(ref.round(4).to_string()); print(resid.round(4).to_string()); print(ref_check.round(4).to_string())

    study, sols = truncation_study()
    save_table(study, "exp8_truncation_study.csv")
    print(study.round(4).to_string())
    key = (cfg.UNIT_MC_CLOSURE, cfg.UNIT_MC_K)
    if key not in sols:
        raise RuntimeError(f"selected truncation {key} did not solve")
    mc = monte_carlo_check(sols[key])
    save_table(mc, "exp8_value_check.csv")
    print(mc.round(4).to_string())

    dep = closure_dependence(sols)
    save_table(dep, "exp8_closure_dependence.csv")
    print(dep.round(4).to_string())
    fig, ax = plt.subplots(figsize=(7, 4))
    tt = np.linspace(0, cfg.UNIT_T, 400)
    for (closure, K), sol in sols.items():
        ax.plot(tt, 1.0 / sol.kappa(tt), label=f"{closure}, K={K}")
    ax.set_xlabel("t (years)"); ax.set_ylabel("annuity 1/kappa(t)"); ax.set_yscale("log")
    ax.set_title("alpha = 1: annuity factor of the truncated systems"); ax.legend(fontsize=6, ncol=2)
    fig.tight_layout(); fig.savefig(results_path("exp8_unit_rra_annuity.png"), dpi=120)


if __name__ == "__main__":
    main()
