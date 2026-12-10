"""Experiment 7: numerical verification of the continuous-time equilibrium (Theorem 3.10, Lemma 3.9, Definition 3.2)."""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config as cfg
from src.km_ode import solve_km_system
from src.reporting import results_path, save_table
from src.verification import equilibrium_quotients, feynman_kac_check, index_moments


def run(n_paths: int) -> dict[str, pd.DataFrame]:
    index_rows, fk_rows, q_rows = [], [], []
    for alpha in cfg.EXP7_ALPHAS:
        sol = solve_km_system(alpha, cfg.RHO, cfg.R, cfg.LAMBDA, cfg.SIGMA, cfg.DELTA, cfg.T_HORIZON,
                              cfg.ODE_METHOD, cfg.ODE_RTOL, cfg.ODE_ATOL)
        pi_hat = cfg.LAMBDA / (alpha * cfg.SIGMA**2)
        perts = [(pi_hat + d, 1.0) for d in cfg.EXP7_DPI] + [(pi_hat, 1.0 + d) for d in cfg.EXP7_DC]
        for t in cfg.EXP7_T_POINTS:
            # Wealth is a GBM under (pi_hat, kappa(t) x), so Y_t(x) = x^rho Y_t(1): one simulation serves every x.
            n_steps = int(round((cfg.T_HORIZON - t) / cfg.EXP7_DT_QUAD))
            res = index_moments(sol, t, 1.0, alpha, cfg.R, cfg.LAMBDA, cfg.SIGMA, cfg.DELTA, cfg.T_HORIZON, n_paths,
                                cfg.EXP7_CHUNK, n_steps, cfg.UNIT_MC_SEED, cfg.EXP7_Z_POINTS, cfg.EXP7_TAU_POINTS)
            for x in cfg.EXP7_X_POINTS:
                for row in res["rows"]:
                    # (1/(1-alpha)) E[(Y_tau+z)^k_bar] with Y -> x^rho Y and z -> x^rho z scales by x^(rho k_bar) = x^(1-alpha)
                    sc = x ** (1.0 - alpha)
                    index_rows.append(dict(alpha=alpha, t=t, x=x, kind=row["kind"], z_over_scale=row["z"] / float(sol.annuity(t)[0]) if row["kind"] == "f" else np.nan,
                                           tau=row["tau"], mc=row["mc"] * sc, se=row["se"] * sc,
                                           closed_form=row["closed_form"] * sc))
            for x in cfg.EXP7_X_POINTS:
                fk_z = 0.5 * x ** cfg.RHO * float(sol.annuity(t)[0])
                fk = feynman_kac_check(sol, t, x, fk_z, 0.5 * t, cfg.EXP7_FK_H, alpha, cfg.R, cfg.LAMBDA, cfg.SIGMA,
                                       cfg.DELTA, n_paths, cfg.EXP7_SUBSTEPS, cfg.UNIT_MC_SEED + 1)
                fk_rows.append(dict(alpha=alpha, **fk))
                for h in cfg.EXP7_H_LIST:
                    for q in equilibrium_quotients(sol, t, x, h, perts, alpha, cfg.R, cfg.LAMBDA, cfg.SIGMA, cfg.DELTA,
                                                   n_paths, cfg.EXP7_SUBSTEPS, cfg.UNIT_MC_SEED + 2):
                        q_rows.append(dict(alpha=alpha, **q))
    return {"index": pd.DataFrame(index_rows), "fk": pd.DataFrame(fk_rows), "quot": pd.DataFrame(q_rows)}


def summarize(out: dict[str, pd.DataFrame]) -> pd.DataFrame:
    idx, fk, q = out["index"], out["fk"], out["quot"]
    idx_z = (idx.mc - idx.closed_form) / idx.se
    fk_z = (fk.mc - fk.closed_form) / fk.se
    q_ok = q.quotient + 3 * q.se >= 0
    rows = [
        dict(check="V = J (R2)", n=int((idx.kind == "J_vs_V").sum()), max_abs_z=float(idx_z[idx.kind == "J_vs_V"].abs().max()),
             max_rel_error=float(((idx.mc - idx.closed_form) / idx.closed_form.abs())[idx.kind == "J_vs_V"].abs().max())),
        dict(check="f closed form (R1)", n=int((idx.kind == "f").sum()), max_abs_z=float(idx_z[idx.kind == "f"].abs().max()),
             max_rel_error=float(((idx.mc - idx.closed_form) / idx.closed_form.abs())[idx.kind == "f"].abs().max())),
        dict(check="Feynman-Kac recursion (3.12)", n=len(fk), max_abs_z=float(fk_z.abs().max()),
             max_rel_error=float(((fk.mc - fk.closed_form) / fk.closed_form.abs()).abs().max())),
        dict(check="weak-equilibrium quotient >= 0 (R3), within 3 se", n=len(q), max_abs_z=np.nan,
             max_rel_error=np.nan, share_nonneg=float(q_ok.mean()), min_quotient=float(q.quotient.min()),
             share_strictly_positive_3se=float((q.quotient - 3 * q.se > 0).mean())),
    ]
    return pd.DataFrame(rows)


def plot(q: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    sub = q[(q.t == cfg.EXP7_T_POINTS[1]) & (q.x == 1000.0) & (q.alpha == cfg.EXP7_ALPHAS[-1])]
    for (dp, cm), g in sub.groupby(["d_pi", "c_mult"]):
        ax.errorbar(g.h, g.quotient, yerr=3 * g.se, marker="o", label=f"d_pi={dp:.2f}, c x {cm:.1f}")
    ax.set_xscale("log"); ax.set_xlabel("h (years)"); ax.set_ylabel("[J(u_hat) - J(u_h)]/h")
    ax.set_title(f"Weak-equilibrium quotient, alpha={cfg.EXP7_ALPHAS[-1]}, t={cfg.EXP7_T_POINTS[1]:g}, x=1000")
    ax.axhline(0, color="k", lw=0.5); ax.legend(fontsize=6)
    fig.tight_layout(); fig.savefig(results_path("exp7_equilibrium_quotients.png"), dpi=120)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="use the paper-scale path count")
    n_paths = cfg.EXP7_N_PATHS_PAPER if parser.parse_args().full else cfg.EXP7_N_PATHS_RUN
    out = run(n_paths)
    save_table(out["index"], "exp7_index_checks.csv")
    save_table(out["fk"], "exp7_feynman_kac.csv")
    save_table(out["quot"], "exp7_equilibrium_quotients.csv")
    summary = summarize(out)
    summary["n_paths"] = n_paths
    save_table(summary, "exp7_summary.csv")
    print(summary.to_string())
    plot(out["quot"])


if __name__ == "__main__":
    main()
