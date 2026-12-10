"""Experiment 4: KM vs EZ consumption rules - annuity-factor representation, exact-equivalence cases and the
terminal-derivative discrepancy (Online Appendix OA)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config as cfg
from src.ez import ez_annuity
from src.km_ode import solve_km_system
from src.km_vs_ez import (closed_form_residuals, power_exponents, representation_residuals,
                          terminal_derivative_gap_closed_form, terminal_derivative_gap_from_odes)
from src.reporting import results_path, save_table


def main() -> None:
    tt = np.linspace(0.0, cfg.T_HORIZON, cfg.EXP4_GRID_POINTS)
    disc, resid, gaps = [], [], []
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for lam in (cfg.LAMBDA, cfg.EXP4_LAMBDA_ZERO):
        for alpha in cfg.ALPHAS:
            args = (alpha, cfg.RHO, cfg.R, lam, cfg.SIGMA, cfg.DELTA)
            km = solve_km_system(*args, cfg.T_HORIZON, cfg.ODE_METHOD, cfg.ODE_RTOL, cfg.ODE_ATOL)
            a_km = km.annuity(tt)
            a_ez = ez_annuity(tt, *args, cfg.T_HORIZON)
            diff = a_km - a_ez
            disc.append(dict(lam=lam, alpha=alpha, k_bar=km.k_bar, max_abs_diff=float(np.max(np.abs(diff))),
                             max_rel_diff=float(np.max(np.abs(diff / a_ez))), t_at_max_abs=float(tt[np.argmax(np.abs(diff))]),
                             a_KM_0=float(a_km[0]), a_EZ_0=float(a_ez[0]), a_KM_minus_a_EZ_all_nonneg=bool(np.all(diff > -1e-6))))
            if lam == cfg.LAMBDA:
                axes[0].plot(tt, a_km, label=f"KM alpha={alpha}")
                axes[0].plot(tt, a_ez, "--", color=axes[0].lines[-1].get_color())
                axes[1].plot(tt, diff, label=f"alpha={alpha}")
            # Residuals of the KM equations under A^(k) = a_EZ^{p_k}, normalised by a_EZ^{p_k}
            p = power_exponents(alpha, cfg.RHO, km.k_bar)
            a_t = ez_annuity(tt, *args, cfg.T_HORIZON)
            res = representation_residuals(tt, *args, cfg.T_HORIZON)
            cf = closed_form_residuals(tt, *args, cfg.T_HORIZON)
            for k in range(km.k_bar):
                scale = a_t ** p[k]
                resid.append(dict(lam=lam, alpha=alpha, k=k, max_rel_residual=float(np.max(np.abs(res[k] / scale))),
                                  max_rel_dev_from_closed_form=float(np.max(np.abs((res[k] - cf[k]) / scale))),
                                  closed_form_coefficient=float(cf[k][0] / scale[0]),
                                  vanishes=bool(np.max(np.abs(res[k] / scale)) < 1e-9)))
            if lam == cfg.LAMBDA:
                h = 1e-4
                num = float((km.annuity(cfg.T_HORIZON) - km.annuity(cfg.T_HORIZON - h))[0] / h
                            - (a_t[-1] - ez_annuity(cfg.T_HORIZON - h, *args, cfg.T_HORIZON)) / h)
                gaps.append(dict(alpha=alpha,
                                 gap_closed_form=terminal_derivative_gap_closed_form(alpha, cfg.RHO, lam, cfg.SIGMA),
                                 gap_from_odes=terminal_derivative_gap_from_odes(*args),
                                 gap_numerical_one_sided=num,
                                 lambda2_over_2alpha2sigma2=lam**2 / (2 * alpha**2 * cfg.SIGMA**2)))
    axes[0].set_title("a_KM (solid) vs a_EZ (dashed), lambda=0.07"); axes[0].set_xlabel("t (years)"); axes[0].legend()
    axes[1].set_title("a_KM - a_EZ"); axes[1].set_xlabel("t (years)"); axes[1].legend()
    fig.tight_layout()
    fig.savefig(results_path("exp4_km_vs_ez.png"), dpi=120)
    d, r_, g = pd.DataFrame(disc), pd.DataFrame(resid), pd.DataFrame(gaps)
    save_table(d, "exp4_discrepancy.csv")
    save_table(r_, "exp4_residuals.csv")
    save_table(g, "exp4_terminal_gap.csv")
    print(d.to_string()); print(r_.to_string()); print(g.to_string())


if __name__ == "__main__":
    main()
