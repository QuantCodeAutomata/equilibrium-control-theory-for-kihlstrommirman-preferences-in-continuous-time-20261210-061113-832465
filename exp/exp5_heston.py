"""Experiment 5: candidate KM equilibrium strategies under the Heston model and comparison with Epstein-Zin
(Section 5, Online Appendix OB)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config as cfg
from src.heston import feller_satisfied, solve_ez_heston, solve_km_heston
from src.reporting import results_path, save_table


def _solve_pair(alpha: float, rho: float, **over) -> tuple:
    p = dict(r=cfg.HESTON_R, lam=cfg.HESTON_LAMBDA, kappa=cfg.HESTON_KAPPA, theta=cfg.HESTON_THETA, xi=cfg.HESTON_XI,
             corr=cfg.HESTON_CORR, delta=cfg.HESTON_DELTA)
    p.update(over)
    args = (alpha, rho, p["r"], p["lam"], p["kappa"], p["theta"], p["xi"], p["corr"], p["delta"], cfg.HESTON_T,
            cfg.HESTON_NU_MAX, cfg.HESTON_N_NU, cfg.HESTON_RTOL, cfg.HESTON_ATOL)
    return solve_km_heston(*args), solve_ez_heston(*args), p


def _row(label: str, alpha: float, rho: float, **over) -> dict:
    km, ez, p = _solve_pair(alpha, rho, **over)
    j = int(np.argmin(np.abs(km.nu - cfg.HESTON_THETA)))
    inner = slice(1, -1)  # exclude the two boundary nodes of the variance grid
    out = dict(case=label, alpha=alpha, rho=rho, corr=p["corr"], xi=p["xi"], k_bar=km.k_bar, nu_ref=float(km.nu[j]))
    for t in (0.0, cfg.HESTON_T / 2):
        pk, pe = km.pi_hat(t), ez.pi_star(t)
        ck, ce = km.cons_ratio(t), ez.cons_ratio(t)
        tag = f"t{t:g}"
        out[f"pi_KM_{tag}"] = float(pk[j])
        out[f"pi_EZ_{tag}"] = float(pe[j])
        out[f"pi_myopic_{tag}"] = p["lam"] / alpha
        out[f"max_abs_pi_diff_{tag}"] = float(np.max(np.abs(pk - pe)[inner]))
        out[f"kappa_KM_{tag}"] = float(ck[j])
        out[f"kappa_EZ_{tag}"] = float(ce[j])
        out[f"max_rel_cons_diff_{tag}"] = float(np.max(np.abs(ck / ce - 1.0)[inner]))
    out["min_B"] = float(min(km.B(t)[: km.k_bar].min() for t in np.linspace(0.0, cfg.HESTON_T, 11)))
    return out


def main() -> None:
    assert feller_satisfied(cfg.HESTON_KAPPA, cfg.HESTON_THETA, cfg.HESTON_XI)
    rows = []
    for a in cfg.HESTON_ALPHAS_MAIN:
        rows.append(_row("main rho=-1", a, -1.0))
    for rho in cfg.HESTON_RHOS:
        rows.append(_row("rho sensitivity", cfg.HESTON_ALPHA, rho))
    a0 = cfg.HESTON_ALPHAS_MAIN[1]
    rows.append(_row("corr=0", a0, -1.0, corr=0.0))
    rows.append(_row("xi->0", a0, -1.0, xi=1e-8))
    table = pd.DataFrame(rows)
    save_table(table, "exp5_heston_comparison.csv")
    print(table.T.to_string())

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for rho in cfg.HESTON_RHOS:
        km, ez, _ = _solve_pair(cfg.HESTON_ALPHA, rho)
        axes[0].plot(km.nu, km.pi_hat(0.0), label=f"KM rho={rho:g}")
    axes[0].plot(km.nu, ez.pi_star(0.0), "k--", label="EZ")
    axes[0].set(xlabel="variance nu", ylabel="risky share at t=0", title=f"Heston: pi(0, nu), alpha={cfg.HESTON_ALPHA}")
    axes[0].legend()
    km, ez, _ = _solve_pair(cfg.HESTON_ALPHAS_MAIN[1], -1.0)
    axes[1].plot(km.nu, km.pi_hat(0.0) - ez.pi_star(0.0), label=f"alpha={cfg.HESTON_ALPHAS_MAIN[1]}, rho=-1")
    axes[1].set(xlabel="variance nu", ylabel="pi_KM - pi_EZ at t=0", title="KM minus EZ risky share")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(results_path("exp5_heston_strategies.png"), dpi=130)


if __name__ == "__main__":
    main()
