"""Experiment 6: three-period binomial model - dependence of the KM equilibrium risky share on risk aversion and EIS
(Online Appendix OA, Remark OA.1)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config as cfg
from src.binomial import recursive_pi, solve_period1, solve_period2
from src.reporting import results_path, save_table


def main() -> None:
    args = (cfg.BIN_RF, cfg.BIN_LAMBDA_U, cfg.BIN_LAMBDA_D, cfg.BIN_P)
    rows = []
    for alpha in cfg.BIN_ALPHAS:
        pi_rec = recursive_pi(alpha, *args, cfg.BIN_PI_GRID)
        for rho in cfg.BIN_RHOS:
            c2, pi2 = solve_period2(alpha, rho, *args, cfg.BIN_BETA, cfg.BIN_PI_GRID)
            c1, pi1 = solve_period1(alpha, rho, c2, pi2, *args, cfg.BIN_BETA, cfg.BIN_PI_GRID)
            rows.append(dict(alpha=alpha, rho=rho, q=(1 - alpha) / rho, c2=c2, pi2=pi2, c1=c1, pi1=pi1,
                             pi_recursive=pi_rec, pi2_minus_rec=pi2 - pi_rec, pi1_minus_rec=pi1 - pi_rec,
                             separable_case=abs((1 - alpha) / rho - 1.0) < 1e-12))
    df = pd.DataFrame(rows)
    save_table(df, "exp6_binomial_shares.csv")

    summary = []
    for alpha, g in df.groupby("alpha"):
        summary.append(dict(alpha=alpha, pi2_range_over_rho=g.pi2.max() - g.pi2.min(),
                            pi1_range_over_rho=g.pi1.max() - g.pi1.min(), pi_recursive=g.pi_recursive.iloc[0]))
    for rho, g in df.groupby("rho"):
        summary.append(dict(rho=rho, pi2_range_over_alpha=g.pi2.max() - g.pi2.min(),
                            pi1_range_over_alpha=g.pi1.max() - g.pi1.min()))
    save_table(pd.DataFrame(summary), "exp6_binomial_summary.csv")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    for ax, col, ttl in zip(axes, ["pi2", "pi1", "pi1_minus_rec"], ["pi_2* (KM)", "pi_1* (KM)", "pi_1* - pi* (recursive)"]):
        piv = df.pivot(index="alpha", columns="rho", values=col)
        im = ax.imshow(piv.values, origin="lower", aspect="auto")
        ax.set_xticks(range(len(piv.columns)), [f"{x:g}" for x in piv.columns]); ax.set_xlabel("rho")
        ax.set_yticks(range(len(piv.index)), [f"{x:g}" for x in piv.index]); ax.set_ylabel("alpha")
        for (i, j), v in np.ndenumerate(piv.values):
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", color="w", fontsize=8)
        ax.set_title(ttl); fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(results_path("exp6_binomial_heatmaps.png"), dpi=120)
    print(df.round(4).to_string()); print(pd.DataFrame(summary).round(4).to_string())


if __name__ == "__main__":
    main()
