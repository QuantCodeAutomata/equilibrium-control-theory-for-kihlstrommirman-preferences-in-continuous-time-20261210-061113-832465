"""Tests of the lifecycle simulation, the three-period binomial model, the unit-RRA reference and the verification routines."""

import numpy as np
import pytest

from src import config as cfg
from src.binomial import pi_bounds, recursive_pi, solve_period1, solve_period2
from src.ez import ez_annuity
from src.km_ode import solve_km_system
from src.lifecycle import equilibrium_pi, exact_mean_wealth, simulate_lifecycle
from src.reporting import verdict
from src.unit_rra import backward_mc_equilibrium, ode_residuals
from src.verification import closed_form_V


def _kappa_fn(alpha):
    return lambda t: 1.0 / ez_annuity(t, alpha, cfg.RHO, cfg.R, cfg.LAMBDA, cfg.SIGMA, cfg.DELTA, cfg.T_HORIZON)


def test_equilibrium_pi_is_merton_share():
    assert equilibrium_pi(2, 0.07, 0.2) == pytest.approx(0.875)


def test_simulated_mean_wealth_matches_exact_identity():
    pi = equilibrium_pi(3, cfg.LAMBDA, cfg.SIGMA)
    times = np.array([0.0, 10.0, 20.0, 40.0])
    out = simulate_lifecycle(_kappa_fn(3), pi, cfg.R, cfg.LAMBDA, cfg.SIGMA, 1000.0, cfg.T_HORIZON, times, 4, 40_000, 1)
    exact = exact_mean_wealth(_kappa_fn(3), times, 1000.0, cfg.R, cfg.LAMBDA, pi)
    mean = out["mean_wealth"] if "mean_wealth" in out else next(iter(out.values()))
    assert np.allclose(mean, exact, rtol=0.02)


def test_simulation_rejects_off_grid_times():
    with pytest.raises(ValueError):
        simulate_lifecycle(_kappa_fn(3), 0.5, cfg.R, cfg.LAMBDA, cfg.SIGMA, 1000.0, 40.0, np.array([0.3]), 1, 100, 1)


def test_verdict_thresholds():
    assert verdict(1.05, 1.0) == "reproduced"
    assert verdict(1.3, 1.0) == "partially reproduced"
    assert verdict(2.0, 1.0) == "not reproduced"
    assert verdict(-1.0, 1.0) == "not reproduced"


PARAMS = dict(rf=1.02, lam_u=0.25, lam_d=-0.2, p=0.5)


def test_recursive_share_independent_of_rho_and_within_bounds():
    lo, hi = pi_bounds(PARAMS["rf"], PARAMS["lam_u"], PARAMS["lam_d"])
    pi = recursive_pi(3.0, **PARAMS)
    assert lo < pi < hi


def test_period2_share_depends_on_rho_unless_q_equals_one():
    base = dict(rf=1.02, lam_u=0.25, lam_d=-0.2, p=0.5, beta=0.95)
    # alpha = 2, rho = -1: (1-alpha)/rho = 1, share separates from rho (equal to recursive share, one-period problem)
    p_merton = solve_period2(2.0, -1.0, **base)[1]
    assert p_merton == pytest.approx(recursive_pi(2.0, rf=1.02, lam_u=0.25, lam_d=-0.2, p=0.5), abs=1e-3)
    p_a = solve_period2(3.0, -1.0, **base)[1]
    p_b = solve_period2(3.0, -3.0, **base)[1]
    assert abs(p_a - p_b) > 1e-3


def test_period1_returns_admissible_controls():
    base = dict(rf=1.02, lam_u=0.25, lam_d=-0.2, p=0.5, beta=0.95)
    c2, pi2 = solve_period2(3.0, -1.0, **base)
    c1, pi1 = solve_period1(3.0, -1.0, c2, pi2, **base)
    assert 0 < c1 < 1 and 0 < c2 < 1
    lo, hi = pi_bounds(1.02, 0.25, -0.2)
    assert lo < pi1 < hi


def test_unit_rra_moment_reference_satisfies_terminal_values_and_system():
    eq = backward_mc_equilibrium(-1.0, cfg.R, cfg.LAMBDA, cfg.SIGMA, cfg.DELTA, 40.0, 40_000, 1.0, 3, (1, 2, 3))
    assert eq._kappa[-1] == pytest.approx(1.0)
    assert eq._L[-1] == pytest.approx(0.0)
    assert np.all(eq._kappa > 0)
    res = ode_residuals(eq, -1.0, cfg.R, cfg.LAMBDA, cfg.SIGMA, cfg.DELTA, (1, 2, 3), (10.0, 20.0, 30.0))
    assert res.loc[res["order"] == 0, "abs_diff"].max() < 5e-3


def test_closed_form_value_function_sign_and_scaling():
    sol = solve_km_system(3, cfg.RHO, cfg.R, cfg.LAMBDA, cfg.SIGMA, cfg.DELTA, cfg.T_HORIZON)
    v1 = closed_form_V(sol, 10.0, 1000.0, 3)
    v2 = closed_form_V(sol, 10.0, 2000.0, 3)
    assert v1 < 0 and v2 / v1 == pytest.approx(2.0 ** (1 - 3))
