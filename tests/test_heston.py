"""Tests of the Heston PDE systems (Section 5, Online Appendix OB)."""

import numpy as np
import pytest

from src import config as cfg
from src.ez import ez_annuity
from src.heston import feller_satisfied, k2_const, solve_ez_heston, solve_km_heston
from src.km_ode import solve_km_system

P = dict(r=0.02, lam=1.75, kappa=3.0, theta=0.04, xi=0.4, corr=-0.7, delta=0.01)
T, NU_MAX, N_NU = 10.0, 0.3, 61


def _pair(alpha, rho, **over):
    p = {**P, **over}
    args = (alpha, rho, p["r"], p["lam"], p["kappa"], p["theta"], p["xi"], p["corr"], p["delta"], T, NU_MAX, N_NU)
    return solve_km_heston(*args), solve_ez_heston(*args)


def test_feller_and_k2():
    assert feller_satisfied(cfg.HESTON_KAPPA, cfg.HESTON_THETA, cfg.HESTON_XI)
    assert not feller_satisfied(1.0, 0.01, 0.5)
    assert k2_const(3.0, 0.0) == pytest.approx(1.0)
    assert k2_const(3.0, -0.5) == pytest.approx(3.0 / (3.0 - 2.0 * 0.25))


@pytest.mark.parametrize("alpha", (2, 3, 4))
def test_black_scholes_limit(alpha):
    """kappa = xi = 0 at fixed variance reproduces the Black-Scholes KM ODE and the EZ closed form."""
    km, ez = _pair(alpha, -1.0, kappa=0.0, xi=0.0)
    j = 12
    sigma = 1.0
    lam_bs = P["lam"] * np.sqrt(km.nu[j])
    bs = solve_km_system(alpha, -1.0, P["r"], lam_bs, sigma, P["delta"], T)
    a_ez = ez_annuity(np.array([0.0]), alpha, -1.0, P["r"], lam_bs, sigma, P["delta"], T)[0]
    assert 1.0 / km.cons_ratio(0.0)[j] == pytest.approx(bs.annuity(0.0), rel=1e-5)
    assert ez.annuity(0.0)[j] == pytest.approx(a_ez, rel=1e-5)
    assert km.pi_hat(0.0)[j] == pytest.approx(P["lam"] / alpha, rel=1e-6)


def test_terminal_conditions_and_positivity():
    km, ez = _pair(3, -1.0)
    assert np.allclose(km.B(T), 1.0)
    assert np.allclose(ez.annuity(T), 1.0, atol=1e-8)
    for t in (0.0, 5.0):
        assert km.B(t).min() > 0
        assert ez.g(t).min() > 0


def test_merton_case_coincides():
    """1 - alpha = rho: KM and EZ strategies coincide."""
    km, ez = _pair(3, -2.0)
    inner = slice(1, -1)
    assert np.max(np.abs(km.pi_hat(0.0) - ez.pi_star(0.0))[inner]) < 5e-4
    assert np.max(np.abs(km.cons_ratio(0.0) / ez.cons_ratio(0.0) - 1)[inner]) < 5e-4


def test_zero_correlation_gives_myopic_rule_for_both():
    km, ez = _pair(3, -1.0, corr=0.0)
    assert np.allclose(km.pi_hat(0.0), P["lam"] / 3)
    assert np.allclose(ez.pi_star(0.0), P["lam"] / 3)


def test_general_case_differs_and_depends_on_rho():
    km1, ez1 = _pair(3, -1.0)
    km2, _ = _pair(3, -0.5)
    j = 8
    assert abs(km1.pi_hat(0.0)[j] - ez1.pi_star(0.0)[j]) > 1e-5
    assert abs(km1.pi_hat(0.0)[j] - km2.pi_hat(0.0)[j]) > 1e-5
    assert km1.pi_hat(0.0)[j] > P["lam"] / 3  # negative correlation: positive hedging demand
