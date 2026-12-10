"""Tests of the KM ODE system (4.11), the EZ closed form and the KM-vs-EZ identities."""

import numpy as np
import pytest

from src import config as cfg
from src.ez import ez_annuity, ez_nu
from src.km_ode import check_positivity_and_ordering, k_bar_of, prop47_constant, solve_km_system
from src.km_vs_ez import (closed_form_residuals, representation_residuals, terminal_derivative_gap_closed_form,
                          terminal_derivative_gap_from_odes)

ARGS = (cfg.RHO, cfg.R, cfg.LAMBDA, cfg.SIGMA, cfg.DELTA)


def _solve(alpha, lam=cfg.LAMBDA):
    return solve_km_system(alpha, cfg.RHO, cfg.R, lam, cfg.SIGMA, cfg.DELTA, cfg.T_HORIZON)


@pytest.mark.parametrize("alpha,kbar", [(2, 1), (3, 2), (4, 3), (10, 9)])
def test_k_bar_termination(alpha, kbar):
    assert k_bar_of(alpha, -1.0) == kbar


def test_k_bar_rejects_non_integer():
    with pytest.raises(ValueError):
        k_bar_of(2.5, -1.0)


@pytest.mark.parametrize("alpha", cfg.ALPHAS)
def test_proposition_47_constants(alpha):
    c = prop47_constant(alpha - 2, alpha, cfg.R, cfg.LAMBDA, cfg.SIGMA, cfg.DELTA)
    assert c < 2
    assert c == pytest.approx(cfg.PROP47_C_EXPECTED[alpha], abs=6e-5)


@pytest.mark.parametrize("alpha", cfg.ALPHAS)
def test_positivity_ordering_and_terminal_condition(alpha):
    sol = _solve(alpha)
    chk = check_positivity_and_ordering(sol)
    assert chk["positive"] and chk["ordered"]
    assert np.allclose(sol.coefficients(cfg.T_HORIZON), 1.0, atol=1e-9)
    assert np.allclose(sol.coefficients(0.0)[-1], 1.0)


@pytest.mark.parametrize("alpha", cfg.ALPHAS)
def test_annuity_matches_table1(alpha):
    sol = _solve(alpha)
    got = sol.annuity(np.array(cfg.TABLE1_TIMES))
    assert np.allclose(got, cfg.TABLE1_KM_ANNUITY[alpha], rtol=0.02)
    assert sol.annuity(0.0) == pytest.approx(cfg.FIG1_ANNUITY_T0[alpha], rel=0.01)
    assert np.all(np.diff(sol.annuity(np.linspace(0, cfg.T_HORIZON, 81))) < 0)
    assert sol.annuity(cfg.T_HORIZON) == pytest.approx(1.0)


def test_alpha2_is_merton_with_unit_A1():
    sol = _solve(2)
    t = np.linspace(0, cfg.T_HORIZON, 50)
    assert np.allclose(sol.coefficients(t)[1], 1.0)
    a_ez = ez_annuity(t, 2, cfg.RHO, cfg.R, cfg.LAMBDA, cfg.SIGMA, cfg.DELTA, cfg.T_HORIZON)
    assert np.allclose(sol.annuity(t), a_ez, rtol=1e-7)


def test_ez_closed_form_terminal_and_ode():
    alpha = 3
    nu = ez_nu(alpha, *ARGS)
    t = np.linspace(0, cfg.T_HORIZON, 401)
    a = ez_annuity(t, alpha, *ARGS, cfg.T_HORIZON)
    assert a[-1] == pytest.approx(1.0)
    da = np.gradient(a, t)
    assert np.allclose(da[2:-2], (nu * a - 1)[2:-2], atol=1e-3)
    assert nu == pytest.approx(cfg.DELTA / 2 + 0.5 * (cfg.R + cfg.LAMBDA**2 / (2 * alpha * cfg.SIGMA**2)))


def test_km_equals_ez_when_lambda_zero():
    t = np.linspace(0, cfg.T_HORIZON, 41)
    for alpha in (3, 4):
        sol = _solve(alpha, lam=0.0)
        a_ez = ez_annuity(t, alpha, cfg.RHO, cfg.R, 0.0, cfg.SIGMA, cfg.DELTA, cfg.T_HORIZON)
        assert np.allclose(sol.annuity(t), a_ez, rtol=1e-7)


def test_km_differs_from_ez_when_lambda_positive():
    t = np.linspace(0, cfg.T_HORIZON, 41)
    sol = _solve(3)
    a_ez = ez_annuity(t, 3, *ARGS, cfg.T_HORIZON)
    diff = np.max(np.abs(sol.annuity(t) - a_ez))
    assert 1e-3 < diff < 1.0


def test_residuals_match_closed_form_and_vanish_cases():
    t = np.linspace(0, cfg.T_HORIZON, 21)
    res = representation_residuals(t, 4, *ARGS, cfg.T_HORIZON)
    cf = closed_form_residuals(t, 4, *ARGS, cfg.T_HORIZON)
    assert np.allclose(res, cf, atol=1e-6)
    assert np.allclose(res[0], 0.0, atol=1e-6)
    assert np.max(np.abs(res[1])) > 1e-6
    res0 = representation_residuals(t, 4, cfg.RHO, cfg.R, 0.0, cfg.SIGMA, cfg.DELTA, cfg.T_HORIZON)
    assert np.allclose(res0, 0.0, atol=1e-6)
    res2 = representation_residuals(t, 2, *ARGS, cfg.T_HORIZON)
    assert np.allclose(res2, 0.0, atol=1e-6)


@pytest.mark.parametrize("alpha", (2, 3, 4, 10))
def test_terminal_derivative_gap(alpha):
    cf = terminal_derivative_gap_closed_form(alpha, cfg.RHO, cfg.LAMBDA, cfg.SIGMA)
    ode = terminal_derivative_gap_from_odes(alpha, cfg.RHO, cfg.R, cfg.LAMBDA, cfg.SIGMA, cfg.DELTA)
    assert ode == pytest.approx(cf, abs=1e-12)
    if alpha == 2:
        assert cf == 0.0
    else:
        assert cf < 0
