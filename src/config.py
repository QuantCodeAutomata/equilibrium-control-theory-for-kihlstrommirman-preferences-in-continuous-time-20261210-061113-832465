"""All experiment parameters (module-level constants only)."""

# ---------------------------------------------------------------- common (Section 4.1, Figure 1 caption)
R = 0.02  # risk-free rate, per year (Section 4.1)
LAMBDA = 0.07  # market price of risk parameter lambda (excess drift), per year (Section 4.1)
SIGMA = 0.2  # stock volatility, per year (Section 4.1)
DELTA = 0.01  # exponential discount rate, per year (Section 4.1)
RHO = -1.0  # CES parameter rho; EIS = 1/(1-rho) = 0.5 (Section 4.1)
T_HORIZON = 40.0  # investment horizon, years (Section 4.1)
X0 = 1000.0  # initial wealth, dollars (Figure 1 caption)
ALPHAS = (2, 3, 4, 10)  # relative risk aversion levels, k_bar = alpha - 1 (Section 4.1)
GRID_STEP = 5.0  # spacing of the reporting grid t = 0, 5, ..., 40, years (Table 1)
ODE_METHOD = "DOP853"  # ODE solver, not specified in the paper
ODE_RTOL = 1e-10  # relative tolerance of the ODE solver, not specified in the paper
ODE_ATOL = 1e-10  # absolute tolerance of the ODE solver, not specified in the paper

# ---------------------------------------------------------------- Table 1 reference values (annuity rows and KM / EZ panels)
TABLE1_TIMES = (5.0, 15.0, 25.0, 35.0)  # observation times of Table 1, years
TABLE1_KM_ANNUITY = {  # KM annuity at t = 5/15/25/35 (Table 1)
    2: (21.92, 18.00, 12.69, 5.50),
    3: (23.9, 19.22, 13.20, 5.51),
    4: (24.93, 19.83, 13.47, 5.55),
    10: (26.69, 20.86, 13.91, 5.62),
}
TABLE1_KM_CONS = {  # KM E[c] at t = 5/15/25/35 (Table 1)
    2: (54.96, 91.46, 152.21, 253.32),
    3: (46.34, 66.89, 96.47, 139.76),
    4: (42.62, 57.01, 76.25, 102.39),
    10: (36.81, 42.74, 49.63, 57.74),
}
TABLE1_KM_WEALTH = {  # KM E[X] at t = 5/15/25/35 (Table 1)
    2: (1204.48, 1645.97, 1931.22, 1392.99),
    3: (1107.96, 1285.54, 1273.87, 770.31),
    4: (1062.32, 1130.76, 1027.28, 568.63),
    10: (982.69, 891.65, 690.09, 324.44),
}
TABLE1_EZ_CONS = {  # EZ E[c] at t = 5/15/25/35 (Table 1); alpha = 2 equals KM (Merton)
    2: (54.96, 91.46, 152.21, 253.32),
    3: (46.71, 66.96, 95.79, 137.43),
    4: (43.04, 57.11, 75.69, 100.45),
    10: (37.06, 42.77, 49.33, 56.98),
}
TABLE1_EZ_ANNUITY = {  # EZ annuity a(t) at t = 5/15/25/35 (Table 1)
    2: (21.92, 18.00, 12.69, 5.50),
    3: (23.66, 19.08, 13.17, 5.58),
    4: (24.62, 19.65, 13.43, 5.62),
    10: (26.47, 20.75, 13.9, 5.69),
}
TABLE1_EZ_WEALTH = {  # EZ E[X] at t = 5/15/25/35 (Table 1)
    2: (1204.48, 1645.97, 1931.22, 1392.99),
    3: (1105.6, 1277.55, 1262.1, 766.77),
    4: (1059.65, 1122.45, 1015.88, 564.53),
    10: (981.04, 887.67, 685.88, 324.49),
}
FIG1_ANNUITY_T0 = {2: 23.5, 3: 25.8, 4: 27.0, 10: 29.2}  # KM annuity at t = 0 (Figure 1(c))
PROP47_C_EXPECTED = {2: 0.0606, 3: 0.0572, 4: 0.0530, 10: 0.0410}  # C_{k_bar-1}, footnote 21

# ---------------------------------------------------------------- exp_2 / exp_3: lifecycle Monte Carlo (Section 4.1)
N_PATHS_PAPER = 100_000  # Monte Carlo paths (Table 1 caption)
N_PATHS_RUN = 100_000  # paths executed (equal to the paper's number)
MC_SEED = 20240601  # RNG seed; the paper uses a common seed but does not disclose it
STEPS_PER_YEAR = 1  # exact log-normal increments per year in the main run (exact for any step); paper: not specified
ROBUSTNESS_SEEDS = (1, 2, 3, 4, 5)  # additional seeds for the robustness check, not specified in the paper
ROBUSTNESS_STEPS_PER_YEAR = 12  # finer time grid for the robustness check, not specified in the paper
KAPPA_QUAD_NODES = 64  # Gauss-Legendre nodes for averaging kappa within a step, numerical choice

# ---------------------------------------------------------------- exp_4: KM vs EZ (Online Appendix OA)
EXP4_LAMBDA_ZERO = 0.0  # market price of risk in the lambda = 0 variant (Online Appendix OA)
EXP4_GRID_POINTS = 4001  # points of the fine time grid on [0, T] for discrepancy norms, numerical choice
EXP4_RESIDUAL_TOL = 1e-10  # tolerance for 'vanishing' residuals, numerical choice

# ---------------------------------------------------------------- exp_5: Heston market (Section 5, Online Appendix OB)
HESTON_R = 0.02  # risk-free rate, not specified in the paper
HESTON_LAMBDA = 2.0  # market price of volatility risk lambda in drift r + pi*lambda*V, not specified in the paper
HESTON_KAPPA = 2.0  # mean-reversion speed of variance, not specified in the paper
HESTON_THETA = 0.04  # long-run variance, not specified in the paper
HESTON_XI = 0.3  # volatility of variance (Feller 2*kappa*theta=0.16 > xi^2=0.09), not specified in the paper
HESTON_CORR = -0.5  # correlation varrho between the two Brownian motions, not specified in the paper
HESTON_DELTA = 0.01  # discount rate, taken equal to Section 4.1
HESTON_T = 10.0  # horizon in years, not specified in the paper
HESTON_NU_MAX = 0.4  # upper edge of the variance grid, numerical choice
HESTON_N_NU = 161  # number of variance grid points, numerical choice
HESTON_ALPHA = 5  # risk aversion of the rho-sensitivity study (integer k_bar for rho in {-1,-2,-4})
HESTON_RHOS = (-1.0, -2.0, -4.0)  # CES parameters of the rho-sensitivity study; rho=-4 gives 1-alpha=rho
HESTON_ALPHAS_MAIN = (2, 3, 4)  # risk aversions of the main comparison with rho = -1
HESTON_RTOL = 1e-8  # ODE tolerances for the method of lines, numerical choice
HESTON_ATOL = 1e-10  # ODE absolute tolerance, numerical choice

# ---------------------------------------------------------------- exp_6: three-period binomial model (Online Appendix OA)
BIN_RF = 1.02  # gross risk-free return r_f, not specified in the paper
BIN_LAMBDA_U = 0.20  # up-state excess return lambda_u, not specified in the paper
BIN_LAMBDA_D = -0.15  # down-state excess return lambda_d, not specified in the paper
BIN_P = 0.5  # probability of the up state, not specified in the paper
BIN_BETA = 0.95  # discount factor beta, not specified in the paper
BIN_X1 = 1.0  # initial wealth (problem is homothetic), not specified in the paper
BIN_ALPHAS = (0.5, 2.0, 3.0, 5.0, 10.0)  # risk-aversion grid, not specified in the paper
BIN_RHOS = (-4.0, -2.0, -1.0, -0.5, 0.5)  # CES-parameter grid, not specified in the paper
BIN_PI_GRID = 801  # number of pi grid points of the global search, numerical choice

# ---------------------------------------------------------------- exp_7: verification of the equilibrium (Theorem 3.10, Lemma 3.9)
EXP7_ALPHAS = (2, 3, 4)  # risk aversions (k_bar = 1, 2, 3), task specification
EXP7_T_POINTS = (0.0, 10.0, 20.0, 30.0)  # evaluation times t, years, not specified in the paper
EXP7_X_POINTS = (500.0, 1000.0, 2000.0)  # evaluation wealth levels, not specified in the paper
EXP7_N_PATHS_PAPER = 1_000_000  # path count aimed at for the difference quotient, not specified in the paper
EXP7_N_PATHS_RUN = 400_000  # paths executed, chunked
EXP7_CHUNK = 100_000  # paths per chunk (memory), numerical choice
EXP7_DT_QUAD = 0.125  # time step of the quadrature of the running integral, years, numerical choice
EXP7_FK_H = 1.0  # step h of the Feynman-Kac recursion check, years, not specified in the paper
EXP7_Z_POINTS = (0.0, 0.5, 2.0)  # z values (as multiples of x^rho * a(t)) for the f check, not specified in the paper
EXP7_TAU_POINTS = (0.0, 0.5)  # tau as a fraction of t for the f check, not specified in the paper
EXP7_H_LIST = (1.0, 0.5, 0.25, 0.125)  # perturbation horizons h, years, not specified in the paper
EXP7_DPI = (-0.3, 0.3, 1.0)  # additive perturbations of the risky share, not specified in the paper
EXP7_DC = (-0.3, 0.3)  # multiplicative perturbations (1+Delta) of consumption, not specified in the paper
EXP7_SUBSTEPS = 8  # trapezoid substeps inside [t, t+h), numerical choice

# ---------------------------------------------------------------- exp_8: unit relative risk aversion (Online Appendix OC.2)
UNIT_R = R  # risk-free rate, as in Section 4.1
UNIT_LAMBDA = LAMBDA  # as in Section 4.1
UNIT_SIGMA = SIGMA  # as in Section 4.1
UNIT_DELTA = DELTA  # as in Section 4.1
UNIT_RHO = RHO  # as in Section 4.1
UNIT_T = T_HORIZON  # as in Section 4.1
UNIT_X0 = X0  # as in Section 4.1
UNIT_K_LIST = (1, 2, 3, 4, 5, 6, 8, 16)  # truncation levels K, not specified in the paper
UNIT_CLOSURES = ("unity", "geometric", "lognormal")  # closures B^(K+1) of the truncated hierarchy; the paper specifies none
UNIT_MC_PATHS = 200_000  # Monte Carlo paths for the value-function check, not specified in the paper
UNIT_MC_POINTS = (0.0, 10.0, 20.0, 30.0)  # evaluation times for the value-function check, not specified in the paper
UNIT_MC_DT = 0.25  # quadrature step for Y, years, numerical choice
UNIT_MC_SEED = 7  # RNG seed, not specified in the paper
UNIT_MC_K = 3  # truncation level (lognormal closure) used for the Monte Carlo value check, numerical choice
UNIT_MC_CLOSURE = "lognormal"  # closure used for the Monte Carlo value check, numerical choice
UNIT_MC_X_POINTS = (1000.0,)  # evaluation wealth, X0 (Online Appendix OC.2 suggests x0 = 1000)
UNIT_REF_PATHS = 200_000  # paths of the moment-based reference solution of the unit-RRA system (no truncation), numerical choice
UNIT_REF_STEP = 0.5  # time step of the moment-based reference, years, numerical choice
UNIT_REF_SEEDS = (1, 2)  # seeds of two independent reference solutions, not specified in the paper
UNIT_REF_ORDERS = (1, 2, 3)  # orders k of B^(k) tabulated by the reference, numerical choice
UNIT_REF_CHECK_TIMES = (5.0, 15.0, 25.0, 35.0)  # times of the finite-difference ODE residual check, numerical choice
