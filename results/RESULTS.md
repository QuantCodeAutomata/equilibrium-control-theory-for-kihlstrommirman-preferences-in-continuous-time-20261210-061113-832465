# Results: Equilibrium control theory for Kihlstrom–Mirman preferences in continuous time

Paper: *Equilibrium control theory for Kihlstrom–Mirman preferences in continuous time* (no link to authors' code or
data is given). All experiments are model-based; no market data is used. Verdicts follow the thresholds: "reproduced" =
within 10% of the paper value with the same sign (and qualitative result holding), "not reproduced" = difference above
50% or opposite sign, otherwise "partially reproduced". Numbers come from the CSV files in `results/` written by the
final run.

## Numerical solution of the equilibrium ODE system (4.11) (`exp1_*`)

Setup: (r,λ,σ)=(0.02,0.07,0.2), δ=0.01, ρ=-1, T=40, α∈{2,3,4,10}, k̄=α-1∈{1,2,3,9}, time-reversed IVP of App. A.6.

| Quantity | Replicated | Paper | Verdict |
|---|---|---|---|
| C_{k̄-1}, α=2/3/4/10 | 0.060625 / 0.057222 / 0.052969 / 0.041025 | 0.0606 / 0.0572 / 0.0530 / 0.0410 | reproduced (all < 2) |
| Positivity A, A^(k)>0 and ordering y^(0)≥…≥y^(k̄)=1 | holds for all α | stated by Prop. 4.7 | reproduced |
| π̂ = λ/(ασ²) | 0.875 / 0.5833 / 0.4375 / 0.175 | same | reproduced |
| Annuity at t=0 (α=2/3/4/10) | 23.47 / 25.88 / 27.11 / 29.29 | 23.5 / 25.8 / 27 / 29.2 | reproduced (max rel. diff 0.4%) |
| Annuity at t=5,15,25,35 (Table 1, 16 values) | `exp1_table1_annuity_comparison.csv` | Table 1 | reproduced; largest rel. diff 1.6% (α=3,4,10 at t=35) |
| α=2: A^(1)≡1 and Merton ODE | max\|A^(1)-1\|=0; Merton ODE residual 5.6e-4 (finite differences); max\|a_KM-a_EZ\|=1.6e-9 | stated | reproduced |

Annuity decreases monotonically to 1 at t=40 for every α (`exp1_checks.csv`). `exp1_solver_sensitivity.csv` compares the annuity from a fixed-step Heun scheme at several steps with Table 1
(e.g. α=3, t=35: 5.26 at dt=1 and 5.49 at dt=0.5 against 5.51).

## Monte Carlo lifecycle under KM equilibrium strategies (`exp2_*`, Fig. 1 left, Table 1 KM panel)

100,000 paths, exact log-normal increments on a yearly grid, seed 20240601 (the paper's seed is not disclosed).
All 16 (α,t) values of E[ĉ], E[X] and the annuity in `exp2_km_table1.csv` are within 10% of Table 1:
largest relative differences 1.2% (consumption, α=3, t=35), 0.9% (wealth, α=10, t=35), 1.6% (annuity). Verdict:
reproduced for all three quantities. The simulated mean wealth agrees with the identity E[X_t]=x_0 exp(∫(r+λπ̂-κ)ds)
(|z|≤2.7 over 16 points, `z_wealth_vs_exact`). Five other seeds (yearly grid) and the main seed on a monthly grid (`exp2_km_robustness.csv`) were also run; their
mean wealth at t=25 and 35 differs from the main run by Monte Carlo noise only (e.g. α=2, t=35: 1408.0 for seed 1 vs
1391.5 for seed 5). Plot: `exp2_km_lifecycle.png`.

## Epstein–Zin benchmark (`exp3_*`, Fig. 1 right, Table 1 EZ panel)

Closed form a(t)=1/ν+(1-1/ν)e^{ν(t-T)}; ν(α=2)=0.0303125, a(0)=23.474, a(T)=1 and ODE residual ≤1.5e-8 for all α
(`exp3_ez_checks.csv`). All 16 EZ table values (consumption, wealth, annuity; `exp3_ez_table1.csv`) are within 10% of
Table 1 (largest relative differences 1.0%): reproduced. For α=2 the EZ and KM annuities coincide (max difference
1.6e-9): reproduced. a(0) for α=3/4/10 is 25.56/26.71/28.97 (paper figure ≈25.5/26.7/29).

## KM vs EZ consumption rules (`exp4_*`, Online Appendix OA)

* λ=0: a_KM≡a_EZ for all α (max abs difference ≤2.8e-8); α=2: identical (1.6e-9). Reproduced.
* λ=0.07: a_KM > a_EZ for α=3,4,10 with sup-norm differences 0.32, 0.41, 0.32 (1.2%, 1.5%, 1.1% relative), attained
  at t=0 (`exp4_discrepancy.csv`): small but non-zero, as stated qualitatively in the paper.
* Residuals of the k-th KM equation under A^(k)=a_EZ^{p_k} equal -k(q-k)ρ²λ²/(2α²σ²)a_EZ^{p_k} (relative deviation
  ≤1e-15) and vanish for k=0, for λ=0 and for q=1 (`exp4_residuals.csv`). Reproduced.
* Terminal-derivative gap ∂_t a_KM(T)-∂_t a_EZ(T): ODE value equals the closed form -((1-α)/ρ-1)(ρ²/(1-ρ))(λ²/(2α²σ²))
  (e.g. -0.0034028 for α=3, -0.0038281 for α=4, -0.00245 for α=10; one-sided numerical differences agree to 2e-7)
  (`exp4_terminal_gap.csv`). Reproduced.

## Heston candidate strategies (`exp5_*`, Section 5, Online Appendix OB)

The paper gives no Heston parameters; the values in `src/config.py` are chosen (r=0.02, λ=2, κ=2, θ=0.04, ξ=0.3,
ϱ=-0.5, δ=0.01, T=10, reference variance ν=0.04; Feller 2κθ=0.16>ξ²=0.09). Method of lines in ν with degenerate boundary handling.
Qualitative results (`exp5_heston_comparison.csv`, `exp5_heston_strategies.png`):

* α=3, ρ=-1: π̂(0)=0.7016 vs π*_EZ(0)=0.7011 (myopic 0.6667): the KM rule differs from EZ (max abs difference 5.7e-4)
  and contains an intertemporal-hedging component.
* α=5: π̂(0)=0.42604 / 0.42575 / 0.42522 for ρ=-1/-2/-4, so π̂ depends on ρ; for ρ=-4 (1-α=ρ) KM and EZ coincide
  (difference 6e-5, consumption difference 6e-5).
* ϱ=0 and ξ→0: π̂=π*_EZ=myopic rule λ/α (0.66667 at the printed precision); consumption rules still differ by about 2% for
  α=3 because the KM and EZ consumption rules differ, as in Black–Scholes.
* α=2 (1-α=ρ): differences ≤6e-5 (numerical error).

Verdict: qualitative claims (dependence on ρ; coincidence cases; non-coincidence in general) reproduced; the size of the
differences is small for the chosen parameters. No numerical values from the paper to compare.

## Discrete-time three-period binomial model (`exp6_*`, Online Appendix OA)

Calibration chosen (r_f=1.02, λ_u=0.20, λ_d=-0.15, p=0.5, β=0.95). Over the (α,ρ) grid (`exp6_binomial_shares.csv`):
π_2*, π_1* vary with ρ at every α (ranges over ρ in `exp6_binomial_summary.csv`, e.g. 0.46 for π_2* at α=2), vary with
α at fixed ρ, and π_2* equals the recursive-utility share (which does not depend on ρ) exactly when (1-α)/ρ=1
(differences ≤2.5e-6 for π_2*, ≤2.8e-6 for π_1*). Qualitative result reproduced.

## Verification of the continuous-time equilibrium (`exp7_*`, Lemma 3.9, Theorem 3.10)

α∈{2,3,4}, 1,000,000 paths (antithetic) per evaluation point, t∈{0,10,20,30}, x∈{500,1000,2000}
(`exp7_summary.csv`):

| Check | Result |
|---|---|
| V=J (R2), 36 points | max rel. error 7.9e-4, max \|z\|=0.73 |
| f closed form (A.23), 216 points | max rel. error 7.9e-4, max \|z\|=0.73 |
| Feynman–Kac recursion (3.12), 36 points | max rel. error 2.1e-5, max \|z\|=0.08 |
| Weak-equilibrium quotient ≥0, 720 perturbations | share ≥0 within 3 se: 1.0; min quotient 6.4e-7 |

All pass. The mean quotient over the tested perturbations changes little with h (0.00530, 0.00532, 0.00536, 0.00543
for h=1/8, 1/4, 1/2, 1), i.e. it approaches a finite positive limit (`exp7_equilibrium_quotients.csv`, `.png`). Optional discrete-time convergence check: not run.

## Unit relative risk aversion α=1 (`exp8_*`, Online Appendix OC.2)

* B(t)≡1, π̂=λ/σ²=1.75 and ĉ=x(B^(1))^{1/(1-ρ)} are implemented.
* Truncated hierarchy with closures B^(K+1)=1, geometric and lognormal: 17 of 24 (closure, K) integrations fail
  ("required step size is less than spacing between numbers") and the 7 that succeed are not convergent in K (annuity
  at t=0 of the lognormal closure: 6.5, 15.8, 25.9, 7.2 for K=1..4; `exp8_truncation_study.csv`); their value
  functions disagree with Monte Carlo (`exp8_value_check.csv`, `exp8_closure_dependence.csv`). Verdict: truncation study not reproduced as a
  convergent scheme (the paper specifies no closure).
* Moment-based reference (see Deviations): annuity at t=0,5,…,40 = 17.41, 16.57, 15.54, 14.31, 12.76, 10.81, 8.32,
  5.14, 1.0 (seed 1; seed 2 gives 17.39 at t=0); B^(1)>0 throughout. V=ln x+L(t) matches forward Monte Carlo of
  (1/ρ)E ln Y at t=0,10,20,30 within |z|≤1.64 for both seeds (`exp8_moment_reference_value_check.csv`); Y>0 with
  finite E[Y^-1], E[Y^-2]. Finite-difference residuals of the system (OC) for orders 0–2 are ≤7.3e-3 in absolute
  value (`exp8_moment_reference_ode_residuals.csv`). Verdict: value function and integrability reproduced via the
  reference; no paper numbers exist for comparison.

## Deviations from the paper

* Seed, time discretisation and consumption evaluation of the Monte Carlo are unspecified in the paper: exact
  log-normal steps on a yearly grid, consumption evaluated pointwise at grid times, seed 20240601.
* Heston (Section 5): all market and numerical parameters, the ν-grid, the horizon T=10 and boundary treatment are the
  implementer's choice (the paper specifies none).
* Binomial model: calibration chosen (the paper specifies none); period maximisation by a global grid search over π plus local refinement.
* Unit-RRA: the infinite hierarchy requires a closure the paper does not give. Truncation closures failed or did not
  converge (above), so the reported equilibrium for α=1 is a backward-induction Monte Carlo of the moments B^(k)
  (B^(k)(t)=E[(Y_t x^{-ρ})^{-k}], orders 1–3 tabulated, step 0.5 year, 200,000 paths, two seeds) that avoids truncation; its accuracy is limited by Monte
  Carlo and discretisation error (residuals above). It is not the paper's method.
* Figure 1 rounded values differ slightly from Table 1; Table 1 is used for all comparisons.

## Not reproduced

* Convergent truncation of the α=1 hierarchy (see exp8); no closure from the paper works.
* Optional discrete-time extended Bellman convergence check of Proposition 2.6 (exp7) and optional verification of the EZ
  HJB equation (exp3) were not run.
* Figure 1 panels are reproduced only as aggregate grid values and static plots; no numerical values from the figure
  itself beyond Table 1 are compared.
