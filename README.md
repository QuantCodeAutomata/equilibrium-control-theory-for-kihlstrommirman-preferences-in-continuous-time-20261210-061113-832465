# Equilibrium control theory for Kihlstrom–Mirman preferences in continuous time

Replication of the numerical results of *"Equilibrium control theory for Kihlstrom–Mirman preferences in
continuous time"* (the paper gives no link to authors' code or data). All experiments are model-based:
no market data is used, so there is no `data_loader.py` and no API key is required.

## Experiments

| Module | Content | Paper reference |
|---|---|---|
| `exp.exp1_ode` | ODE system (4.11) for CRRA–CES KM preferences, ρ=-1, α∈{2,3,4,10}: hierarchy termination, Proposition 4.7, positivity/ordering, annuity vs Table 1 | Section 4, Prop. 4.7, App. A.6 |
| `exp.exp2_km_lifecycle` | Monte Carlo lifecycle of KM equilibrium strategies (100,000 paths) | Fig. 1 left, Table 1 KM panel |
| `exp.exp3_ez_lifecycle` | Epstein–Zin closed-form benchmark and lifecycle | Fig. 1 right, Table 1 EZ panel |
| `exp.exp4_km_vs_ez` | KM vs EZ annuity, power representation, residuals, terminal-derivative gap | Online Appendix OA |
| `exp.exp5_heston` | Candidate KM strategies in the Heston model vs Epstein–Zin | Section 5, Online Appendix OB |
| `exp.exp6_binomial` | Three-period binomial model, dependence of risky share on (α, ρ) | Online Appendix OA |
| `exp.exp7_verification` | Monte Carlo check of V=J, closed form (A.23), Feynman–Kac recursion, weak-equilibrium quotient | Lemma 3.9, Theorem 3.10 |
| `exp.exp8_unit_rra` | Unit relative risk aversion α=1 with logarithmic transform | Online Appendix OC.2 |

## Layout

* `src/` – library modules (`config.py` holds all parameters; `km_ode.py`, `ez.py`, `km_vs_ez.py`, `lifecycle.py`,
  `verification.py`, `heston.py`, `binomial.py`, `unit_rra.py`, `reporting.py`).
* `exp/` – experiment scripts, `tests/` – pytest tests, `results/` – aggregate tables, static plots and `RESULTS.md`.
* `data/generate_synthetic.py` – random-number generation for the Monte Carlo experiments.

## Usage

```bash
pip install -r requirements.txt
python -m pytest -m "not market_data"
python -m exp.exp1_ode
python -m exp.exp2_km_lifecycle --full     # paper path count (100,000)
python -m exp.exp3_ez_lifecycle --full
python -m exp.exp4_km_vs_ez
python -m exp.exp5_heston
python -m exp.exp6_binomial
python -m exp.exp7_verification --full     # 1,000,000 paths per point (default run: 400,000)
python -m exp.exp8_unit_rra
./reproduce.sh                             # tests and all experiments
```

Findings, deviations and items not reproduced are in `results/RESULTS.md`.
