# Guide for coding agents

Implements the numerical parts of *Equilibrium control theory for Kihlstrom–Mirman preferences in continuous time*
(CRRA–CES KM equilibrium ODE system, lifecycle simulations vs Epstein–Zin, Heston candidate strategies,
three-period binomial model, equilibrium verification, unit-RRA case). No market data is used.

## Layout
* `src/` flat modules; `src/config.py` holds every parameter as a module-level constant with a source comment.
* `exp/` one script per experiment, run from the repository root as `python -m exp.<name>`.
* `tests/` pytest tests for `src/`; `results/` aggregate tables, `.png` plots and `RESULTS.md`.
* `data/generate_synthetic.py` is the only data module (random shocks); no downloaded data exists.

## Commands
* Setup: `pip install -r requirements.txt`
* Tests: `python -m pytest -m "not market_data"`
* Experiments: see `README.md`; full paper configuration: `python -m exp.exp2_km_lifecycle --full`,
  `python -m exp.exp3_ez_lifecycle --full`, `python -m exp.exp7_verification --full`; `./reproduce.sh` runs everything.

## Conventions
* Parameters only in `src/config.py`; experiments call `src/` signatures as written.
* Never commit time series or `.html` plots; `results/` holds aggregate tables and static images only.
* If market data or API keys are ever added: keys only in an uncommitted `.env`.
* Experiment commands overwrite the files in `results/`; after a rerun, check the numbers and verdicts in
  `results/RESULTS.md` against the new files and update them by hand.
