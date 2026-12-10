#!/usr/bin/env bash
# Runs the tests and every experiment with the commands given in README.md.
set -e
python -m pytest -m "not market_data"
python -m exp.exp1_ode
python -m exp.exp2_km_lifecycle --full
python -m exp.exp3_ez_lifecycle --full
python -m exp.exp4_km_vs_ez
python -m exp.exp5_heston
python -m exp.exp6_binomial
python -m exp.exp7_verification --full
python -m exp.exp8_unit_rra
