#!/bin/bash
# Run the whole study. Finished steps are skipped, so it can be restarted: remove
# their output in `results` to run them again.
set -e
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python}
$PYTHON -m experiments.download_data
$PYTHON -W ignore -m experiments.run_backtest
[ -f results/tables/retrain_runs.csv ] || $PYTHON -W ignore -m experiments.run_retrain
[ -f results/tables/retrain_runs_matched.csv ] || $PYTHON -W ignore -m experiments.run_retrain --calibration matched
[ -f results/tables/events_runs.csv ] || $PYTHON -W ignore -m experiments.run_events
[ -f results/tables/context_ablation.csv ] || $PYTHON -W ignore -m experiments.run_context
[ -f results/tables/units.csv ] || $PYTHON -W ignore -m experiments.run_units
$PYTHON -W ignore -m experiments.run_backtest --tag old
$PYTHON -W ignore -m experiments.run_backtest --tag spring
$PYTHON -W ignore -m experiments.run_analysis
$PYTHON -W ignore -m experiments.run_sensitivity
$PYTHON -W ignore -m experiments.run_concept_variance
$PYTHON -W ignore -m experiments.run_checks
$PYTHON -m experiments.make_demo
