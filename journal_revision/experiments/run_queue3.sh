#!/usr/bin/env bash
# Final queue (after the E5 data-download crash): E5 -> E2b,E4 -> E9b. All resume-safe.
set -u
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONWARNINGS=ignore
echo "$(date '+%F %T') START E5 (8 workers; selection reused from frozen selection.json)" >> logs/execution.log
python3 experiments/new_experiment_03/run_heldout_validation.py --workers 8 > logs/run_E5.log 2>&1
echo "$(date '+%F %T') DONE E5 (exit $?); START E2b,E4" >> logs/execution.log
python3 experiments/new_experiment_01/run_measure_factorial.py --groups E2b,E4 --workers 8 > logs/run_E2b_E4.log 2>&1
echo "$(date '+%F %T') DONE E2b,E4 (exit $?); START E9b" >> logs/execution.log
python3 experiments/new_experiment_02/run_dro_corrected.py 8 > logs/run_E9b.log 2>&1
echo "$(date '+%F %T') DONE E9b (exit $?)" >> logs/execution.log
