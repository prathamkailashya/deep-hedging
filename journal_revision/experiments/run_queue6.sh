#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONWARNINGS=ignore
echo "$(date '+%F %T') START E13,E14 (8 workers)" >> logs/execution.log
python3 experiments/new_experiment_01/run_measure_factorial.py --groups E13,E14 --workers 8 > logs/run_E13_E14.log 2>&1
echo "$(date '+%F %T') DONE E13,E14 (exit $?); START E15" >> logs/execution.log
python3 experiments/new_experiment_01/run_generality_matched.py 8 > logs/run_E15.log 2>&1
echo "$(date '+%F %T') DONE E15 (exit $?)" >> logs/execution.log
