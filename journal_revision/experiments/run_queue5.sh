#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONWARNINGS=ignore
while pgrep -f "run_queue4.sh" >/dev/null || pgrep -f "run_queue3.sh" >/dev/null; do sleep 30; done
echo "$(date '+%F %T') START E10/E11 (8 workers)" >> logs/execution.log
python3 experiments/new_experiment_01/run_generality_matched.py 8 > logs/run_E10_E11.log 2>&1
echo "$(date '+%F %T') DONE E10/E11 (exit $?)" >> logs/execution.log
