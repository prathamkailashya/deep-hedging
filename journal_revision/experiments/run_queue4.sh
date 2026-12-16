#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONWARNINGS=ignore
while pgrep -f "run_queue3.sh" >/dev/null; do sleep 30; done
echo "$(date '+%F %T') START E2c (8 workers)" >> logs/execution.log
python3 experiments/new_experiment_01/run_measure_factorial.py --groups E2c --workers 8 > logs/run_E2c.log 2>&1
echo "$(date '+%F %T') DONE E2c (exit $?)" >> logs/execution.log
