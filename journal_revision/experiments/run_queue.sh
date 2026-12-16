#!/usr/bin/env bash
# Sequential queue: waits for the running E1/E2 factorial, then E5 (confirmatory, R2), then E2b+E4.
set -u
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONWARNINGS=ignore
while pgrep -f "run_measure_factorial.py --groups E1,E2 " >/dev/null; do sleep 30; done
echo "$(date '+%F %T') START E5 (8 workers)" >> logs/execution.log
python3 experiments/new_experiment_03/run_heldout_validation.py --workers 8 > logs/run_E5.log 2>&1
echo "$(date '+%F %T') DONE E5; START E2b,E4 (8 workers)" >> logs/execution.log
python3 experiments/new_experiment_01/run_measure_factorial.py --groups E1,E2,E2b,E4 --workers 8 > logs/run_E2b_E4.log 2>&1
echo "$(date '+%F %T') DONE E2b,E4" >> logs/execution.log
