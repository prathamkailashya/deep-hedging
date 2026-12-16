#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONWARNINGS=ignore
while pgrep -f "run_queue.sh" >/dev/null; do sleep 30; done
echo "$(date '+%F %T') START E9b corrected DRO (8 workers)" >> logs/execution.log
python3 experiments/new_experiment_02/run_dro_corrected.py 8 > logs/run_E9b.log 2>&1
echo "$(date '+%F %T') DONE E9b" >> logs/execution.log
