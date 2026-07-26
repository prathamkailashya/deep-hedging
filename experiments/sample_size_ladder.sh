#!/usr/bin/env bash
# =====================================================================
# Sample-size ladder: is the deployment gap a data-volume problem?
#
# The coverage ladder (coverage_dose_response.sh) shows that widening the
# training measure's volatility support does little. What then explains the
# large gain from replacing the calm REAL window with a simulator? The
# leading candidate is effective sample size: three years of stride-one
# 30-day windows is ~750 windows that overlap in 29 of 30 days, i.e. of
# order 25 independent observations, against 40,000 independent simulated
# paths.
#
# Here the support is held fixed and NARROW (sigma ~ U[0.15,0.20], no
# crisis coverage at all) and only the number of training paths moves.
#
# PRE-REGISTERED PREDICTION (written before the ladder was run):
#   1. Deployment CVaR falls monotonically in the number of training paths.
#   2. At ~750 paths -- the real window's window count -- the simulated
#      policy is no better than the calm real-window policy, i.e. the whole
#      Table 3 effect is recovered by data volume at fixed, narrow support.
#   3. If instead performance is flat in path count, data volume is not the
#      mechanism and the gain must come from the dynamics themselves
#      (Heston's smoothness versus real jumps).
#
# Runtime: 4 sizes x 3 seeds x 2 markets, LSTM only. Small sizes are fast;
# expect ~35 min total.
# =====================================================================
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$ROOT:$ROOT/src:$ROOT/src/hedgers"
export PYTHONUNBUFFERED=1

SEEDS="${SEEDS:-42,142,242}"
OUT="$ROOT/results/coverage/coverage_dose_response.json"
SIZES="${SIZES:-750 3000 10000}"

for n in $SIZES; do
  echo "=== n_paths = $n (sigma in [0.15,0.20]) ==="
  python "$ROOT/experiments/wf_sim2real.py" \
      --seeds "$SEEDS" --n-paths "$n" --vol-lo 0.15 --vol-hi 0.20 \
      --models LSTM --out "$OUT"
done
echo "[sample-size] done (n=40000 already present from the coverage ladder)"
