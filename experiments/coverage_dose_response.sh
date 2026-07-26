#!/usr/bin/env bash
# =====================================================================
# Coverage dose-response: how does deployment risk depend on how much of
# the volatility axis the training measure covers?
#
# The rest of the study compares one narrow support against one wide one.
# That shows coverage helps; it does not show that coverage is the
# controlling variable. Here the support is the *design parameter*: the
# LSTM is retrained on Heston paths with sigma ~ U[0.15, vol_hi] for a
# ladder of vol_hi, everything else held fixed, and deployed frozen on the
# identical real crisis windows.
#
# PRE-REGISTERED PREDICTION (written before the sweep was run):
#   1. On the crisis cells, CVaR_95 falls monotonically in vol_hi and then
#      flattens, with the knee near the cell's own realised volatility.
#   2. On the calm 2021 cell the effect is flat to mildly adverse -- the
#      specialisation cost of spending capacity on regimes that do not occur.
#   3. NIFTY GFC, the most violent cell, needs the widest support before it
#      flattens; SPY 2021, the calmest, needs none.
#   4. If instead the curve is flat, or non-monotone, coverage is not the
#      controlling variable and the paper's central claim is wrong.
#
# Runtime: 6 widths x 3 seeds x 2 markets, LSTM only, ~2.5 min per
# market-seed on MPS => roughly 1.5 h. Resume-safe: re-running skips
# (market, width, seed, cell) keys already present in the output JSON.
# =====================================================================
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$ROOT:$ROOT/src:$ROOT/src/hedgers"
export PYTHONUNBUFFERED=1

SEEDS="${SEEDS:-42,142,242}"
PATHS="${PATHS:-40000}"
OUT="$ROOT/results/coverage/coverage_dose_response.json"
WIDTHS="${WIDTHS:-0.20 0.30 0.45 0.60 0.80 1.10}"

mkdir -p "$(dirname "$OUT")"
for hi in $WIDTHS; do
  echo "=== vol_hi = $hi ==="
  python "$ROOT/experiments/wf_sim2real.py" \
      --seeds "$SEEDS" --n-paths "$PATHS" --vol-lo 0.15 --vol-hi "$hi" \
      --models LSTM --out "$OUT"
done
echo "[dose-response] done -> $OUT"
echo "Analyse with:  python analysis/coverage_curve.py"
