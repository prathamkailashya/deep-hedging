#!/usr/bin/env bash
# Debug / smoke a single experiment quickly (1 seed, minimal scope).
#   bash scripts/run_single_experiment.sh sanity
#   bash scripts/run_single_experiment.sh walkforward   # SPY COVID only, seed 42
#   bash scripts/run_single_experiment.sh band          # band sweep, SPY, seed 42
#   bash scripts/run_single_experiment.sh transfer      # SPY->NIFTY, seed 42
#   bash scripts/run_single_experiment.sh wdrot         # adaptive vs vanilla, SPY, seed 42
set -uo pipefail
export PYTHONUNBUFFERED=1
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$ROOT:$ROOT/src:$ROOT/src/hedgers"
case "${1:-sanity}" in
  sanity)      python "$ROOT/scripts/sanity_check.py" ;;
  walkforward) python "$ROOT/experiments/walk_forward_backtest.py" --markets SPY --tests covid_2020 --seeds 42 --out "$ROOT/results/_debug_wf.json" ;;
  band)        python "$ROOT/experiments/wf_band_pilot.py" --seeds 42 --markets SPY --out "$ROOT/results/_debug_band.json" ;;
  transfer)    python "$ROOT/experiments/wf_cross_market.py" --seeds 42 --out "$ROOT/results/_debug_xmarket.json" ;;
  wdrot)       python "$ROOT/experiments/wf_variants_pilot.py" --which wdrot --seeds 42 --markets SPY --out "$ROOT/results/_debug_wdrot.json" ;;
  rse)         python "$ROOT/experiments/wf_variants_pilot.py" --which rse --seeds 42 --markets SPY,NIFTY --out "$ROOT/results/_debug_rse.json" ;;
  *) echo "unknown experiment: $1"; exit 2 ;;
esac
