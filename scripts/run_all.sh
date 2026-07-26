#!/usr/bin/env bash
# =====================================================================
# Reproducible experiment suite for the deployment study.
# Designed for a Colab CUDA GPU but runs anywhere (device auto-detected).
# Each step is independent, logs to results/logs/, and is resume-safe:
# re-running skips cells already present in the output JSON.
#
#   bash scripts/run_all.sh            # everything
#   bash scripts/run_all.sh core       # OOD walk-forward battery + bootstrap CIs
#   bash scripts/run_all.sh classical  # BS-delta control (+ Whalley-Wilmott band)
#   bash scripts/run_all.sh coverage   # training-regime coverage + rolling retrain
#   bash scripts/run_all.sh improved   # band overlay, adaptive-DRO, RSE variants
#   bash scripts/run_all.sh transfer   # cross-market generalisation US<->India
#   bash scripts/run_all.sh indist     # in-distribution 10-seed + TC + control
#   bash scripts/run_all.sh ablation   # DRO-radius sweep, penalty share
#   bash scripts/run_all.sh figures    # regenerate the paper's figures
# =====================================================================
set -uo pipefail
export PYTHONUNBUFFERED=1
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$ROOT:$ROOT/src:$ROOT/src/hedgers"
LOG="$ROOT/results/logs"; mkdir -p "$LOG"
SEEDS="${SEEDS:-42,142,242}"
BIG_SEEDS="${BIG_SEEDS:-42,142,242,342,442}"
run(){ echo "=== $1 ==="; shift; ( "$@" ) 2>&1 | tee "$LOG/$(date +%H%M%S)_$(echo "$1"|tr ' /' '__').log"; }

X="$ROOT/experiments"; A="$ROOT/analysis"; R="$ROOT/results"

step_sanity(){ run "sanity" python "$ROOT/scripts/sanity_check.py"; }

step_core(){       # causal OHLCV out-of-distribution battery + block-bootstrap CIs
  run "OOD battery"        python "$X/walk_forward_backtest.py" --seeds "$BIG_SEEDS"
  run "OOD bootstrap"      python "$A/walk_forward_bootstrap.py"
}

step_classical(){  # recalibrating BS-delta control, band strength K tuned on TRAIN only
  run "classical control"  python "$X/wf_classical_baseline.py" --seeds "$BIG_SEEDS"
  run "control bootstrap"  python "$A/walk_forward_bootstrap.py" \
        --results "$R/ood/wf_with_classical.json" --ref BS \
        --models BS,BS_band,LSTM,3SCH,RSE,WDROT --out "$R/ood/wf_classical_bootstrap.json"
}

step_coverage(){   # training-regime coverage, and the recency-vs-support probe
  run "sim2real coverage"  python "$X/wf_sim2real.py" --regime spanning --seeds "$SEEDS"
  run "rolling retrain"    python "$X/wf_rolling_retrain.py" --seeds "$SEEDS"
  run "retrain bootstrap"  python "$A/walk_forward_bootstrap.py" \
        --results "$R/retraining/wf_rolling_retrain.json" --ref LSTM \
        --models LSTM,LSTM_refit,BS --out "$R/retraining/wf_rolling_retrain_bootstrap.json"
}

step_improved(){   # inference-time band overlay, adaptive DRO radius, RSE variants
  run "no-trade band sweep"   python "$X/wf_band_pilot.py" --seeds "$SEEDS" --markets SPY,NIFTY
  run "band bootstrap"        python "$A/walk_forward_bootstrap.py" \
        --results "$R/band/wf_band_results.json" --ref RSE_K0.0 \
        --models RSE_K0.0,RSE_K0.6,RSE_K1.0 --out "$R/band/wf_band_bootstrap.json"
  run "WDROT adaptive-vs-van" python "$X/wf_variants_pilot.py" --which wdrot --seeds "$SEEDS" \
        --markets SPY --out "$R/variants/wf_wdrot_results.json"
  for k in 1 2 3; do
    run "RSE frontier k=$k"   python "$X/wf_variants_pilot.py" --which rse \
        --only RSE_base,RSE_fric --seeds "$SEEDS" --markets SPY,NIFTY --fric-mult "$k" \
        --out "$R/variants/wf_rse_fric_k$k.json"
  done
  run "RSE rich features"     python "$X/wf_variants_pilot.py" --which rse \
        --only RSE_base,RSE_rich --seeds "$SEEDS" --markets SPY,NIFTY \
        --out "$R/variants/wf_rse_features.json"
}

step_transfer(){   # train on one market's calm window, deploy frozen on the other's crises
  run "cross-market transfer" python "$X/wf_cross_market.py" --seeds "$SEEDS"
  run "transfer bootstrap"    python "$A/walk_forward_bootstrap.py" \
        --results "$R/transfer/wf_cross_market_results.json" --ref LSTM \
        --models LSTM,3SCH,RSE,WDROT --out "$R/transfer/wf_cross_market_bootstrap.json"
}

step_indist(){     # in-distribution Heston benchmark: 10 seeds, TC-inclusive, control row
  run "in-distribution 10seed" python "$X/in_distribution_benchmark.py" --all --r 0
  run "TC-inclusive 10seed"    python "$X/full_tc_validation.py"
  run "in-dist BS control"     python "$X/indist_bs_control.py"
}

step_ablation(){   # Wasserstein-radius sweep and the size of the dual penalty
  run "DRO radius sweep" python "$ROOT/archive/jaws_research/experiments/ablation.py" \
        || echo "ablation.py is optional; skipping on error"
  run "DRO penalty share" python "$X/dro_penalty_share.py"
}

step_figures(){ run "figures" python "$A/plot_pub.py"; }

step_verify(){ run "verify paper numbers" python "$A/verify_paper_numbers.py"; }

MODE="${1:-full}"
case "$MODE" in
  sanity)    step_sanity ;;
  core)      step_sanity; step_core ;;
  classical) step_sanity; step_classical ;;
  coverage)  step_sanity; step_coverage ;;
  improved)  step_sanity; step_improved ;;
  transfer)  step_sanity; step_transfer ;;
  indist)    step_sanity; step_indist ;;
  ablation)  step_ablation ;;
  figures)   step_figures ;;
  verify)    step_verify ;;
  full)      step_sanity; step_core; step_classical; step_coverage; step_improved
             step_transfer; step_indist; step_ablation; step_figures; step_verify ;;
  *) echo "unknown mode: $MODE"; exit 2 ;;
esac
echo "[run_all] done ($MODE). Results: $R/  Logs: $LOG"
