# Deep Hedging Out of Distribution

Code and result artefacts for a deployment study of deep hedging under
transaction costs: how much of the method's in-distribution advantage over a
classical delta hedge survives when the deployed regime is not the trained one,
what causes the loss, and which of the standard remedies actually repairs it.

The study runs a leakage-tested **out-of-distribution protocol on raw SPY and
NIFTY-50 OHLCV** with strictly trailing features, a **recalibrating classical
control**, paired **moving-block-bootstrap** intervals, a **training-regime
coverage** experiment, a **rolling-retrain probe**, **cross-market transfer**,
and a **no-trade-band** overlay.

> The manuscript (`paper/`, LaTeX) is compiled separately and is deliberately
> not part of the published code artefact — see `.gitignore` and
> `docs/PACKAGING.md`.

## Findings

Every claim below is regenerated from the committed JSONs by
`analysis/verify_paper_numbers.py`.

| | Finding | Evidence |
|---|---|---|
| 1 | **In distribution the literature replicates.** RSE attains the lowest CVaR₉₅. | no-cost −3.29% vs LSTM (*d*=−7.41, 10 seeds); cost-inclusive −2.5% (*d*=−5.16); both beat the BS-Δ control |
| 2 | **Out of distribution the advantage reverses.** Calm-trained hedgers land 14–62% above a per-step recalibrating BS-Δ control on real crisis windows — while trading *less*. An accuracy failure, not a cost failure. | significant on both GFC cells (*P*=0.01, *P*=0.00); control turnover 2.1–2.3 vs 0.76–1.07 for the networks |
| 3 | **The cause is a training-support gap, and coverage repairs most of it.** Retraining on a regime-spanning simulator (σ ∈ [15%, 80%]) recovers 23–29% of the tail and shrinks cross-seed dispersion ~10×, at ~2% on the calm cell. | `experiments/wf_sim2real.py` |
| 4 | **Recency is not support.** Refitting on trailing *real* windows does not help, and is significantly counterproductive where the trailing window is calmer than the original one. | pre-Lehman refit +105% worse (*P*=0.00) |
| 5 | **The Wasserstein-DRO penalty is numerically inert.** ε-sweep flat to <0.03% even under a simulated stress measure; a vol-conditioned radius reproduces the constant-radius policy to 3 s.f. | `archive/jaws_research/experiments/ablation.py`, `experiments/dro_penalty_share.py` |
| 6 | **Where coverage is unattainable, adaptivity pays.** Calm-trained RSE is the best acute-crash policy in the study, and the responsiveness/parsimony ordering survives US↔India transfer. | −33.2% vs LSTM, *P*=1.00 |
| 7 | The **no-trade-band overlay** cuts turnover 27–48% at iso-CVaR on the low-friction book; it does not help high-friction crisis cells. | `experiments/wf_band_pilot.py` |

## Hedgers

| Model | Idea |
|---|---|
| **LSTM** | recurrent hedger, two-stage CVaR→entropic curriculum — the baseline |
| **3SCH** | replaces the abrupt curriculum switch with a continuous homotopy |
| **RSE** | regime-switching ensemble: frozen LSTM/Transformer/signature experts gated on market-microstructure statistics |
| **W-DRO-T** | causal Transformer trained against a Wasserstein ambiguity ball (Blanchet–Murthy dual penalty) |
| **BS-Δ** | Black–Scholes delta recomputed each step from trailing realised volatility; optional Whalley–Wilmott band — the classical control |

## Install

```bash
pip install -r requirements.txt          # the CORE block is sufficient
```
Python 3.10+, PyTorch 2.1+. Device auto-detected (CUDA → MPS → CPU).

## Reproduce

```bash
python scripts/sanity_check.py            # fast smoke test: model forwards + causality test
bash   scripts/run_all.sh core            # OOD battery (5 seeds) + block-bootstrap CIs
bash   scripts/run_all.sh classical       # recalibrating BS-Δ control (+ band)
bash   scripts/run_all.sh coverage        # regime-spanning training + rolling retrain
bash   scripts/run_all.sh transfer        # cross-market transfer US↔India
bash   scripts/run_all.sh indist          # in-distribution 10-seed + TC + control row
bash   scripts/run_all.sh improved        # band overlay, adaptive-DRO, RSE variants
bash   scripts/run_all.sh ablation        # Wasserstein-radius sweep + penalty share
bash   scripts/run_all.sh full            # everything, then figures, then verification
```

Then check the paper against the artefacts, and redraw its figures:
```bash
python analysis/verify_paper_numbers.py   # recomputes every number in paper/icaif2026.tex
python analysis/plot_pub.py               # paper/figures/fig{1,2,3}*.pdf
```

Single experiment for debugging:
`bash scripts/run_single_experiment.sh {walkforward|band|transfer|wdrot|rse}`.

On a GPU use **Google Colab** — see **`docs/COLAB_RUN.md`** (the W-DRO-T double
backward is ~6× faster on CUDA than on Apple MPS).

## Layout

```
src/                    library
  env/                    Heston / Bates simulators, market environment
  features/               feature engineering, path signatures
  models/                 LSTM, transformer, baselines
  train/                  trainers, entropic and CVaR losses
  eval/  utils/           evaluation, statistics, config
  hedgers/                the studied policies: three_stage, rse, w_dro_t,
                          w_dro_t_adaptive, rse_improved, no_trade_band
experiments/            one runner per experiment in the evidence chain
  walk_forward_backtest.py    causal OOD battery on raw OHLCV (per-window PnL)
  wf_classical_baseline.py    BS-Δ control + Whalley–Wilmott band (K tuned on TRAIN only)
  wf_sim2real.py              training-regime coverage: σ ∈ [15%,80%] → real crises
  wf_rolling_retrain.py       recency-vs-support probe (trailing 3y refits)
  wf_cross_market.py          cross-market transfer, frozen weights, destination friction
  wf_band_pilot.py            no-trade-band sweep
  wf_variants_pilot.py        adaptive-DRO control; friction-aware / rich-feature RSE
  in_distribution_benchmark.py  10-seed Heston benchmark
  full_tc_validation.py       10-seed rerun with the cost term charged in evaluation
  indist_bs_control.py        in-distribution control row
  dro_penalty_share.py        size of the DRO dual penalty relative to the loss
analysis/               everything that reads results and writes nothing but analysis
  walk_forward_bootstrap.py   paired circular moving-block bootstrap (configurable --ref/--models)
  verify_paper_numbers.py     recomputes every manuscript number; exits non-zero on mismatch
  plot_pub.py                 the paper's three figures
  analyze_band.py             band-sweep summary
scripts/                orchestration: run_all.sh, run_single_experiment.sh,
                        push_results.sh, sanity_check.py
config/                 seeds.json (seed registry), experiment_manifest.json
                        (every experiment: script, command, seeds, outputs, conventions)
results/                the provenance for every number in the paper
  in_distribution/ ood/ coverage/ retraining/ transfer/ band/ variants/ dro/ logs/
tests/                  causality regression test + import tests
paper/                  LaTeX submission (gitignored)
archive/                superseded and legacy material, kept for provenance
```

Result JSONs share one schema: `state[market][cell][model][seed] = metrics`,
with a per-window `pnl` list so any comparison can be re-bootstrapped.
Bootstraps live beside their inputs as `*_bootstrap.json` and carry a `meta`
block recording B, the RNG seed, the reference model and the block-length rule.

`archive/` holds earlier iterations of the project (`legacy_experiments/`,
`new_experiments/`, `final_audit_experiments/`, `new_approaches/`,
`jaws_research/`), superseded scripts and results, and earlier manuscripts.
None of it is on the evidence path with one exception:
`archive/jaws_research/experiments/ablation.py` runs the Wasserstein-radius
sweep, whose per-seed output is `results/logs/173448_python.log`.

## Reproducibility

- Seeds in `config/seeds.json`; every experiment enumerated in
  `config/experiment_manifest.json` with its command, seeds and outputs.
- `analysis/verify_paper_numbers.py` is the gate: no number enters the
  manuscript that it cannot regenerate from a committed artefact. It currently
  reports **174 passed, 0 failed**.
- Report the cross-seed spread **and** the block-bootstrap intervals: MPS is
  not bit-deterministic at a fixed seed (~15% drift on RSE crisis cells); CUDA
  is much tighter. For maximal determinism on CUDA set
  `torch.use_deterministic_algorithms(True, warn_only=True)` and
  `CUBLAS_WORKSPACE_CONFIG=:4096:8`.
- Every `x ± s` reported in the paper is a cross-seed mean with a **population**
  s.d. (ddof=0); every `P` is `P(improve) = Pr[ΔCVaR < 0]` under the paired
  bootstrap.
- Known open item: the RSE expert/regime-count ablation predates the current
  archiving convention — see `open_provenance` in
  `config/experiment_manifest.json`.

## Anonymity

This repository is written to be publishable under double-blind review: the
tracked tree carries no author name, affiliation, institutional e-mail or
identifying filename, and no third-party material. `docs/PACKAGING.md` has the
checklist and the exact commands. Verify before any push:

```bash
git ls-files | xargs grep -ril "<your name>\|<your institution>" ; echo "(empty = clean)"
```
