# Experiment inventory: every ICAIF manuscript result → code → artefact → audit status

Original repository: `deep_hedging_new/` (git `7d0c6cc`). Manifest:
`config/experiment_manifest.json`. Verification: `analysis/verify_paper_numbers.py`
(re-run 2026-12-16: 369 passed, 0 failed). Tests: `pytest tests/` (8 passed).

| Paper item | Claim (short) | Script | Artefact(s) | Seeds | Audit status (see methodology_audit.md) | Revision action |
|---|---|---|---|---|---|---|
| Table 1, no-cost column | RSE lowest in-dist CVaR95, −3.29% vs LSTM, p=8.2e−10 | `experiments/in_distribution_benchmark.py --all --r 0` | `results/in_distribution/results_full_20260713_200631.json`, `statistical_analysis.json` | 10 | Networks see latent variance; control is constant-σ delta (B2). 80 epochs all. | Keep as implementation check only; disclose information sets |
| Table 1, cost-incl. & turnover | LSTM 3.413, RSE 3.326, BS 3.556 | `full_tc_validation.py`, `indist_bs_control.py` | `full_tc_validation_results.json`, `indist_bs_control.json` | 10 | as above; only 2 architectures | Appendix |
| Table 2 | calm-trained LSTM 14–62% above control on crises | `walk_forward_backtest.py`, `wf_classical_baseline.py` | `results/ood/walk_forward_ci_results.json`, `wf_with_classical.json`, `wf_classical_bootstrap.json` | 5 (MPS) | Valid paired design; CVaR on acute cells = 2 windows (D1); SPY-GFC not significant at L=30 (D3); episode-level: gap = one episode per cell (D4) | Re-stated with episode analysis (E8); acute cells as case studies |
| Fig. 1 (risk–cost frontier) | networks trade less than control | `analysis/plot_pub.py` | from Table 2 artefacts | 5 | Turnover fact is sound; "accuracy not cost failure" OK as description | Keep, re-drawn |
| §5.3 regime-spanning repair | σ∈[15%,80%] sim improves 23–29% | `wf_sim2real.py --regime spanning` | `results/coverage/wf_sim2real_results.json` | 3 | Confounded: units, batch, updates (A3) | Superseded by E2 |
| Fig. 2 coverage ladder | min at σmax≈0.2–0.3; 1.1 costs 24–90% | `coverage_dose_response.sh` → `wf_sim2real.py --vol-hi` | `coverage_dose_response.json`, `coverage_curve.json`, `ladder_bootstrap_*.json` | 3 (5 at endpoints) | Valid *within-simulator* intervention (A4); discrete σ grid; selection on test cells (A6) | E1 (× n), E4 (params), E5 (held-out) |
| (unreported) sample-size ladder | n ∈ {750…40,000} at σ∈[0.15,0.20] | `sample_size_ladder.sh` | `coverage_dose_response.json` `*_hi0.2_n*` | 3 | Confounded by updates (A1) but already contradicts "n is the lever" | E1 |
| Table 3 mechanism | stride 30 +43…198%; B=1<B=5<B=10 | `wf_mechanism.py` | `results/coverage/wf_mechanism.json` | 3 | stride-30 arm ≈ 50 updates (A2); real vs bootstrap arms differ in units/batch/updates (A3) | E2 |
| §5.3 put / 60-day / DAX / jumps | ordering preserved; jumps hurt 7/9 | `wf_generality.py` | `results/generality/wf_generality.json` | 3 | Same confounds as Table 3 for the real arm; results only in text (R3.8) | Appendix table, flagged as original-protocol results |
| §5.3 retraining | trailing 3y refit doesn't help | `wf_rolling_retrain.py` | `results/retraining/*.json` | 3 | Paired design OK; one market | Appendix, as exploratory |
| §5.4 DRO inert | ε sweep moves CVaR < 0.03% | `archive/jaws_research/experiments/ablation.py` (log parsed) | `results/logs/173448_python.log` | 3 | Penalty is on feature gradients (H3); evaluated on a *simulated* stress measure | Keep as negative result, scope narrowed |
| §5.4 adaptive radius | reproduces constant-radius policy | `wf_variants_pilot.py --which wdrot` | `results/variants/wf_wdrot_results.json` | 3 | OK | Appendix |
| §5.5 RSE −33.2% acute crash, P=1.00 | the only Holm-surviving architectural effect | Table 2 artefacts + `walk_forward_bootstrap.py` | `walk_forward_ci_bootstrap.json`, `sensitivity/*_L30.json` | 5 (MPS) | Rests on 2 windows; L=30 degenerate; RSE has no entropic stage (E2); no gate evidence (F); null on NIFTY COVID | E6 decomposition; claim to be withdrawn if not supported |
| §5.5 transfer | SPY-trained RSE on NIFTY crash −25.5% | `wf_cross_market.py` | `results/transfer/*.json` | 3 | acute-cell inference issue | Appendix/exploratory |
| §5.6 band overlay | K=0.6 cuts turnover 27–34% | `wf_band_pilot.py` | `results/band/*.json` | 3 | OK (descriptive) | Appendix |
| §5.6 friction ordering | "RSE best at 3 bps, W-DRO-T at 18 bps" | Table 2 | — | 5 | No policy trained at its deployment friction (E3 in audit) | Removed |
| §6 deployment recipe | practitioner advice | — | — | — | Not supported for traded options (G1) | Removed |

## New experiments (revision)
See `experiments/experiment_registry.csv` (registered before execution) and
`README.md` for commands. Raw outputs: `results/raw/`; summaries:
`results/processed/`; inference: `results/statistical_analysis/`.
