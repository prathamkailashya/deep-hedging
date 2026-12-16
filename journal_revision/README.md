# Journal revision: CVaR deep hedging under distribution shift (target: *Quantitative Finance*)

This folder turns the ICAIF 2026 submission #314 into a journal manuscript.
It contains the audit of the original study, new controlled experiments, their
raw and processed results, and the revised LaTeX manuscript in the official
*Quantitative Finance* class.

**Nothing outside this folder is modified.** The original research repository
`../deep_hedging_new/` (git `7d0c6cc`) is imported read-only by
`experiments/shared_utilities/harness.py`.

## Status (2026-12-16)
All registered experiments ran locally (E1, E2, E2b, E2c, E4, E5, E6, E7-local, E8, E9b, E10, E11; 586 trained policies, 0 failures);
`verify_revision.py`: 46 passed, 0 failed; manuscript 25 pages, abstract 197 words. Not run: E7 W-DRO-T at matched budget (GPU; `colab/`).
Author actions before submission: `submission/submission_checklist.md` (⚠️ items).

## Main results (details: `logs/validation_report.md`, `submission/response_to_reviewers.md`)
| Question | Answer (evidence) |
|---|---|
| Does calm-real training fail out of regime? | Yes on both GFC cells (+50–62% vs the recalibrating delta, all seeds of two run sets), but the gap comes from 1–2 extreme episodes per cell; COVID cells are single episodes (E8) |
| Why is a calm real window a poor CVaR training measure? | Its 722 overlapping windows have 3–4 distinct tail episodes and are worth only n* = 42–121 independent paths; more training makes it worse (E2, E2b, E14) |
| Does path count matter? | Strongly up to ~10³ independent paths, little beyond except as protection against over-training (E1, E2b) |
| Narrow vs wide volatility support? | For ATM calls, [0.15,0.30] beats [0.15,1.10] on every development cell, under 5 alternative Heston parameterisations, at 3 budgets, for a second architecture, and out of sample (23/24 held-out period cells). **Not** for a 95% OTM put (3/5 cells) (E1, E4, E5, E10, E11) |
| Mechanism | CVaR draws its tail from the most volatile mixture component (92% from σ ≥ 0.96 for [0.15,1.10]); Proposition 1 |
| RSE regime gating | Does not use regime information — claim withdrawn (E6) |
| Traded-option information | Premium at exchange implied vol (VIX/VIX3M, India VIX) + implied-vol control: orderings unchanged; best learned policy 6–16% worse than the IV control on crisis cells (E12) |
| Training friction | Orderings unchanged when trained at deployment friction (E13) |
| Wasserstein penalty | ICAIF "inert" result was a 1/(B√T) scaling bug; a correctly scaled penalty helps on 5/5 cells but leaves calm-real policies 3–4× the control on GFC (A3, E9b) |

## Directory guide

```
journal_revision/
├── README.md                         this file
├── research_audit/
│   ├── repository_inventory.md       what is where in Thesis/
│   ├── reviewer_analysis.md          the three reviews → objections → resolution plan
│   ├── experiment_inventory.md       every ICAIF result → script → artefact → audit status
│   ├── methodology_audit.md          scientific / statistical / mathematical audit (A–H)
│   ├── literature_review.md          verified related work + originality assessment
│   └── literature_verification_raw.md  source-by-source verification log (quotes, DOIs)
├── experiments/
│   ├── experiment_registry.csv       hypotheses, predictions, acceptance criteria (written BEFORE running)
│   ├── shared_utilities/
│   │   ├── harness.py                cached data, training measures, matched trainer, evaluation
│   │   ├── analyze.py                aggregation + paired inference → results/processed/
│   │   ├── figures.py                all manuscript figures → results/figures/, manuscript/figures/
│   │   └── tables.py                 all manuscript tables (LaTeX) → manuscript/tables/
│   ├── new_experiment_01/run_measure_factorial.py   E1, E2, E2b, E4
│   ├── new_experiment_02/run_rse_decomposition.py   E6, E7 (local part)
│   ├── new_experiment_02/run_matched_budget_wdrot.py E7 (GPU part; Colab)
│   ├── new_experiment_02/dro_penalty_scale.py       audit diagnostic A3
│   ├── new_experiment_02/run_dro_corrected.py       E9b
│   ├── new_experiment_03/stat_robustness.py         E8
│   ├── new_experiment_03/run_heldout_validation.py  E5 (frozen selection → held-out cells)
│   ├── run_queue.sh, run_queue2.sh   the sequence actually executed (see logs/execution.log)
├── data/raw/*.csv, data/data_manifest.json   hashed price snapshots (yfinance, auto_adjust)
├── results/
│   ├── raw/                          one JSON per training run (per-window P&L kept)
│   ├── processed/                    summaries (factorial_summary.json, rse_decomposition_summary.json, …)
│   ├── statistical_analysis/         E8 and held-out inference
│   ├── tables/, figures/             generated
├── manuscript/
│   ├── main.tex                      the revised paper (rQUF2e class)
│   ├── sections/, appendices/, tables/, figures/
│   ├── references.bib                verified bibliography
│   ├── rQUF2e.cls, rQUF.bst          official QF template (files.taylorandfrancis.com/rqufLatex.zip)
│   └── template_download/            the unmodified template package
├── submission/
│   ├── manuscript.pdf                compiled manuscript
│   ├── cover_letter.tex
│   ├── response_to_reviewers.md
│   └── submission_checklist.md
├── colab/run_gpu_experiments.ipynb   GPU-only experiment (W-DRO-T matched budget)
└── logs/  execution.log, decisions.md, validation_report.md, run_*.log
```

## Environment
Python 3.13 (Anaconda), PyTorch 2.8 (CPU), NumPy, SciPy, pandas, yfinance 0.2.66,
matplotlib; `tectonic` for LaTeX. All runs: CPU, **one thread per process**:

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONWARNINGS=ignore
```
(Without this, OpenBLAS and torch oversubscribe the cores ~15×.)

## Reproduce
From `journal_revision/`:

```bash
# 0. original verification suite (should print 369 passed, 0 failed; 8 tests pass)
(cd ../deep_hedging_new && python analysis/verify_paper_numbers.py && python -m pytest tests -q)

# 1. statistical audit of the original artefacts (E8, minutes)
python experiments/new_experiment_03/stat_robustness.py

# 2. controlled training-measure factorial (E1, E2), RSE decomposition (E6/E7-local)
python experiments/new_experiment_01/run_measure_factorial.py --groups E1,E2 --workers 6
python experiments/new_experiment_02/run_rse_decomposition.py --workers 2

# 3. held-out validation (E5): selection is computed from E1 and frozen BEFORE held-out data load
python experiments/new_experiment_03/run_heldout_validation.py --workers 8

# 4. robustness: budget (E2b), Heston parameters (E4), corrected DRO penalty (E9b)
python experiments/new_experiment_01/run_measure_factorial.py --groups E2b,E4 --workers 8
python experiments/new_experiment_02/dro_penalty_scale.py
python experiments/new_experiment_02/run_dro_corrected.py 8

# 5. analysis, tables, figures
python experiments/shared_utilities/analyze.py all
python experiments/shared_utilities/tables.py
python experiments/shared_utilities/figures.py

# 6. manuscript
cd manuscript && tectonic main.tex && cp main.pdf ../submission/manuscript.pdf
```
All runners are resume-safe (one output file per job; existing files are skipped).
Data are read from the hashed snapshots in `data/raw/`; delete a CSV to force a
re-download (levels may then differ slightly because adjusted closes are
back-adjusted for later dividends).

GPU part (W-DRO-T at matched budget): `colab/run_gpu_experiments.ipynb`
(step-by-step instructions inside).

## Compute notes
Apple M1 (fanless) with 8 GB RAM; ~41 s per 3,000-update LSTM training single-threaded, ~25–35 s
amortised with 6–8 parallel workers under thermal throttling. Wall-clock per stage is in
`logs/execution.log`.
