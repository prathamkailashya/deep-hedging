# Repository inventory (as found on 2026-12-16)

Top level `Thesis/` is **not** a git repository. It contains three project
trees, archives and reference PDFs:

| Path | What it is | Git | Role in revision |
|---|---|---|---|
| `deep_hedging_new/` | **The ICAIF 2026 research repository** (code, result JSONs, manuscript `paper/icaif2026.tex`, verification script). Last commit `7d0c6cc`; remote `github.com/prathamkailashya/deep-hedging`. | yes | Primary source. Imported read-only by the revision harness. Never modified. |
| `deep_hedging/` | Earlier thesis-era project (3SCH/RSE/W-DRO-T reports, poster). Holds `icaif_paper.pdf` (byte-identical to `deep_hedging_new/icaif2026.pdf`) and **`icaif_reviews.pdf`** (the three reviews). | yes | Source of the reviews only. |
| `deep_hedging copy/` | Duplicate of `deep_hedging/` (same HEAD `609dc0d`). | yes | Not used. |
| `*.zip` (`deep_hedging*.zip`, `deep_hedging_new.zip` 474 MB) | Snapshots of the above. | — | Not used. |
| `combined_report*.tex`, `references.bib` | Thesis-era long reports. | — | Not used (superseded). |
| Reference PDFs (Kozyra 2019 thesis, Buehler et al. `deephedging.pdf`, books) | Third-party material. | — | Background reading only; not redistributed. |
| `journal_revision/` | **This revision** (created 2026-12-16). | (inside non-git `Thesis/`) | All new code, results, manuscript. |

## `deep_hedging_new/` layout (evidence path)
* `src/` — library: `env/heston.py` (Euler, full truncation), `env/market_env.py` + `env/data_generator.py` (in-distribution simulator; features include latent variance), `models/kozyra_models.py::HedgingLSTM` (2×50 LSTM, δ = 1.5·tanh), `train/losses.py` (CVaR = mean of top-⌊0.05B⌋ losses; entropic = log-mean-exp, λ=1), `hedgers/` (`three_stage.py`, `rse.py`, `w_dro_t.py`, `w_dro_t_adaptive.py`, `no_trade_band.py`, …).
* `experiments/` — one runner per experiment (`walk_forward_backtest.py` defines markets, windows, features, evaluation; `wf_sim2real.py` simulator→real; `wf_mechanism.py`; `wf_generality.py`; `wf_rolling_retrain.py`; `wf_cross_market.py`; `wf_band_pilot.py`; `wf_variants_pilot.py`; in-distribution scripts).
* `analysis/` — `walk_forward_bootstrap.py` (paired circular block bootstrap), `ladder_bootstrap.py`, `coverage_curve.py`, `plot_pub.py`, `verify_paper_numbers.py`.
* `results/` — committed JSONs (per-window P&L retained) and run logs.
* `config/` — `seeds.json`, `experiment_manifest.json` (every experiment's command, seeds, outputs).
* `tests/` — causality regression test + import tests.
* `archive/` — superseded iterations (one script on the evidence path: `archive/jaws_research/experiments/ablation.py`, the DRO radius sweep).
* `docs/` — prior internal audits (`REVIEWER_AUDIT.md`, `ICAIF2026_AUDIT.md`, `SUBMISSION_READINESS*.md`), packaging and Colab notes.

## Data
No price data is stored in the repositories; all experiments download daily
adjusted closes from Yahoo Finance via `yfinance` at run time (`SPY`, `^NSEI`,
`^GDAXI`). The revision caches hashed snapshots in `journal_revision/data/raw/`
with `data/data_manifest.json`.

## Compute provenance of the original results
Per `docs/REVIEWER_AUDIT.md` (pass 5) the 5-seed OOD battery and cross-market
runs were executed on Google Colab (CUDA); other runs on Apple MPS. MPS is not
bit-deterministic at fixed seed (documented ~15% drift on RSE crisis cells).
Revision runs are on CPU (`torch.set_num_threads(1)`, deterministic per seed).
