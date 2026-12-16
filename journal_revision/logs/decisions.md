# Decision log

Each entry: date, decision, reason, alternatives considered.

1. **2026-12-16 — Location of the revision.** `Thesis/journal_revision/` (as
   instructed), next to the original repos; `Thesis/` itself is not a git
   repository, and the original research repo `deep_hedging_new/` is never
   modified. The revision imports it read-only (`shared_utilities/harness.py`).
   *Alternative:* a branch inside `deep_hedging_new` — rejected for now because
   its `.gitignore` excludes `*.tex`, `*.bib`, `*.pdf` and `paper/`, and because
   pushing is an outward-facing action requiring the author's confirmation.

2. **Matched training procedure for all new measure comparisons.** Fixed
   batch 64 (with replacement), fixed U=3000 updates (60/40 CVaR/entropic split,
   same learning rates as the original), per-path normalisation to S0=100,
   training friction 10 bp (unchanged from the original to stay comparable).
   Reason: the original comparisons confound measure with batch size, update
   count and P&L units (methodology_audit A2–A3). *Alternatives:* fixed epochs
   (rejected: confounds n with updates); training at deployment friction
   (rejected: would change every arm relative to the paper; disclosed instead).

3. **No checkpoint restoring.** The original restored the best stage-1 state by
   *training* CVaR; there is no validation set in the deployment protocol, so the
   revision uses the final iterate.

4. **CPU, single-threaded kernels.** MPS is not bit-deterministic; CPU with
   one thread per process is deterministic per seed. Thread oversubscription
   (OpenBLAS + torch, 18 threads/worker) was found and fixed at 14:24 by setting
   OMP/OPENBLAS/MKL/VECLIB threads to 1; completed job files were kept (they are
   unaffected: oversubscription changes speed, not arithmetic).

5. **Inference policy.** No window-level intervals on single-episode cells
   (n ≤ 30). Paired circular block bootstrap only with L=30 (whole windows) and
   only on cells with ≥ 8 non-overlapping 30-day periods. Confirmatory claims
   rest on sign tests across independent units (episodes, held-out cells).
   `P*` is reported as a bootstrap probability, never as a p-value.

6. **E4 seeds reduced 5 → 3 before execution** (fanless M1 throttles to
   ~25 s per training amortised; registry amended before the runs started).

7. **E5 selection rule frozen in code before held-out data are loaded**; the
   selection file is hashed into `execution.log`.

8. **W-DRO-T matched budget → Colab.** The double backward through attention is
   ~18 min per (market, seed) on this machine; a notebook
   (`colab/run_gpu_experiments.ipynb`) runs it on a GPU. A naive
   `WDROTrainer.train(epochs=50)` would silently drop the DRO phase; the matched
   arm calls the phases directly (30 CVaR + 20 DRO-entropic).

9. **Journal template.** Official QF class `rQUF2e.cls` + `rQUF.bst` from
   `https://files.taylorandfrancis.com/rqufLatex.zip` (not the generic Interact
   class). Requires `\RequirePackage[2018-12-01]{latexrelease}` (as in the
   official guide) to compile with a current TeX engine (tectonic).

10. **Authorship metadata.** The manuscript carries placeholder author /
    affiliation / ORCID fields; QF review is single-blind, so the author must
    fill them before submission (not inferred from file paths).

11. **Paired metric changed to points of the control's CVaR** (2026-12-16,
    after first E1 aggregation): per-seed relative differences are ill-defined
    when the reference policy's CVaR is near zero or negative (some n=24
    policies). All paired comparisons use 100·(CVaR_A − CVaR_B)/CVaR_BS.
12. **E2c registered after inspecting E1/E2** — labelled exploratory in the paper.
13. **E10/E11 registered** after the user asked whether every reviewer point
    was covered (one architecture / one payoff). E11 failed its registered
    criterion for the support ordering; the paper's support claim was scoped
    to ATM calls in the abstract, introduction, §5, §7, discussion and
    conclusion.
14. **E5 rerun after a transient data failure** (yfinance empty frame); the
    frozen selection file from the first attempt was reused, not recomputed.
15. **Verification-suite bug found and fixed**: the page-count check passed
    vacuously (0 pages read from a compressed PDF); replaced by pypdf.
16. **Execution queue**: E5 was moved before E2b/E4 because it is the
    confirmatory experiment.
