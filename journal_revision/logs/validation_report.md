# Validation report (independent-referee pass)

Date: 2026-12-16. Scope: the revised manuscript (`manuscript/main.tex`, PDF in
`submission/manuscript.pdf`), the revision code and results in this folder,
and their relation to the original study in `../deep_hedging_new/`.

Verification commands actually executed (outputs in `logs/`):
* `deep_hedging_new/analysis/verify_paper_numbers.py` — **369 passed, 0 failed** (original paper vs original artefacts).
* `deep_hedging_new: python -m pytest tests -q` — **8 passed** (incl. feature-causality test).
* `experiments/shared_utilities/verify_revision.py` — see §6 (output in `logs/verify_revision_output.txt`).

---

## 1. Scientific audit — does the evidence support each main conclusion?

| Conclusion in the revised paper | Evidence | Verdict |
|---|---|---|
| A calm-trained hedger carries 50–62% more CVaR95 than the recalibrating delta on both GFC cells | Two independent run sets (original GPU/MPS artefacts; deterministic CPU rerun), worse on 10/10 seeds per cell; NIFTY GFC window-level P*(L=30)=0.02 | **Supported**, with the stated caveat that SPY GFC is not supported at L=30 and the gap is concentrated in 1–2 extreme episodes per cell |
| COVID cells are single-episode case studies whose sign depends on the seed | m_n = 2 tail windows; per-seed range −3% to +66% (SPY) | **Supported**; no inferential claim rests on them |
| Overlapping calm windows are worth only 40–120 independent paths for out-of-period tail risk | E14 calibration on an i.i.d.-bootstrap grid: n* = 42, 54, 72, 121 (crisis cells), 176 (2021); the earlier "≈24" reading of a coarse grid was too low and has been corrected | **Supported** (interpolated on a 7-point grid; 5 seeds) |
| Independence between paths, not path realism, is what overlapping windows lack | E2: bootstrap (B=1 and B=10) of the same returns beats overlapping windows at n=722 on 5/5 cells (21–22/25 pairs) | **Supported** |
| More training on overlapping windows worsens out-of-period tail risk | E2b: +26–85% (U=600) → +166–304% (3,000) → +269–360% (7,800) | **Supported** (3 seeds at the alternative budgets) |
| Path count matters up to ~10³, then mostly reproducibility / protection against over-training | E1 (5 seeds × 3 supports) and E2b | **Supported**; the threshold "~10³" is read off a grid {24, 96, 722, 3000, 40000} and is approximate |
| Moderately elevated volatility support beats crisis coverage | E1 (n ≥ 722, 5/5 cells), E4 (5 parameter sets, 5/5 cells each), E5 held-out (23/24 period cells; 6/6 periods) | **Supported**, the strongest result of the paper |
| Mechanism: CVaR draws its tail from the most volatile mixture component | Tail-composition diagnostic + Proposition 1 (proved for scale mixtures) | **Supported as a mechanism consistent with the data**; not demonstrated causally (tail composition was measured, not manipulated). The paper says so |
| Selected measure beats calm real windows out of sample | E5: 20/24 period cells, 28/32 overall; 5/6 periods | **Supported at the matched budget**; the paper states that at the shorter original budget the gap is smaller |
| Selected measure beats the classical control out of sample | 19/24 new-period cells, but only 2/8 crisis cells of new markets | **Partly**: the paper reports both and does not claim dominance over the control in crises |
| RSE gate uses no regime information | E6: gated vs constant-weight mixture of the same experts within −0.2…+2.7 points on every cell; weights range ≤ 0.14 | **Supported**; ICAIF claim withdrawn |
| A correctly scaled W1 penalty helps but does not repair the measure | E9b (3 seeds): −8…−136 points on 5/5 cells; GFC still 3–4× control | **Supported** at the tested radii; larger radii untested (stated) |
| Volatility level explains about half the Heston–bootstrap gap | E2c (exploratory; registered after E1/E2 had been seen) | **Exploratory**, labelled as such |
| Orderings hold at deployment friction | E13: 5/5 cells for all three orderings | **Supported** |
| Orderings hold with market-implied premium and an implied-vol control | E12: 5/5 dev cells (also at 0.8×IV); held-out SPY/NIFTY 6/8 and 7/8 | **Supported**; best learned policy is 6–16% worse than the IV control on crisis cells — stated |
| Orderings hold for a second architecture | E10 (feedforward hedger): all registered orderings on 5/5 cells | **Supported** (3 seeds) |
| Orderings hold for a second payoff | E11 (95% OTM put): source/path-count orderings 4–5/5; **support ordering 3/5 — registered criterion failed** | **Support claim restricted to ATM calls**; reported as a negative result in §7.2, abstract, introduction, discussion and conclusion |

**Controls and fairness.** All revision comparisons of training measures use one
training procedure (batch, updates, units, friction, seeds identical).
Architecture comparisons use the original schedules plus matched-epoch arms;
the W-DRO-T matched-budget run is not done (GPU) and nothing depends on it.

**Assumptions stated:** synthetic options at zero premium; 10 bp training
friction; in-window volatility estimator; Euler/full-truncation Heston; data
from Yahoo Finance (adjusted).

## 2. Statistical audit
* Every interval is regenerable: per-window P&L is stored for every run;
  bootstrap RNG seeds fixed (12345); `analyze.py` regenerates all summaries
  (checked bit-identical by `verify_revision.py`).
* Dependence: windows overlap over 30 days; block length L=30 used for every
  reported interval; intervals reported only on cells with ≥ 8 non-overlapping
  30-day periods; degeneracy of L ≥ n demonstrated and avoided.
* Replication units: seeds replicate training randomness only; market evidence
  is counted in cells/episodes; held-out cells sharing a calendar period are
  treated as dependent (period-level sign tests reported).
* Multiple comparisons: the confirmatory family is the pre-registered E5
  hypotheses (H5a–c); with 24 primary cells, H5a (p=0.002) and H5b (p<10⁻⁵)
  survive a Holm correction over the three tests; H5c does not (p=0.45) and is
  reported as not supported on new periods. All development-cell comparisons
  are described with counts, not p-values.
* Known limitation: with five development cells a cell-level sign test cannot
  reach p<0.0625; stated in §5.

## 3. Mathematical audit
* Eq. (1) P&L, Eq. (2) CVaR (Rockafellar–Uryasev), Eq. (3) estimator with
  explicit m_n, Eq. (4) features: consistent with the code (`walk_forward_backtest.py`,
  `wf_sim2real.py`); τ-grid quirk disclosed.
* Entropic risk defined as λ⁻¹ log E e^{−λX}; λ=1 in training P&L units; its
  lack of positive homogeneity is stated and is why units matter.
* Proposition 1: proof checked (Mills ratio; slow variation). Scope stated
  (stylised scale mixture; hedging error ≈ proportional to σ).
* DRO: the first-order dual term is stated with its conditions; the
  implementation error of the original (≈1/(B√T)) is derived and measured.
* Notation: one symbol per object across sections (checked: L loss, X P&L,
  n paths/windows, m_n tail count, U updates, B batch, L block length — the
  last two are disambiguated in context; "B" is also the bootstrap block in
  §3.2 and is written $B$=1/10 there).

## 4. Reproducibility audit
* Seeds and configurations: `experiments/experiment_registry.csv`, per-run JSON
  (`spec`, `seed`, `U`, `batch`).
* Raw vs processed: `results/raw/` (one file per run) vs `results/processed/`.
* Data: hashed snapshots, `data/data_manifest.json`.
* Commands and environment: `README.md`; execution order and timing:
  `logs/execution.log`; all decisions: `logs/decisions.md`.
* Determinism: CPU, single-threaded; reruns of a job reproduce its JSON.

## 5. Editorial audit
* Contribution stated in the abstract and §1 (training-measure study; numbered
  findings), positioned against verified prior work (§1.1).
* Consistency checks performed: abstract ↔ results ↔ discussion ↔ limitations;
  withdrawn ICAIF claims listed in `submission/response_to_reviewers.md`.
* Remaining author actions: names/affiliation, funding, AI-use declaration,
  data DOI, ICAIF status in the cover letter.

## 6. Submission audit
`experiments/shared_utilities/verify_revision.py` (final run, 2026-12-16,
after E12–E15): **60 passed, 0 failed** (`logs/verify_revision_output.txt`):
6 processed summaries regenerate bit-identically from the raw runs (a
first run after adding E13/E14 failed this check because the stored summary
predated those runs; regenerating and re-running passed, confirming
determinism); all 15 generated tables are up to date; 28 in-text numerical
claims agree with the results; the frozen E5 selection file matches the hash
logged before the held-out run; every raw-result directory maps to registered
experiments (5 checks); the manuscript compiles with no undefined references
or citations; abstract 196 words (limit 200); 27 pages (limit 35); no
placeholder left in the sections. An earlier version of the page-count check
passed vacuously (0 pages read from a compressed PDF) and was replaced by a
pypdf count.

Other build facts: main text ≈ 9,700 words (≈ 11,500 including tables and
references; enter in the submission form). The `rQUF2e` class (2014) emits an
"Overfull \vbox (741pt) while \output is active" warning on every page under
the 2018 `latexrelease` rollback; rendered pages were inspected and are
complete — it is a class artefact. LaTeX source zip:
`submission/latex_source.zip` (43 files); cover letter compiles.

Not checked automatically and left to the author: author metadata, funding,
AI-use and data-availability statements, ICAIF status, live check of the
journal instructions.

## 7. Overall assessment (as a critical referee)
**What is now solid.** The central empirical claims rest on controlled,
pre-registered comparisons in which only the training measure changes, with
out-of-sample replication on 32 cells (24 in untouched periods) and robustness
to Heston parameters, optimisation budget and architecture. The statistical
treatment is honest about the number of independent crisis episodes, and no
claim depends on a single-episode cell. Every table is generated from stored
per-run results and every number checked by script.

**What a demanding referee could still raise.**
1. No historical traded option prices (not publicly available); partially addressed with exchange implied-volatility indices (E12), which carry no smile or spreads and exist only for SPY and NIFTY.
2. The support result does not extend to an OTM put (now stated); a reader
   may ask for a payoff-dependent rule.
3. The effective path count n* is interpolated on a 7-point grid.
4. Two development markets; held-out cells share calendar periods.
5. Costs proportional only (training friction itself is no longer a limitation: E13).
6. The mechanism (tail composition) is measured and motivated by a stylised
   proposition, not manipulated directly.
7. W-DRO-T at matched budget was not run (GPU); nothing depends on it.

**Readiness.** Scientifically, the manuscript is a substantial and genuine
improvement over the ICAIF version and is defensible as an original article
for *Quantitative Finance*. It is **not yet ready to submit** until the author
completes the metadata and declarations (`submission/submission_checklist.md`,
items marked ⚠️), reads the full text in their own voice, and deposits the
supplementary material. No outcome of peer review can be guaranteed.
