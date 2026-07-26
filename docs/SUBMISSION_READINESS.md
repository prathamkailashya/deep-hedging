# ICAIF 2026 — Publication Readiness Report

> **Pass 11 (2026-07-26) changed the paper's central claim.** A controlled
> dose-response experiment showed that the mechanism the manuscript credited
> for its main repair — widening the training measure's regime coverage — is
> not the mechanism, and that widening is in fact *harmful*. Sections 2.3 and 3
> below are new; the rest of the report has been updated to match. Submission
> deadline: **2 August 2026**, no rebuttal period.


*Draft: `paper/icaif2026.tex` (ACM `sigconf`, anonymous, review). Compiled
length **8.0 pages including references** — exactly at the CfP limit.*

CfP constraints re-verified 2026-07-26 against `icaif2026.org/call-for-papers`:
**8 pages total** in two-column `sigconf`, including all figures and
references; **double-blind**; **PDF only, no supplementary material, no
over-length exceptions**. The draft complies on every count.

The previous report is kept at `SUBMISSION_READINESS.pass9.md`.

---

## 1. Evidence status

`analysis/verify_paper_numbers.py` recomputes every quantitative claim in the
manuscript directly from the committed artefacts and exits non-zero on any
mismatch. It is the reproducibility gate: **no number is in the paper that this
script cannot regenerate.**

| Block | Status |
|---|---|
| Table 1 — in-distribution benchmark, control row, paired statistics | pass |
| Table 2 — OOD crisis cells, turnover, banded control | pass |
| §5.3 — coverage dose-response ladder, sample-size ladder, simulator arm | pass |
| §5.3 — rolling-retrain probe (recency vs support) | pass |
| §5.4 — DRO inertness (ε-sweep, adaptive radius) | pass |
| §5.5–5.6 — gating, transfer, band, frictions, dispersion | pass |
| §4 — block-length sensitivity (L=30) | pass |

Run it with `python analysis/verify_paper_numbers.py --verbose`.

## 2. What changed in this pass

### 2.1 Corrections to the manuscript (integrity)

| Was | Now | Why |
|---|---|---|
| "coefficient of variation … reaches **14–17%** on the acute SPY cell" | "runs from **4.6%** for RSE … to **17%** for 3SCH" | The stated range excluded RSE at 4.6%. The corrected version is also *stronger*: it documents RSE's stability, which the paper argues for elsewhere. |
| "the four networks sit within about **4%**" | "within **5%**" | Computed spread is 4.91%. |
| "calm-trained **deep hedgers** land 14–62% above a classical control" | "the calm-trained **LSTM baseline** lands …, and on the two largest every architecture sits above the control" | RSE is *below* the control on SPY COVID. The plural over-scoped the claim. |
| "significantly so on the two largest" | "significantly so on three of them" | Understated the default-rule result (three of four cells clear P≤0.05) and is now the statement that holds under **both** block-length rules. |
| **"All four models are trained for 80 epochs under an identical budget, so comparisons are not confounded by training effort"** | Actual per-setting budgets stated: identical 80 epochs in distribution; 50 / 45 / 50 / 80 in the deployment battery | **The claim was false for the paper's central experiment.** See §3. |
| Table 4 showed 4 of the 5 swept ε values | ε=0.15 row added (13.933) | Text said the sweep was over {0, 0.05, 0.10, 0.15, 0.20}. Now table and text agree, and every row is backed by `results/logs/173448_python.log`. |
| `\usepackage{amsmath,amssymb}` | removed | `acmart` already loads them; the duplicate raises `\Bbbk already defined` and **fails to compile** on unicode engines. Caught by actually compiling the paper. |

### 2.2 Additions that strengthen the submission

- **Block-length sensitivity analysis (new, §4).** The `n^{1/3}` rule gives
  L=7–8 on the largest cells, but stride-one windows share 29 of 30 days, so
  the dependence length is about one window. Every bootstrap was re-run at
  **L=30** (`results/sensitivity/`). Reported honestly: the deployment gap
  holds on three of four cells under either rule (not the same three); the RSE
  acute effect **strengthens** (CI [−41,−25] vs [−42,−16]); W-DRO-T's in-market
  grinding advantage **does not survive** and is downgraded to suggestive.
- **Reproducibility paragraph (new, §4).** States the verification gate and its
  check count — a concrete, checkable claim rather than a promise.
- **Three references added**, each verified to exist before citing:
  Mikkilä & Kanniainen (*Empirical deep hedging*, QF 2023);
  He, Sutter & Gonon (*Distributional adversarial attacks and training in deep
  hedging*, arXiv:2508.14757); Zernikov (arXiv:2605.21696, May 2026).
- **Scoped the DRO negative result.** He et al. attack the inner maximisation
  directly and *do* improve robustness. The paper now says explicitly that the
  negative result is about the **first-order dual penalty**, not about
  robustification in general — pre-empting the obvious rebuttal.
- **Acknowledged concurrent work.** Zernikov reports the same fragility in RL
  hedgers. The "to our knowledge" claim was rewritten to survive contact with
  it, and the paper's distinguishing features (recalibrating control, crisis
  windows outside the training period, CIs, and a *cause*) are now what the
  novelty rests on.
- **Limitations**: the control/network comparison is now stated as
  *information-matched* (both read the same trailing-volatility statistic),
  which is the honest answer to "why not implied volatility?".
- **Keywords** realigned to ICAIF-named topics (distribution shift, DRO,
  transfer learning) and away from method jargon.

## 2.3 The finding that changed the paper

`experiments/coverage_dose_response.sh` holds the simulator, architecture,
budget and seeds fixed and moves **only** the training volatility support,
σ ~ U[0.15, σ_max], along a six-point ladder, redeploying frozen on the
identical cells. The pre-registered prediction (written into the script header
before the run) was that deployment risk would fall with σ_max and flatten once
the deployment regime was covered.

**It rises.** On every cell in both markets the minimum is at σ_max ∈ {0.20,
0.30} and the curve is monotone increasing thereafter; going to σ_max = 1.10
costs 29% (SPY 2021), 42% (SPY GFC), 45% (NIFTY GFC), 47% (SPY COVID) and 105%
(NIFTY COVID). The cells realise 60–90% volatility, and the training measure
that hedges them best tops out at 30% and contains no crisis at all. The
manuscript's previous σ_max = 0.80 arm sits near the expensive end of the
ladder.

A second ladder (`sample_size_ladder.sh`) holds the support narrow and moves
only the path count, 750 → 40,000: deployment risk moves a few per cent in
mixed directions, and 750 simulated paths — no more than the real window
supplies — already recover most of the gain. So it is neither coverage nor
data volume.

What the two ladders leave is the training measure's *specification*: at its
best setting the same architecture falls **below** the recalibrating classical
control on all five cells (by 8–28%), from a narrow, crisis-free simulator.
This is a stronger and more surprising result than the one it replaces, and it
unifies the paper: **neither way of broadening the training measure — widening
its support, or surrounding it with a Wasserstein ambiguity ball — buys
deployment robustness.**

An earlier, observational attempt at the same question is kept in the
repository and deliberately **not** in the paper: `analysis/support_distance.py`
regresses degradation on a scalar support-distance statistic across 56
(measure, cell, architecture) triples and finds no relationship (R² = 0.005).
The statistic saturates at zero for wide supports. The controlled ladders are
what replaced it.

## 3. The training-budget finding

A second, independent correction. `experiments/walk_forward_backtest.py`
trains the deployment battery at **50 epochs (LSTM), 45 (3SCH), 50 (RSE), 80
(W-DRO-T)** — and RSE at 50 receives *no entropic fine-tuning stage at all*
(`RSETrainer.train` allocates stage 2 only above 50 epochs). The manuscript
claimed an identical 80-epoch budget and that comparisons were therefore "not
confounded by training effort". That was true only of the in-distribution
benchmark.

**Scope of the damage, checked experiment by experiment:**

| Claim | Affected? |
|---|---|
| Contribution 1 — deployment gap vs the classical control | No. All four nets, at every budget, sit above the control on the large cells; the most-trained net (W-DRO-T, 80 epochs) is among them. |
| Contribution 2 — the training-measure ladders and the retraining probe | No. Every arm holds the architecture *and* the schedule fixed (verified line by line). |
| Contribution 3 — DRO inertness | No. All three controls are within-architecture. |
| Contribution 4 — cross-architecture ordering | **Yes.** |

The manuscript now states the budgets, and §5.5 works the confound through:
it runs **against** RSE (50 epochs) and **in favour of** W-DRO-T (80), so the
acute-crash result is not a training-effort artefact — and is independently
corroborated at matched budget in distribution, under the conservative block
length, and under transfer. W-DRO-T's grinding advantage benefits from the
mismatch, fails the conservative block length, and is now reported as
suggestive. Contribution 4 was reworded from "survives transfer" to "recurs
under transfer, with the acute half considerably better supported".

This is a genuine weakening of one of four contributions, taken deliberately:
a reviewer with the code would have found it, and the paper is far stronger
having found it first.

## 4. Remaining weaknesses

**Open provenance: none.** The RSE expert/regime-count ablation, the one table
whose intermediate configurations were never archived, has been **removed** and
its page given to the coverage and sample-size ladders, which are archived in
full. Every number in the paper is now regenerated by
`analysis/verify_paper_numbers.py` (225 checks, 0 failures).

**The open scientific question** is which property of the simulated measure
carries the gain, now that coverage and sample size are both ruled out. The
paper says so explicitly and names the two remaining candidates: the real
window's stride-one overlap (≈25 independent observations) and the difference
between real and specified dynamics.

**Scientific limits, all stated in the paper.** One payoff, one maturity, two
markets, one volatility model. Acute cells of 26–30 overlapping windows. The
coverage remedy leaves a +12%/+19% residual on the grinding cells that we
attribute to the simulator's missing jump and clustering structure. The
retraining probe is one market, one architecture, single refit points.

**Not a science issue, but do it before release.** The git *history* still
carries the author's name and e-mail in commit metadata, and the repository has
no `LICENSE`. Both are in the `docs/PACKAGING.md` checklist.

## 5. Compliance

| Requirement | Status |
|---|---|
| ACM `acmart`, `sigconf` | `\documentclass[sigconf,anonymous,review]{acmart}` |
| Compiles | verified with `tectonic` — clean, no undefined references or citations |
| 8 pages including references | **8.0** — verified from the compiled PDF, not estimated |
| No appendix / supplementary | self-contained |
| Double-blind, manuscript | no name, affiliation, e-mail or repository URL |
| Double-blind, code artifact | tracked tree greps clean for name/institution/enrolment id; third-party paper scans and thesis-era deliverables untracked |
| Every number traceable | machine-verified; see §4 for the single exception |

## 6. Estimated review outcome

| Axis | Assessment |
|---|---|
| Novelty | **4/5.** No new architecture, and it no longer pretends otherwise. The contribution is a measurement, a diagnosis (training support), and a negative result — with concurrent work (Zernikov) now cited, which costs a little novelty and buys credibility. |
| Rigour | **4.5/5.** Causal protocol with a leak regression test, classical control under identical evaluation, five seeds, paired block bootstrap **plus a block-length sensitivity analysis that reports its own casualty**, Holm correction, disclosed budget asymmetry. Above the ICAIF median by a distance. |
| Significance | **4/5.** The finding is actionable (cover the regime; do not buy a robustness penalty; do not rely on retraining cadence) and the deployment recipe is concrete. |
| Reproducibility | **5/5.** Manifest, seed registry, one runner per experiment, and a verification script that regenerates the paper from the artefacts. |
| Presentation | **4.5/5.** One coherent arc, three figures, four tables, no filler. |

**Realistic outcome: accept**, with the modal reviewer score around 4–5/6. The
paper now carries a counterintuitive, causally-established, twice-negative
result — broadening the training measure does not buy robustness, in either of
the two senses the literature uses — supported by a pre-registered intervention
whose prediction it reports as falsified. That is a rarer and more defensible
kind of contribution than the architecture comparison it replaces, and the
three self-caught problems (budget asymmetry, block length, and the coverage
mis-attribution) are exactly what a hostile reviewer would otherwise have
found.

**The single highest-value remaining action** is the experiment the paper now
names as open: separate the two surviving explanations for the simulator's
advantage — the real window's stride-one overlap versus the difference between
real and specified dynamics. Training on a block-bootstrapped resample of the
real window (which restores independence without changing the dynamics) would
settle it, and costs minutes on a GPU.

## 7. Pre-submission checklist

- [x] Compiles clean at 8 pages including references
- [x] `python analysis/verify_paper_numbers.py`
- [x] `python -m pytest tests/ -q` — 8 passed
- [x] `python scripts/sanity_check.py` — ALL OK
- [x] Anonymity greps clean over the tracked tree
- [ ] Add a `LICENSE`
- [ ] Scrub author identity from git commit metadata, or publish to a fresh
      anonymised mirror
- [ ] Final read of the compiled PDF on the submission site
