# Reviewer analysis — ICAIF 2026 submission #314

Source: `deep_hedging/icaif_reviews.pdf` (three reviews, read in full).
Paper: `deep_hedging_new/icaif2026.pdf` (= `deep_hedging/icaif_paper.pdf`, byte-identical).

| Reviewer | Score | Confidence | One-line verdict |
|---|---|---|---|
| R1 | 4 — weak accept | 2 (low) | Interesting, extensive; mechanism (ESS) not established; asks for controlled ESS tests, matched budgets, RSE gate analysis, moderated deployment claims |
| R2 | 4 — weak accept | 3 (moderate) | The best training distribution was **selected on the same crisis cells** used to evaluate it |
| R3 | 3 — weak reject | 3 (moderate) | Novelty overstated vs Lütkebohmert et al., Horvath et al., Hirano–Minami–Imajo; acute cells carry ~2 independent months; L=30 bootstrap uninformative; title claim rests on one simulator / one architecture / 3 seeds; Heston parameters unreported; ESS untested; Limitations contradict results; results only in text |

---

## 1. Principal objections, per reviewer

### Reviewer 1
| # | Objection | Type |
|---|---|---|
| R1.1 | Abstract overly long | editorial |
| R1.2 | Mechanism (risk ↑ with heterogeneity, ↓ with effective independent samples) not established; asks to hold ESS fixed across measures or vary independent paths within the same volatility range | experimental / causal-inference |
| R1.3 | Historical windows overlap heavily, simulator gives many independent paths → simulation gain may be sample count rather than measure specification; asks for matched-ESS comparison | experimental (confounding) |
| R1.4 | Acute COVID cells have only 26–30 overlapping windows; bootstrap cannot fix limited independent data; block-length sensitivity discussion; more markets/crises | statistical |
| R1.5 | Unmatched training budgets across architectures (epochs differ) | experimental (fairness) |
| R1.6 | Synthetic options on real underlying paths, not traded options/IV surfaces/bid–ask; moderate deployment claims | framing / interpretation |
| R1.7 | RSE gate analysis limited; show expert weights before/during crises | experimental / interpretability |

### Reviewer 2
| # | Objection | Type |
|---|---|---|
| R2.1 | Training distribution chosen by looking at COVID/GFC performance; those cells are then not independent test data (selection on test set) | statistical (selective inference) / experimental design |

### Reviewer 3
| # | Objection | Type |
|---|---|---|
| R3.1 | Related work understates prior robustness work: Lütkebohmert et al. (COVID March 2020 crisis evaluation), Horvath et al. (retraining under unseen regimes), Hirano–Minami–Imajo ICAIF 2023 (adversarial training distribution) missing; novelty claim must be repositioned | literature / originality |
| R3.2 | Acute cells: 26–30 stride-1 windows ≈ 55–60 trading days ≈ 2 independent 30-day periods; the 34% baseline–control gap and the 33.2% RSE gain rest on two short periods | statistical |
| R3.3 | Circular block bootstrap with L ≥ n: each resample is a rotation of the same windows; CVaR is order-invariant ⇒ interval reflects seed variation only; "strengthening at L=30" is not evidence | statistical (technical, correct) |
| R3.4 | Title claim rests on one simulator family (Heston, only vol level varied), one architecture (LSTM), three seeds; Heston parameters unreported; which parameters are set by sampled σ; does it hold for other parameters? | experimental / reproducibility |
| R3.5 | ESS explanation plausible but not tested directly; vary path count at fixed volatility range | experimental |
| R3.6 | Architectures secondary; budgets 45–80 epochs unmatched; cost-inclusive Table 1 columns only for baseline and RSE | experimental / presentation |
| R3.7 | Limitations inconsistent with results (says jumps/clustering would *narrow* the gap, §5.3 shows they *hurt*; says one payoff/two markets, §5.3 reports put/60-day/DAX) | editorial / consistency |
| R3.8 | Paper too dense; put, DAX, jump and retraining results only in text without tables/figures | editorial |

---

## 2. Common objections (raised independently by ≥ 2 reviewers)

| Theme | R1 | R2 | R3 | Assessment |
|---|---|---|---|---|
| **Mechanism / ESS not directly tested** | R1.2, R1.3 | (implicit: "interaction between CVaR, heterogeneity and sample size") | R3.5 | Fully justified. Audit (below) shows the archived sample-size ladder that *does* vary n at fixed support was never reported and is confounded by update count; the stride-30 arm that "shows" sample count dominates received ~50 gradient updates. |
| **Small acute-crisis samples** | R1.4 | — | R3.2, R3.3 | Fully justified and technically correct (verified in code: `block_length` returns `min(L, n)`; with L ≥ n one block ⇒ rotation). E8 shows CVaR95 on these cells = mean of **2** adjacent windows. |
| **Unmatched architecture budgets** | R1.5 | — | R3.6 | Justified. Audit adds: RSE's deployment schedule contains **no entropic stage** (pure-CVaR experts+gate), so RSE vs LSTM also confounds objective, and RSE trains three experts (75 expert-epochs + 25 gate epochs). |
| **Generality of the training-measure claim** | R1.4 (more markets) | R2.1 (selection) | R3.4 | Justified. Addressed by E4 (Heston parameters) and E5 (pre-registered held-out validation). |
| **Novelty of architectures** | (justification paragraph) | — | R3.1 | Justified: gated MoE, Blanchet–Murthy dual penalty and curricula are established; "new to deep hedging" is not a scientific contribution by itself. |

## 3. Reviewer-specific objections
* R1.1 (abstract), R1.6 (synthetic options framing), R1.7 (RSE gate) — R1 only.
* R2.1 (selection on test crises) — R2 only, but it is the single most important validity threat to the headline "narrow generalises better".
* R3.1 (literature), R3.4 (Heston parameters), R3.7 (Limitations inconsistency), R3.8 (density) — R3 only.

## 4. Are the reviewers right? (independent technical assessment)

| Item | Verdict | Reasoning |
|---|---|---|
| R1.2/R3.5 | **Correct** | The paper's §5.3 "five interventions ⇒ risk falls with ESS, rises with heterogeneity" is a *pattern summary* across interventions that each change several things at once. None of them varies only n. |
| R1.3 | **Correct, and understated** | Besides independence, the real-vs-sim contrast also changes batch size (64 vs 256), number of updates (~600 vs ~7,850), and P&L units (raw index points vs S0=100). For NIFTY (index ≈ 10,000), entropic risk with λ=1 on raw P&L is near-minimax and gradient clipping at 5 binds far more often. |
| R1.4/R3.2 | **Correct** | E8: tail windows of SPY COVID are 2020-02-06/07 (adjacent); NIFTY COVID 2020-02-03/18. One episode per cell. |
| R3.3 | **Correct** | E8 reproduces: at L=30 the SPY-COVID LSTM-vs-control interval [+18,+60] equals the range of the five per-seed point estimates (+18.1 … +60.4). |
| R2.1 | **Correct** | `coverage_curve.py` picks the ladder optimum per cell on the evaluation cells. The DAX/put/60-day "generality" runs are partly out-of-sample but were not pre-specified as a confirmatory test with a frozen rule. |
| R3.1 | **Correct** (to be confirmed against the verified literature; see literature_review.md) | |
| R3.4 | **Correct** — parameters are recoverable from code but unreported; only σ (which sets both v0 and θ) moves; vol-of-vol 0.4, κ=1, ρ=−0.7 fixed; σ takes 8 discrete values, not U[0.15, σmax] as the paper states. |
| R3.6 | **Correct**, plus the objective confound found in the audit. |
| R3.7 | **Correct** (verified against the text). |
| R1 "RSE convincing", R2 "RSE convincing" | **Not supported** by the data on inspection: RSE vs LSTM is null on NIFTY COVID (P=0.50, E8), null on SPY 2021 and NIFTY GFC, and the SPY-COVID effect rests on 2 windows. The reviewers were persuaded by P(improve)=1.00, which is a bootstrap probability over a degenerate resampling, not a p-value. |
| R1 "experiments generally convincing" | **Partly**. Paired designs, frozen protocol, leakage test and verification script are genuine strengths and remain. |

Points where the reviewers did *not* go far enough (found in the audit, see methodology_audit.md):
1. In-distribution Table 1: networks observe the latent Heston variance; the "BS-Δ control" there uses a constant σ=0.2 — an information asymmetry and a different control definition from the OOD one.
2. Training friction is 10 bps for every market in every arm; evaluation uses 3/18/5 bps. The docstring "train with the deployment friction" is false.
3. `T = 30/365` in the paper; the deployment code uses `30/252`.
4. The SPY-GFC baseline-vs-control gap is not significant at L=30 (P=0.13), and at the episode level the calm-trained LSTM has the *smaller* worst-window loss in 13 of 16 non-overlapping episodes (E8): the CVaR gap is the Lehman episode.

---

## 5. What already exists vs what is genuinely needed

| Objection | Existing code/results that bear on it | Sufficient? | Additional work |
|---|---|---|---|
| R1.2/R3.5 ESS at fixed support | `experiments/sample_size_ladder.sh` → `coverage_dose_response.json` keys `*_hi0.2_n{750,3000,10000}` (3 seeds) | **No** — confounded by update count; unreported | **E1**: n ∈ {24…40,000} × σmax ∈ {0.20, 0.30, 1.10}, matched updates/batch/units, 5 seeds |
| R1.3 matched ESS hist vs sim | `wf_mechanism.py` (stride 30, B ∈ {1,5,10}) | **No** — batch, updates and units differ across arms; stride-30 got ~50 updates | **E2** (matched), **E2b** (budget sensitivity) |
| R1.4/R3.2/R3.3 small cells | `results/sensitivity/*_L30.json` | **No** — L=30 degenerate at n ≤ 30 | **E8** (analysis; episode-level inference; explicit non-inferential labelling) + **E5** (more independent cells) |
| R2.1 selection on test | none | **No** | **E5**: frozen selection rule on development cells; untouched markets/periods |
| R3.4 Heston params | parameters in code (`wf_sim2real.py`) | reporting: yes (now documented); robustness: no | **E4** (6 parameter sets) |
| R1.5/R3.6 budgets | in-distribution Table 1 (80 epochs all) | partly | **E7-local** (3SCH at 50 epochs) + objective control (LSTM CVaR-only) inside **E6**; W-DRO-T at matched 50 epochs → Colab notebook (GPU) |
| R1.7 RSE gate | none (no gate traces stored) | **No** | **E6**: gate traces; gated vs uniform vs constant-weight vs single experts from the *same* frozen experts |
| R1.6 synthetic options | — | editorial | Reframe throughout as "synthetic ATM options on real underlying paths"; remove deployment recipe |
| R3.1 literature | references.bib | **No** | Literature review with verified citations; repositioned contribution |
| R3.7/R3.8 | — | editorial | Rewrite Limitations from the results; tables for every reported result (appendix) |
| R1.1 | — | editorial | New abstract ≤ 200 words |

## 6. Priority-ranked resolution strategy

1. **(Validity) Remove confounds from the central training-measure comparisons** — E1, E2, E2b with one matched trainer. Everything in the paper's §5.3 narrative depends on these.
2. **(Validity) Out-of-sample confirmation with a frozen selection rule** — E5 (R2.1).
3. **(Inference) Replace degenerate small-cell inference** — E8; report acute cells as case studies; base inferential claims on cells with enough episodes and on cross-cell replication.
4. **(Generality) Heston parameter robustness** — E4.
5. **(Mechanism) RSE decomposition** — E6; keep, qualify or withdraw the gating claim according to the result.
6. **(Fairness) Matched-budget architectures** — E7 (local part + Colab notebook for W-DRO-T).
7. **(Positioning) Literature and originality** — contribution becomes the controlled empirical study of the training measure for CVaR deep hedging under distribution shift; architectures demoted to instruments.
8. **(Editorial)** Abstract, Limitations, tables for all results, T&F/QF formatting.

## 7. Resolution status (final, 2026-12-16)
| Item | Status |
|---|---|
| R1.1 abstract | ✅ 197 words |
| R1.2 / R3.5 ESS mechanism | ✅ E1 (+ E2b): path count decisive below ~10³, plateau above |
| R1.3 matched ESS hist vs sim | ✅ E2 (+ E2c exploratory) |
| R1.4 / R3.2 / R3.3 small cells, block length, more markets | ✅ E8 + E5 (32 held-out cells) |
| R1.5 / R3.6 budgets | ✅ for LSTM/3SCH/RSE and all measure comparisons; ⚠️ W-DRO-T matched budget not run (GPU notebook provided; no claim depends on it) |
| R1.6 synthetic options | ✅ reframed; ⚠️ traded options not available (limitation) |
| R1.7 RSE gate | ✅ E6; claim withdrawn |
| R2.1 selection on test crises | ✅ E5 pre-registered, frozen and hashed selection |
| R3.1 literature | ✅ verified review; repositioned |
| R3.4 Heston params / generality | ✅ parameters reported; E4 robust; E10 robust; E11: support result fails for an OTM put — reported and claim scoped |
| R3.7 Limitations | ✅ rewritten from results |
| R3.8 results only in text | ✅ every result tabulated (App. B for original-protocol runs) |
Full mapping: `submission/response_to_reviewers.md`.
