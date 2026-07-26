# ICAIF 2026 Compliance & Acceptance Audit
*Role: Senior Area Chair / Shepherd. Constraint set: ICAIF 2026 CfP treated as hard.*

---

## 0. HARD COMPLIANCE VIOLATIONS (blocking — fix before anything else)

| # | Violation | Evidence | Severity |
|---|---|---|---|
| 1 | **Not ACM `sigconf`.** Manuscript is `\documentclass[10pt,letterpaper]{article}` with custom `geometry`. | `paper.tex:1-3` | **Blocking** — desk-reject risk |
| 2 | **Double-blind broken.** Author name, institution and e-mail in the title block. | `paper.tex:58-61` | **Blocking** — desk-reject |
| 3 | **Page budget ~2× over.** 8 pages *including* figures, tables and references; no appendix, no supplementary. Current: 1,587 lines, **15 tables, 10 figures, 7 display equations, 2 algorithms, 47 citations**. Realistic current length in sigconf: **16–18 pp**. | counts | **Blocking** |
| 4 | Reproducibility paragraph cites a public repo path (`jaws_research/`) and stale artefacts (`--seeds 42,142,242`, `walk_forward_multiseed_results.json`) superseded by the 5-seed run. | `paper.tex` §Reproducibility | High (anonymity + correctness) |

**Consequence:** roughly **60% of current content must be cut**. This is not a trimming exercise; it forces the selection discipline below. Nothing may move to an appendix — there is none.

---

## 1. ICAIF topic alignment (score /10)

| Topic | Score | Note | Abstract? | Intro? | Keywords? |
|---|---:|---|:--:|:--:|:--:|
| **Hedging** | **10** | The paper *is* a hedging paper. | ✅ | ✅ | ✅ |
| **Risk Management / Risk Modeling** | **9** | CVaR objective, FRTB framing, tail risk. | ✅ | ✅ | ✅ |
| **Robustness** | **8** | Distribution shift calm→crisis is the core test. Note the honest negative DRO result *is* a robustness contribution. | ✅ | ✅ | ✅ |
| **Transfer Learning** | **8** | US⇄India cross-market transfer is a genuine, under-used ICAIF angle — **this is your differentiator.** | ✅ | ✅ | ✅ |
| **Validation / Calibration** | **8** | Causal walk-forward + block-bootstrap CIs + leak regression test. Reviewers reward this. | ✅ | ✅ | ◻ |
| **Market Microstructure** | 7 | Whalley–Wilmott no-trade band, friction (3 vs 18 bps). | ◻ | ✅ | ◻ |
| **Sequential Decision Making** | 6 | Deep hedging = stochastic control; not framed as RL. | ◻ | ✅ | ◻ |
| **Financial Time Series** | 6 | OHLCV walk-forward. | ◻ | ◻ | ◻ |
| **Uncertainty Quantification** | 6 | Bootstrap CIs, cross-seed dispersion. | ◻ | ◻ | ◻ |
| **Explainable AI** | 5 | Regime gate + affinity matrix are auditable. | ◻ | ✅ (one clause) | ◻ |
| Generative AI / LLM / Agents / Foundation Models | **0–1** | Absent. | ✕ | ✕ | ✕ |

**Positioning risk.** ICAIF 2026's centre of gravity has shifted toward GenAI/LLM/agents. A classical deep-hedging paper is **not** disqualified (Hedging, Risk Management and Robustness are named topics), but it must win on *rigour and finance-specific insight*, not on method novelty. Lean hard into: **Hedging × Risk Management × Robustness/Transfer × Validation.**

**Recommended keywords:** `deep hedging; risk management; distribution shift; transfer learning; transaction costs; walk-forward validation`.

---

## 2. Novelty positioning (the single most important strategic call)

**What the work actually is:** primarily **empirical + validation**, with a **negative/characterisation result** and a small **microstructure-methods** component. It is *not* a strong methodological or theoretical contribution.

**The current framing ("three novel architectures: W-DRO-T, 3SCH, RSE") is a rejection magnet.** Each component is a recombination of known ideas (Blanchet–Murthy dual, curriculum learning, regime-gated MoE); a competent reviewer will score novelty 2/5 and the paper reads as three thin papers stapled together. Worse, **your own evidence now refutes the W-DRO-T framing** (the DRO penalty is inert), so the abstract's lead contribution is contradicted by your §Results.

**Recommended framing — evidence-first, one sentence:**

> *Under transaction-cost frictions, no single deep hedger dominates out of sample: the best architecture is determined by **crisis type** through a turnover–responsiveness tradeoff — a regime-gated ensemble for acute crashes, a low-turnover Transformer for grinding/high-friction crises — and this law is **invariant under US⇄India transfer**; we further show the Wasserstein-DRO penalty widely assumed to deliver robustness is **numerically inert**.*

This positioning is: honest, one-sentence summarisable, hard to attack (it is a *finding*, not a claimed SOTA), and distinctive at ICAIF (negative results + rigorous OOS validation are rare and respected). The three architectures become **instruments of the study**, not the contributions.

| Contribution type | Content | Strength |
|---|---|---|
| **Empirical (headline)** | Crisis-type × friction law; causal 5-seed walk-forward; bootstrap CIs | **Strong** |
| **Empirical (differentiator)** | US⇄India cross-market transfer invariance | **Strong** |
| **Characterisation / negative** | Wasserstein-DRO penalty inert (3 independent confirmations) | **Strong, distinctive** |
| Methodological (minor) | Whalley–Wilmott gamma/vol no-trade band overlay | Moderate (deployment) |
| Methodological (minor) | RSE gating architecture | Incremental |
| Theoretical | Berge continuity, variance-reduction props | **Weak — engineering dressed as theory; cut** |

---

## 3. Claim vs evidence audit

### Claims to KEEP and EMPHASISE (evidence is strong)
| Claim | Evidence | Verdict |
|---|---|---|
| RSE lowest in-distribution CVaR | 10 seeds, CI [3.103,3.115] vs LSTM [3.204,3.226], non-overlapping; d=−7.41 | **Emphasise** |
| RSE wins acute crash OOS | SPY COVID −33.2%, block-bootstrap **P=1.00**, 5 seeds | **Headline** |
| Low-turnover Transformer wins grinding crises | SPY GFC −23.5%, **P=0.99**, n=472 | **Headline** |
| Law transfers across markets | NIFTY→SPY GFC −28.0%, CI[−43.6,−10.9], **P=1.00**; SPY→NIFTY COVID −25.5%, P=0.97 | **Headline (differentiator)** |
| DRO penalty inert | adaptive ≡ vanilla bit-identical; ε∈[0,0.2] → <0.02% CVaR | **Emphasise (distinctive)** |
| Causal features (no leak) | perturbation regression test, 2 passed | Emphasise in 1 sentence |

### Claims to WEAKEN or CUT (evidence does not support them)
| Claim | Problem | Action |
|---|---|---|
| "RSE wins 4 of 7 cells" (`tab:realmarket_full`) | **Single seed**; margins ~0.1–0.5% while the text itself says read as ±0.1 units. This is noise reported as a win. | **Delete the win-count claim.** |
| Capital: "RSE −0.5% vs LSTM" (`tab:capital`) | Single-seed 11.03 vs LSTM 11.06±0.03 → **within noise**. A null dressed as a result. | **Cut table**; one honest sentence: architecture choice does not move FRTB capital materially at calm vol. |
| Medium-suite heatmap (`fig:heatmap`) | n=2 seeds, "directional only" by your own admission, contains a **d = −112 degenerate artefact** requiring a 4-line apology in the caption. | **Delete.** A figure needing an apology destroys confidence. |
| Simplified-validator numbers (`tab:spy` upper block, `tab:realmarket`, `fig:spy_crisis`) | Numbers the paper **explicitly disavows** ("driven by inhomogeneous training budgets"). Two tables + a figure of known-wrong results. | **Delete all three.** Retain **one sentence** disclosing the earlier artefact. Integrity is preserved by the disclosure, not by displaying the bad numbers. |
| Break-even "10–15 bps" (`fig:frontier`) | Rests on the weak n=2 medium suite, **and contradicts** the walk-forward (in-dist W-DRO-T is *high*-turnover; OOS it is *low*-turnover). | **Replace** the figure with the walk-forward turnover-vs-ΔCVaR scatter (already generated: `turnover_cvar_scatter.pdf`) — same claim, far stronger evidence, contradiction removed. |
| Berge continuity + variance-reduction propositions | Standard results applied loosely; consume ~0.75 page; invite a "theory is decorative" attack. | **Cut to a remark** or delete. |

---

## 4. Figure ranking (page budget: keep ≤ 3)

| Figure | Verdict | Why |
|---|---|---|
| `wf_bootstrap_forest` | **ESSENTIAL** | The paper's proof. All significance in one panel; in-market + transfer. |
| `wf_crisis_structure` | **ESSENTIAL** | The thesis at a glance (RSE acute / W-DRO-T grinding). |
| `turnover_cvar_scatter` | **KEEP (replaces `fig:frontier`)** | The mechanism, on causal OOS data. |
| `band_frontier` | Useful → **merge** as a panel of the scatter, or cut | Band is a secondary contribution. |
| `dro_inert` | **Convert to text** | One sentence ("<0.02% over ε∈[0,0.2]") carries the same weight at zero page cost. |
| `fig:frontier` (medium suite) | **REMOVE** | Weak suite; contradicts walk-forward. |
| `fig:heatmap` | **REMOVE** | n=2; degenerate artefact. |
| `fig:spy_crisis` | **REMOVE** | Plots disavowed numbers. |
| `fig:cvar_ci`, `fig:cv`, `fig:in_dist` | **REMOVE / merge into one** | Three figures for one 10-seed table. Table suffices. |

## 5. Table ranking (keep ≤ 5)

| Table | Verdict | Why |
|---|---|---|
| `tab:main` (10-seed in-dist) | **ESSENTIAL** | Your only clean in-distribution significance. |
| `tab:walkforward` (5-seed, 4 models) | **ESSENTIAL** | The core experiment. |
| `tab:walkforward_boot` (CIs) | **ESSENTIAL** → **merge into `tab:walkforward`** as a ΔCVaR%/CI/P column set | Saves a table; reviewers want the CI next to the mean. |
| `tab:xmarket` (transfer) | **ESSENTIAL** | The differentiator. |
| `tab:rse_ablation` | **KEEP, compressed** | Reviewers demand ablations (experts, K). Fold in the DRO ε-sweep row → this becomes your single ablation table. |
| `tab:hyper` | Compress to a 3-line paragraph | Necessary for reproducibility, not as a table. |
| `tab:heston`, `tab:bates`, `tab:crisis_windows` | Merge into one compact setup table | Three setup tables is a luxury you cannot afford. |
| `tab:affinity` | **REMOVE** (or 1 sentence) | Interpretability nicety; costs a table. |
| `tab:realmarket`, `tab:spy` upper block | **REMOVE** | Disavowed numbers. |
| `tab:realmarket_full` | **Compress to 3 sentences** | Single-seed, differences within noise. State the null honestly in text. |
| `tab:capital` | **REMOVE**, keep 1 sentence | Null result. |
| `tab:tc_check` | Compress to 2 sentences | Confirms ordering; no table needed. |

**Result:** 15 tables → **5**; 10 figures → **3**. That, plus cutting the propositions and the disavowed-results prose, lands you near 8 pages.

---

## 6. Experiments: what belongs in the paper

| Experiment | Verdict |
|---|---|
| Causal 5-seed walk-forward + block bootstrap | **Main paper — headline** |
| Cross-market transfer (US⇄India) | **Main paper — headline** |
| DRO ε-ablation + adaptive-radius control | **Main paper — 3 sentences + ablation row** |
| In-distribution 10-seed | **Main paper — 1 table** |
| RSE ablations (experts, K) | **Main paper — compressed table** |
| No-trade band sweep | **Main paper — 1 short paragraph + merged panel** |
| TC-inclusive 10-seed rerun | Text only (2 sentences) |
| Full-model SPY/NIFTY stress battery | **Text only** — single-seed, null |
| Medium suite (5×7×4, n=2) | **Remove from paper** — internal validation only |
| Simplified-validator battery | **Remove** — superseded artefact; one disclosure sentence |
| FRTB capital | **1 sentence** |

---

## 7. Reviewer expectation checklist

| Expectation | Status | Gap |
|---|---|---|
| Novelty | ⚠️ **Partial** | Weak as "3 new architectures"; **strong** as empirical law + negative result. Reframe. |
| Experimental rigor | ✅ Strong | 5 seeds, causal features, leak test, 2 markets, 5 cells, transfer. |
| Statistical rigor | ✅ Strong | Paired moving-block bootstrap, CIs, P(improve), Holm–Bonferroni elsewhere, effect sizes. |
| Financial realism | ✅ Good | Real OHLCV, 3 vs 18 bps incl. STT/stamp, TC-inclusive CVaR, FRTB. |
| Baselines | ⚠️ **Weakest point** | Only in-house LSTM/Transformer. **No external/published baseline** (e.g. Buehler deep hedging as implemented in `pfhedge`, or delta-hedging + no-trade band benchmark). |
| Reproducibility | ✅ Strong | Manifest, seed registry, Colab, code. **But anonymise.** |
| Economic significance | ⚠️ Moderate | Capital null; the honest economic story is *turnover cost*, not capital. Reframe around turnover/market impact. |
| Deployment realism | ✅ Good | Friction-conditional recipe, no-trade band, zero-cost rollback. |
| Robustness | ✅ Strong | Distribution shift is the whole paper. |
| Interpretability | ✅ Adequate | Regime gate; keep 1 sentence. |
| Generalization | ✅ **Strong** | Cross-market transfer — emphasise. |

**The one experiment worth ADDING** (only if time permits): a **Black–Scholes delta + no-trade-band** classical benchmark on the walk-forward cells. It is cheap (no training), and it pre-empts the most likely reviewer question — *"do these networks beat a well-tuned classical hedge?"* Without it, a reviewer can dismiss the entire comparison as neural-vs-neural.

---

## 8. Recommended 8-page structure

| § | Content | Pages |
|---|---|---|
| 1 | Intro: friction problem → three weaknesses → **the law** (one-sentence contribution) + contributions list (4 bullets) | 1.0 |
| 2 | Related work (compressed: deep hedging, DRO, regime models, TC hedging) | 0.5 |
| 3 | Setup: market, P&L, CVaR, frictions (compact; 3–4 equations) | 0.75 |
| 4 | Three hedgers as instruments (LSTM/3SCH/RSE/W-DRO-T) — **method compressed, no propositions** | 1.0 |
| 5 | Protocol: causal walk-forward, strictly-trailing features, leak test, block bootstrap | 0.75 |
| 6 | Results: in-dist table → walk-forward table w/ CIs → transfer table → DRO-inert → band → ablation | 2.5 |
| 7 | Discussion: deployment recipe, limitations (small-n COVID, seeds, no external baseline) | 0.75 |
| 8 | Conclusion + references | 0.75 |

---

## 9. AREA CHAIR META-REVIEW (confidential)

**Summary.** A rigorous empirical study of deep hedging under transaction costs that establishes a *crisis-type × friction* selection law, validates it out-of-sample on causal OHLCV walk-forward with block-bootstrap CIs, shows the law survives US⇄India transfer, and reports a credible negative result: the Wasserstein-DRO penalty widely assumed to confer robustness is numerically inert.

**Top 5 reasons to accept**
1. Genuinely rigorous OOS methodology — causal features with a *leak regression test*, 5 seeds, paired moving-block bootstrap. Above the ICAIF median.
2. Two statistically significant, non-obvious findings (P=1.00 and P=0.99) with a mechanistic explanation (turnover vs responsiveness).
3. Cross-market transfer invariance (P=1.00) — a rare, valuable generalisation result.
4. An honest negative result on Wasserstein DRO that will change how others use this penalty.
5. Deployment-relevant, reproducible artefact (manifest, seeds, Colab).

**Top 5 reasons to reject**
1. **Novelty**: no new method; components are recombinations. (Mitigated only by the reframe.)
2. **No external/classical baseline** — neural-vs-neural comparison only.
3. Small-n acute cells (26–30 overlapping windows) carry one of the two headline results.
4. Historically overclaimed content still in the manuscript (disavowed numbers, capital null, n=2 heatmap) that invites "what else is unreliable?"
5. Format/anonymity/page violations = desk-reject as submitted.

**Likely reviewer scores (as currently written):** R1 3/6 (weak reject: "novelty thin"), R2 4/6 (weak accept: "rigorous, honest"), R3 3/6 (borderline: "too many stories, over length").
**After the recommended surgery:** R1 4, R2 5, R3 4 → **weak accept / accept**.

**AC recommendation if submitted TODAY: `Reject` (desk-level: not sigconf, not anonymous, 2× over length).**
**AC recommendation after the prescribed restructuring: `Weak Accept`**, rising to a confident **`Accept`** if a classical BS-delta+band baseline is added.

**Confidence:** High (I have read every result artefact and reproduced the evidence chain).

---

## 10. Final checklist before submission

- [ ] Convert to ACM `sigconf`, `\documentclass[sigconf,anonymous,review]{acmart}`
- [ ] Remove author block; ensure no institution/e-mail/repo path identifies the author
- [ ] Cut to 8 pages **including references** (no appendix, no supplement)
- [ ] Reframe abstract/intro around the **one-sentence law**; demote the three architectures to instruments
- [ ] Delete: simplified-validator table+figure, medium-suite heatmap, in-dist frontier figure, capital table, affinity table, propositions
- [ ] Merge bootstrap CIs into the walk-forward table; replace frontier figure with the causal turnover scatter
- [ ] Remove the "RSE wins 4/7" and "capital −0.5%" noise-level claims
- [ ] Fix the reproducibility paragraph (5 seeds, `walk_forward_ci_results.json`; anonymised repo)
- [ ] **(High value)** Add BS-delta + no-trade-band classical baseline to the walk-forward table
- [ ] Verify every number in the text against the JSONs one final time
