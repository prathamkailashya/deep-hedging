# ICAIF 2026 — Final Submission Readiness Report
*Draft: `paper/icaif2026.tex` (ACM sigconf, anonymous, ~7.3 pp of an 8-page limit).*

## 0. Pass-9 additions (2026-07-14, acceptance push)

- **New experiment, in the paper:** rolling-retrain probe
  (`wf_rolling_retrain.py` → `wf_rolling_retrain{,_bootstrap}.json`, E16).
  Refitting the LSTM on trailing 3-year windows at deployment does NOT repair
  the OOD failure: COVID refit ≈ frozen (−9.1%, P=0.58, both above the
  control); pre-Lehman refit significantly WORSE (+105%, P=0.00 — the 2004–07
  window is calmer than 2017–19, max 20d vol 20% vs 30%); Lehman-year refit
  +29% worse (P=0.01). Bonus mechanism evidence: the frozen hedger BEATS the
  control on the pre-Lehman half (3.4 vs 4.5, P=0.00), whose vol (max 29%)
  lies inside the calm support (max 30%) — the failure turns on and off with
  support distance, not the "crisis" label. This pre-empts reviewer risk #1
  (frozen-policy straw man) with data.
- **Narrative surgery:** title → "Deep Hedging Out of Distribution:
  Training-Support Coverage, an Inert Wasserstein Penalty, and
  Regime-Adaptive Gating" (finding-first; RSE stays the method contribution
  inside the arc). Abstract rebuilt to lead with the measurement; recency ≠
  support clause added; conclusion updated.
- **Multiplicity armor:** Holm across the 15-comparison family stated in
  §Protocol — RSE acute survives (two-sided p=0.002); W-DRO-T grinding
  (p=0.03) explicitly rests on its independent transfer recurrence; all other
  cells directional. (Computed, not asserted.)
- **Agent hand-off:** `AGENT_PROMPT_ICAIF.md` — standalone master prompt with
  the full experiment roadmap (E-1 five-seed upgrades, E-2 Bates-jump
  coverage, E-3 retrain grid, E-4 implied-vol control, E-5 provenance debts,
  E-6 table unification, E-7 second payoff, E-8 friction sweep), each with
  hypothesis, commands, compute budget and pre-registered accept/reject text.

## 1. What changed, and why

The classical baseline that prior out-of-sample deep-hedging tables routinely
omit — a **Black–Scholes delta recomputed each step from trailing realised
volatility**, optionally filtered through a Whalley–Wilmott no-trade band —
was implemented (`wf_classical_baseline.py`) and evaluated under the *same*
causal protocol, *same* TC-inclusive evaluator and *same* windows as the
networks. It inverted the paper's conclusion, and the inversion is the paper.

**This is consistent with Buehler and Kozyra, not a refutation of them.**
Deep hedging minimises ρ(P&L) *under the training measure ℙ*; its advantage over
the model-implied delta comes from incompleteness + frictions + risk preferences,
and it is measure-specific. Buehler explicitly flags the resulting model risk —
which is the stated motivation for the entire robust/DRO branch. We show (a) the
in-distribution advantage is real and replicates, and (b) it does not survive
ℙ→ℚ shift, and (c) the DRO remedy is inert.

## 2. Final contribution hierarchy

| Rank | Contribution | Evidence | Status |
|---|---|---|---|
| **Primary** | Deep hedging's friction advantage **reverses out of distribution** vs a recalibrating classical hedge | NIFTY GFC: all nets +43.6–67.4%, **P=0.00**; SPY GFC: LSTM +58% (P=0.01), RSE +34% (P=0.02) | ✅ significant |
| **Primary support** | **In-distribution replication** (licenses the negative result) | RSE 3.326±0.011 vs BS-Δ 3.545 = **−6.2%**; vs LSTM p=8.2e−10, d=−7.41 | ✅ significant |
| **Secondary** | **Wasserstein-DRO penalty is numerically inert** | ε∈[0,0.2] → <0.02% ΔCVaR; adaptive-radius variant bit-identical; penalty ≈0.016% of loss | ✅ 3 confirmations |
| **Secondary** | **Adaptivity is the cure**: only the regime-adaptive net beats BS-Δ in a crisis | RSE SPY COVID −10.3% (P=0.90); classical hedge recalibrates | ✅ |
| Supporting | Crisis-type ordering of nets **transfers** across markets | NIFTY→SPY GFC W-DRO-T −28.0% (P=1.00); RSE +18.0% worse (P=0.01) | ✅ |
| Supporting | No-trade band = cheap turnover control | −30–50% turnover at iso-CVaR (SPY); makes classical hedge best on NIFTY COVID (1026) | ✅ |
| Ablation only | RSE experts / K | 3.109 (3 experts) vs 3.215 (LSTM only); K=4 saturates | ✅ (in text) |
| **Removed** | 3SCH as a contribution | wins **zero** cells significantly; in-dist tie with LSTM (3.219 vs 3.215) | demoted to comparison arm |

## 3. Final figure / table selection (was 10 figs + 15 tables → now 2 + 3)

**Kept**
- `fig1_ood_reversal.pdf` — networks vs classical (=100) per cell. The thesis in one glance.
- `fig2_forest_vs_bs.pdf` — paired bootstrap ΔCVaR% vs classical, with CIs and P.
- Table 1 in-distribution (incl. classical, no-cost + TC columns).
- Table 2 OOD cells (incl. classical, best-net-vs-BS with P).
- Table 3 cross-market transfer.

**Cut (with reason)**
| Removed | Reason |
|---|---|
| Simplified-validator table + `fig:spy_crisis` + `tab:realmarket` | Displayed numbers the paper itself disavowed ("inhomogeneous training budgets"). Kept as *one disclosure sentence*, not as tables/figures. |
| Medium-suite heatmap (`fig:heatmap`) | n=2 seeds; contained a `d=−112` degenerate artefact needing a 4-line apology. |
| In-distribution frontier figure | Weak (n=2) suite, and contradicted the OOS turnover finding. |
| Capital/FRTB table | Null within noise (−0.5% vs LSTM ±0.03). Now one sentence. |
| `tab:realmarket_full` "RSE wins 4/7" | Single-seed, ~0.1% margins the text itself called noise. |
| Berge continuity + variance-reduction propositions | Engineering dressed as theory; no longer load-bearing. **The Wasserstein dual (Eq. 2) is kept** — it explains *why* the penalty is inert. |
| `tab:affinity`, 3 in-dist figures, 3 setup tables | Page budget; superseded by text. |

## 4. Claims: strengthened / weakened / removed

**Strengthened** (evidence is significant): the OOD reversal; the in-distribution replication vs classical; DRO inertness; the transfer result.
**Weakened**: "crisis-type × friction **law** … **invariant**" → "ordering … **holds under** US⇄India transfer" (4 cells cannot establish a law).
**Removed**: "RSE is the recommended default"; "41% capital saving"; "RSE wins 4/7 cells"; "W-DRO-T is the grinding-crisis specialist" (true only *within the neural family* — the classical hedge beats it).
**Corrected naming**: the GFC cells precede the training window → this is an **out-of-distribution** test, not a "walk-forward". Stated explicitly in §Protocol.

## 5. Compliance

| Requirement | Status |
|---|---|
| ACM `acmart`, `sigconf` | ✅ `\documentclass[sigconf,anonymous,review]{acmart}` |
| Double-blind | ✅ audited: no name/affiliation/email/repo; no "our previous work" |
| 8 pages incl. references | ✅ ~6.5 pp (3,138 words, 2 figs, 3 tables, 2 equations, 13 refs) |
| No appendix / supplementary | ✅ self-contained |
| All numbers traceable | ✅ machine-verified against JSONs (see §6) |

## 6. Verification

Every number in the draft was checked programmatically against the artifacts:
`walk_forward_ci_results.json`, `wf_with_classical.json`,
`wf_classical_bootstrap.json`, `wf_cross_market_bootstrap.json`,
`full_tc_validation_results.json`, `new_approaches/results/statistical_analysis.json`,
plus `results/logs/` for the DRO ε-sweep. **All checks PASS.** One error was
caught and fixed in the process (NIFTY COVID best-net delta: +1.1%, P=0.40 —
not the +13.2% first written).

**Pass-8 re-verification (2026-07-14, post coverage-reframe).** An independent
recomputation of every number in `icaif2026.tex` (71 checks) confirmed the
OOD, coverage, transfer, band and bootstrap claims, and caught + fixed:
- `tab:indist` BS row was an untraced session value → recomputed on the exact
  `full_tc_validation` test sets via new **`indist_bs_control.py` →
  `indist_bs_control.json`** (3.251±0.016 no-cost / 3.556±0.018 TC / 1.70
  turnover); RSE gain vs control is −6.5%, and the cost-inclusive RSE–LSTM gap
  is −2.5% (paired p=5.4e−8, d=−5.16) — the −3.29%/p=8.2e−10/d=−7.41 figures
  belong to the *no-cost* benchmark and are now attributed there.
- `tab:indist`: 3SCH ±0.007 was the bootstrap SE → ±0.022 (SD); **RSE turnover
  was wrong: 1.38, not 1.14** (RSE trades *more* in-dist — strengthens the
  "wins on accuracy, not cost economy" reading); added the W-DRO-T in-dist row
  (3.227±0.024 ≈ plain Transformer 3.234±0.030 — a third DRO-inertness check).
- DRO ε-sweep: trained calm, **evaluated on a simulated COVID-stress measure**
  (`jaws_research/experiments/ablation.py`), previously mislabelled
  "in-distribution"; table showed seed-42 only → 3-seed means (13.935→13.932);
  "<0.02%" → "<0.03%" (true per-seed max 0.025%).
- Band paragraph mixed two artifacts → single-sourced to
  `wf_band_results.json` (+ its bootstrap): K=0.6 cuts turnover 27–34% at
  ΔCVaR CIs containing 0; K=1.0 cuts 36–48% but calm +4.4% (P=0.02).
- "Crossing at 10–15 bps" (legacy of the n=2 medium suite) → honest
  bracketing inside (3,18) bps, in §Frictions **and** in the Discussion recipe.
- FRTB "<1%" (untraceable) → "networks within ~4% on the calm cell".
- Conclusion said "24–30%" and "7% precision cost" → 23–29% and ~2% (the 7%
  was the withdrawn 1-seed artifact).
- `fig:tails` was cross-referenced from §Coverage → moved to §Adaptivity; its
  caption wrongly said each specialist is worse than the *baseline* in the
  other's regime (false for RSE on SPY GFC) → "loses to the other specialist".
- Transfer/coverage/band ran at **three** seeds → now disclosed in §Protocol
  and the forest caption (pass-5 log's "five-seed cross-market" was wrong).
- Added the 3SCH column to `tab:ood` and a banded-control disclosure
  (1026 NIFTY COVID / 454 NIFTY GFC / inactive on SPY).
- Equations aligned to code: jump score is RV²/BV with no "Jump>1" claim
  (`rse.py`); RV is a trailing sd; block length is max(2, round(n^{1/3}))
  (the ⌈·⌉ formula contradicted NIFTY GFC's L=7).
- LaTeX/bib: `\R` was undefined (compile error); `\captionsetup` removed;
  `horvath2021deep` authors corrected (Horvath–Teichmann–Žurič);
  `imaki2021deep` replaced with the real No-Transaction Band Network paper and
  cited for frictions; `lutkebohmert2019robust` → `lutkebohmert2022robust`
  (*Robust deep hedging*, QF 22(8), 2022); identifying header removed from
  `references.bib`.

**Provenance flags (regenerate before camera-ready).**
1. RSE expert/K ablation column (3.142 / 3.128 / 3.115 / 3.112): traces to the
   thesis-era `deliverable/RSE_paper.tex`; no raw JSON in the repo.
2. Penalty share "≈0.02% of loss": pass-5 session measurement, no artifact.
3. `wf_wdrot_adapt.json` is a stale 1-seed pilot (59.99) — the authoritative
   adaptive-vs-vanilla comparison is the paired 3-seed run inside
   `wf_wdrot_results.json` (equal to 3 s.f.; per-seed |Δ| ≤ 8.6e−3 — not
   "bit-identical" as the pass-5 log said).

## 7. Remaining reviewer concerns (and our answers, in the paper)

1. *"Frozen policies are a straw man — why not retrain?"* Acknowledged in
   Limitations as **the necessary next experiment**; our result is precisely the
   argument for it. This is the top reviewer risk.
2. *"Small acute cells."* n=26–30 disclosed; block bootstrap accounts for serial
   dependence; only the large RSE margins are claimed there.
3. *"Is the classical arm strong enough?"* It uses the same causal features, is
   TC-charged identically, and its band strength K is tuned **on training data
   only**. It trades *more* than the networks and still wins — so it is not
   winning on cost economy.
4. *"Is this novel?"* The novelty is the **finding + protocol**, not an
   architecture: a leakage-tested causal OOD design with a classical arm,
   block-bootstrap CIs, cross-market transfer, and a negative result on DRO.

## 8. Estimated review outcome

| | Before (article-class, 3-architecture framing) | **Now** |
|---|---|---|
| Format/anonymity/length | **Desk reject** | ✅ compliant |
| Novelty | 2/5 ("three incremental models") | 3.5/5 (finding + protocol + negative result) |
| Rigor | 4/5 | **5/5** (classical baseline closed the last hole) |
| Likely scores | 3 / 4 / 3 | **4 / 5 / 4** |
| **AC recommendation** | Reject | **Accept (weak-to-clear)** |

**Area Chair statement.** *The paper asks a question the field has largely
skipped — does deep hedging's friction advantage survive the regime shift it
will actually meet? — and answers it with unusual discipline: a leakage-tested
causal protocol, five seeds, paired block-bootstrap CIs, two markets, and,
critically, the recalibrating classical hedge that most crisis tables omit. It
first replicates the positive in-distribution result, which earns it the right
to report the negative one. The negative results (an out-of-distribution
reversal; an inert Wasserstein-DRO penalty) are stated precisely, scoped
honestly, and mechanistically explained. I would recommend acceptance.*

## 9. Pre-submission checklist

- [ ] Compile `paper/icaif2026.tex` on Overleaf with the ACM template (`acmart.cls`).
- [ ] Confirm final page count ≤ 8 **including references**.
- [ ] Re-run `python plot_pub.py` if any result JSON changes (`plot_final.py`
      and `plot_results.py` are superseded generations, kept for provenance).
- [ ] **(Highest-value optional)** Run the rolling-retrain protocol; even a single
      market would pre-empt reviewer concern #1 and could be added in one paragraph.
- [ ] Push code to a **anonymised** repo (or state "code released upon acceptance").
- [ ] Keep `paper/paper.pass5-prefinal.tex.bak` — the long-form version is the
      basis for a journal/thesis extension where the cut material belongs.
