# Reviewer-Grade Audit of `paper.tex` (pass 5: multi-seed Colab evidence + evidence-driven reframing)

**Manuscript (pass 5):** *Distributionally Robust and Regime-Aware Deep Hedging Under Market Frictions* — the long-form predecessor of the current submission, now at `archive/manuscripts/paper.long-form.tex`.

**History.** Pass 1 reframed the manuscript. Pass 2 ran the SPY/NIFTY
full-model stress battery + single-seed TC verification. Pass 3 added a
multi-seed SPY calm check and a single-seed walk-forward. Pass 4 found
and fixed a one-step look-ahead leak in the walk-forward feature
pipeline, added a causality regression test, and reran the walk-forward
at three seeds. **Pass 5 (this document)** adds W-DRO-T to the causal
walk-forward, block-bootstrap CIs, three principled *improvement*
investigations (adaptive Wasserstein radius, friction-aware RSE,
Whalley--Wilmott no-trade band), and a **five-seed / cross-market
Colab run on CUDA**. The evidence materially sharpens and reframes the
paper's narrative.

---

## 1. Pass-5 evidence base (all on Colab CUDA unless noted)

Provenance JSONs on branch `results/auto`; per-run logs in `results/logs/`.

**In-distribution, 10 seeds** (`statistical_analysis.json`): RSE
CVaR$_{95}$ **3.109 [3.103, 3.115]** is significantly the lowest, vs
LSTM 3.215 [3.204, 3.226], 3SCH 3.219, Transformer 3.234 (non-overlapping
bootstrap CIs). RSE $-3.29\%$ vs LSTM confirmed.

**Causal walk-forward, 5 seeds** (`walk_forward_ci_results.json`),
TC-inclusive CVaR$_{95}$, cross-seed mean $\pm$ std:

| Ticker | Cell | $n$ | LSTM | 3SCH | RSE | W-DRO-T |
|---|---|---:|---:|---:|---:|---:|
| SPY | COVID | 30 | 44.7$\pm$6.2 | 45.0$\pm$7.7 | **29.9$\pm$1.4** | 53.0$\pm$6.5 |
| SPY | post-COVID | 220 | 11.9$\pm$0.4 | 11.9$\pm$0.5 | 12.0$\pm$0.4 | **11.5$\pm$0.2** |
| SPY | GFC | 472 | 13.2$\pm$0.7 | 13.0$\pm$1.2 | 11.2$\pm$0.5 | **10.1$\pm$0.4** |
| NIFTY | COVID | 26 | 1310$\pm$196 | 1300$\pm$100 | 1249$\pm$62 | **1162$\pm$98** |
| NIFTY | GFC | 402 | 677$\pm$67 | 677$\pm$46 | 700$\pm$34 | **600$\pm$28** |

**Paired moving-block bootstrap vs LSTM** (`walk_forward_ci_bootstrap.json`):
- SPY COVID: **RSE $-33.2\%$, CI $[-41.9,-15.7]$, P(improve)=1.00** (significant).
- SPY GFC: **W-DRO-T $-23.5\%$, CI $[-39.8,-4.0]$, P=0.99** (significant); RSE $-15.1\%$ P=0.94.
- NIFTY GFC: W-DRO-T $-11.3\%$, CI $[-33.1,+5.6]$, P=0.88 (suggestive).
- NIFTY/SPY COVID small-$n$ (26/30): wide CIs except the RSE SPY-COVID win.

**Cross-market transfer, 5 seeds** (`wf_cross_market_results.json` /
`_bootstrap.json`), train one market's calm, deploy frozen on the other's
crises, destination friction:
- SPY$\to$NIFTY COVID (acute): **RSE $-25.5\%$, P=0.97**; W-DRO-T $+34.2\%$, P=0.00 (worst).
- SPY$\to$NIFTY GFC (grinding): RSE $-20.7\%$, P=0.95.
- NIFTY$\to$SPY GFC (grinding): **W-DRO-T $-28.0\%$, CI $[-43.6,-10.9]$, P=1.00**; RSE $+18.0\%$, P=0.01 (worse).
- NIFTY$\to$SPY COVID (acute): W-DRO-T $-22\%$, P=0.87.

**The (crisis-type $\to$ best-architecture) map is invariant to the
training market.** RSE wins *acute* crashes (native and transferred);
the low-turnover transformer wins *grinding/high-friction* crises (native
and transferred); each is significantly the *worst* choice on the other's
regime. This is strong evidence the structure is intrinsic to the crisis
dynamics and friction, not the market.

## 2. Three improvement investigations (honest, evidence-gated)

1. **Adaptive (vol-conditioned) Wasserstein radius** (`w_dro_t_adaptive.py`).
   **Negative, and diagnostic.** The vanilla and adaptive models are
   *bit-identical* at 5 seeds (SPY COVID 53.2$\pm$1.6 both; GFC 9.9$\pm$0.2
   both; `wf_wdrot_results.json`), and the DRO-radius ablation is flat over
   $\varepsilon\in[0,0.2]$ (13.033$\to$13.030). The Blanchet--Murthy
   gradient-norm penalty is $\sim$0.016% of the loss at $\varepsilon=0.1$
   (a first-order small-radius term by construction), so it is
   **numerically inert**: W-DRO-T behaves as an *entropic transformer*, and
   its walk-forward wins are **architectural (low turnover), not from the
   DRO.** This reframes W-DRO-T honestly.

2. **Friction-aware / rich-feature RSE** (`rse_improved.py`,
   `wf_variants_results.json`). Training under the deployment friction
   controls turnover (3$\times$ friction cut NIFTY turnover 0.84$\to$0.67)
   but yields a regime-split tradeoff, not a dominant model. Rich 9-d
   regime features are mixed. Conclusion: the turnover--CVaR frontier is
   *controllable*, reinforcing the friction-conditional thesis; not a win.

3. **Whalley--Wilmott/Zakamouline no-trade-band overlay**
   (`no_trade_band.py`, `wf_band_*.json`). Model-agnostic, inference-only.
   Band half-width $h\propto(c\,S\,\Gamma/\gamma)^{1/3}\propto
   (c/(\sigma\sqrt\tau))^{1/3}$: widens with friction, tracks local gamma.
   **Result (5 seeds): iso-CVaR turnover $-30$ to $-50\%$ on low-friction
   SPY** (K=0.6 safe; K=1.0 significantly worse on post-COVID, P=0.02);
   **no CVaR help on high-friction NIFTY crisis** (the CVaR tail needs the
   trades a mean-variance-optimal band suppresses). Worthy as a deployment
   (market-impact) contribution, not a CVaR win.

## 3. Reframed narrative (Phase-13 restructuring, evidence-driven)

**One-sentence thesis.** *Under transaction-cost frictions no single deep
hedger dominates out-of-sample; the optimal architecture is governed by a
turnover--responsiveness tradeoff that depends on crisis type (not the
market) -- a regime-switching ensemble is the acute-crash specialist and
attains the lowest in-distribution tail risk, while a low-turnover
transformer is the grinding/high-friction-crisis specialist -- and a
gamma/vol-scaled no-trade band trims turnover at iso-CVaR for low-friction
deployment.*

This unifies the previously diffuse W-DRO-T / 3SCH / RSE contributions
under one mechanism (the turnover--CVaR frontier), turns the "W-DRO-T"
contribution into an honest characterization (DRO inert; the transformer's
low turnover is what pays), and adds a microstructure-grounded overlay and
a cross-market generalization result.

## 4. Manuscript changes required (pass 5)

- **Table 7 (walk-forward):** replace 3-seed numbers with the 5-seed table
  above (add W-DRO-T column); add a companion bootstrap-CI table (paired
  $\Delta$CVaR% vs LSTM, P(improve)) for all cells.
- **New subsection / table:** cross-market transfer (crisis-type invariance).
- **New paragraph:** DRO-inert finding (adaptive $\equiv$ vanilla;
  $\varepsilon$-ablation flat); scope W-DRO-T's edge as architectural.
- **New paragraph / small table:** no-trade-band overlay (iso-CVaR turnover
  cut on US books; microstructure grounding; NIFTY null result stated).
- **Abstract / intro / conclusion:** adopt the crisis-type$\times$friction
  thesis; keep RSE's in-distribution primacy; remove any implication that
  the Wasserstein-DRO penalty drives W-DRO-T's crisis performance.
- **Reproducibility:** point to `results/auto` JSONs, `experiment_manifest.json`,
  `seeds.json`, `COLAB_RUN.md`; note MPS-vs-CUDA determinism.

## 5. Remaining weaknesses / reviewer risks

| Item | Status |
|---|---|
| COVID cells $n=26$--30; only RSE SPY-COVID is significant there. | Disclosed; bootstrap CIs quantify; large-$n$ GFC cells carry the W-DRO-T claim. |
| Novelty: components recombine known ideas. | Mitigated by the honest characterization (DRO inert) + the crisis-type$\times$friction law + cross-market invariance + the microstructure overlay -- the *findings* are the contribution, not a new SOTA number. |
| No-trade band gives no CVaR win, only turnover. | Framed as a deployment/market-impact contribution, not a tail-risk win. |
| In-distribution 10-seed Colab rerun (`run_full_experiments --all`) did not fully push. | Verified pass-4 numbers stand (`statistical_analysis.json`); rerun optional. |
| Cross-market run used 5 seeds but small COVID $n$. | GFC transfers (n=402/472) are significant and carry the invariance claim. |

## 6. Publication-readiness (revised)

| Venue | Verdict |
|---|---|
| ICAIF / NeurIPS / ICML | **Accept-leaning**, materially stronger than pass 4: one coherent thesis, two significant in-market results (RSE acute P=1.00; transformer grinding P=0.99), a cross-market invariance result (P=1.00 on NIFTY$\to$SPY GFC), an honest mechanistic finding (DRO inert), block-bootstrap CIs throughout, and a microstructure-grounded deployment overlay. Limitations stated, not discovered. |
| *Journal of Risk* | **Accept with minor revision** -- the friction-conditional + no-trade-band recipe is the actionable artefact. |
| Mathematics of OR | Still **major revision** on the Wasserstein theory (now honestly scoped as inert in this regime). |

## 7. Files (pass 5)

New code: `w_dro_t_adaptive.py`, `rse_improved.py`, `no_trade_band.py`,
`wf_variants_pilot.py`, `wf_band_pilot.py`, `wf_cross_market.py`,
`walk_forward_bootstrap.py`, `analyze_band.py`, `sanity_check.py`.
Reproducibility: `run_all.sh`, `run_single_experiment.sh`, `push_results.sh`,
`COLAB_RUN.md`, `PACKAGING.md`, `experiment_manifest.json`, `seeds.json`,
`.gitignore`, `README.md`. Fix: `jaws_research/experiments/ablation.py`
(mkdir outputs). Results: `results/auto` branch.

---

# Pass 8 (2026-07-14): independent number-level re-verification of `icaif2026.tex`

Recomputed every quantitative claim in the submission draft from artifacts
(71 checks): the OOD table, coverage table, transfer, band and bootstrap
claims all reproduce. Fixed in this pass: the untraced in-distribution BS
control row (now regenerated reproducibly by `indist_bs_control.py` →
3.251±0.016 / 3.556±0.018 / turnover 1.70 on the exact `full_tc_validation`
test sets); RSE in-dist turnover (1.38, not 1.14); 3SCH's SE-vs-SD mixup
(±0.022); the mis-attributed in-dist statistics (cost-inclusive RSE–LSTM gap
is −2.5%, p=5.4e−8, d=−5.16; the −3.29%/8.2e−10/−7.41 set is no-cost); the
DRO ε-sweep description (calm-trained, *stress-evaluated* — which strengthens
the inertness finding — 3-seed means 13.935→13.932, max per-seed move 0.025%
so "<0.03%", not "<0.02%"); the band paragraph (single-sourced to
`wf_band_results.json`: K=0.6 → −27–34% turnover at iso-CVaR, K=1.0 →
−36–48% but calm +4.4%, P=0.02); the unsupported "10–15 bps" crossing (now
bracketed inside (3,18) bps, including the Discussion instance); the FRTB
"<1%" (now "~4% on the calm cell", derivable from Table 2); the Conclusion's
"24–30% / 7%" (→ 23–29% / ~2%; the 7% was the withdrawn 1-seed artifact);
`fig:tails` cross-reference and caption ("each specialist loses to the
other", not "worse than the baseline"); 3-seed disclosure for
transfer/coverage/band (the pass-5 claim of a five-seed cross-market run was
wrong); a new 3SCH column in the OOD table; a banded-control disclosure
(1026 / 454 / inactive on SPY); equations aligned to code (jump score RV²/BV
per `rse.py`, no "Jump>1" threshold; RV as trailing sd; block length
max(2, round(n^{1/3}))); `\R` defined (was a compile error); bib repairs
(Horvath–Teichmann–Žurič; Imaki et al. No-Transaction Band Network;
Lütkebohmert–Schmidt–Sester *Robust deep hedging* 2022; identifying header
removed).

Open provenance items for camera-ready: RSE expert/K ablation numbers trace
only to the thesis-era deliverable (no raw JSON); the "≈0.02% of loss"
penalty share is a pass-5 session measurement; `wf_wdrot_adapt.json` is a
stale 1-seed pilot superseded by the paired 3-seed comparison inside
`wf_wdrot_results.json` (adaptive ≡ vanilla to 3 s.f., not bit-identical).

---

# Pass 10 (2026-07-26): repository restructure, statistical robustness audit, protocol correction

**Repository.** Reorganised into `src/ experiments/ analysis/ scripts/ config/
results/ docs/ paper/ tests/ archive/`; every path reference repaired and
re-verified (8 tests pass, `sanity_check.py` ALL OK, all runners import, figures
regenerate). Tracked-file count 562 → 257. Untracked from the index, keeping
local copies: 180 third-party paper scans (`archive/reference/`, a
redistribution problem), 78 thesis-era deliverables and 9 reports carrying the
author's name and enrolment number, and the institutional logos — the code
artifact previously **broke double-blind and redistributed others' material**.
Added `analysis/verify_paper_numbers.py`, which regenerates every manuscript
number from the artefacts and exits non-zero on mismatch.

**Statistical robustness (new).** The moving-block bootstrap used
`L = max(2, round(n^(1/3)))`, giving L=7–8 on the largest cells while
stride-one windows share 29 of 30 days. Added `--block-length` and re-ran every
bootstrap at **L=30** (`results/sensitivity/`). Outcome, reported in the paper:
the deployment gap survives on three of four cells under either rule (not the
same three); RSE acute **strengthens** (CI [−41,−25]); RSE beats the control on
the acute cell significantly at L=30 (−10.3%, P=1.00); **W-DRO-T's in-market
grinding advantage does not survive** (P 0.99 → 0.88) and is downgraded to
suggestive.

**Protocol correction (material).** `walk_forward_backtest.py` trains the
deployment battery at 50/45/50/80 epochs (LSTM/3SCH/RSE/W-DRO-T), and RSE at 50
gets no entropic stage at all. The manuscript claimed an identical 80-epoch
budget "so comparisons are not confounded by training effort" — true only of the
in-distribution benchmark. Verified that the coverage, retraining and DRO
experiments are all within-architecture and therefore unaffected; only the
cross-architecture ordering is confounded. The paper now states the budgets and
works the confound through: it runs against RSE and for W-DRO-T, so the acute
result is not a training-effort artefact while the grinding one is downgraded.

**Manuscript.** Corrected the acute-cell CV range (14–17% → 4.6–17%), the calm
spread (4% → 5%), and over-scoped plural claims about "deep hedgers"; added the
missing ε=0.15 ablation row; removed a duplicate `amssymb` load that **breaks
compilation** on unicode engines. Added a reproducibility paragraph, cited
Mikkilä–Kanniainen, He–Sutter–Gonon and the concurrent Zernikov preprint, and
scoped the DRO negative result to the first-order dual penalty. Compiled with
tectonic: clean, **8.0 pages including references**.
