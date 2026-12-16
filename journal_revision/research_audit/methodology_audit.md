# Methodology audit (scientific, statistical, mathematical)

Scope: the ICAIF 2026 submission (`deep_hedging_new/paper/icaif2026.tex`, PDF
`icaif2026.pdf`) and the code/artefacts that generate it
(`deep_hedging_new/`). Every finding below cites the file and line range that
establishes it. "Resolution" names the revision action; experiment ids refer
to `experiments/experiment_registry.csv`; numbers are in
`results/processed/` and `results/statistical_analysis/`.

Severity: **A** = threatens a headline claim; **B** = changes interpretation or
magnitude; **C** = reporting/reproducibility.

---

## 0. What is sound (and is kept)

* **Causality of features.** `walk_forward_backtest.make_windows` (l.125–167)
  uses `log_returns[:, max(0,t-20):t]`, i.e. strictly trailing returns; the
  perturbation regression test (`tests/test_walkforward_causality.py`) is
  meaningful. Verified by reading; the suite was re-run (see
  `logs/validation_report.md`).
* **Paired evaluation.** All policies are evaluated on identical, ordered test
  windows (`shuffle=False`), so paired comparisons are well defined.
* **Number provenance.** `analysis/verify_paper_numbers.py` reproduces the
  paper: re-run 2026-12-16, **369 passed, 0 failed**. The problems below are
  in design and interpretation, not in transcription.
* **The classical control** in the deployment battery (Φ(d1) on the trailing
  realised-volatility feature, `wf_classical_baseline.BSDelta`) is information-
  matched with the networks (same feature vector).

---

## A. Training-measure specification (prompt item A)

### A1 [A] The "effective-sample-size" mechanism was asserted, not tested
Paper §5.3 ("The direction is the finding"): "deployment risk falls with the
effective sample size of the training measure and rises with its
heterogeneity". The five "interventions" each change several factors at once
(below), and none varies the number of independent paths alone. The only
experiment that does — `experiments/sample_size_ladder.sh` (σ ∈ [0.15,0.20],
n ∈ {750, 3000, 10000, 40000}) — exists in the artefacts
(`results/coverage/coverage_dose_response.json`, keys `*_hi0.2_n*`) but is
**not reported**, and its own manifest entry (E7c) concludes "training-set size
is not the lever either". Re-analysis (3 seeds, CVaR95):

| cell | BS | calm real | n=750 | 3,000 | 10,000 | 40,000 |
|---|---|---|---|---|---|---|
| SPY COVID | 33.3 | 44.7 | 30.4 | 31.8 | 44.9 | 35.3 |
| SPY 2021 | 12.8 | 11.9 | 10.8 | 10.5 | 10.4 | 10.0 |
| SPY GFC | 8.4 | 13.2 | 7.1 | 8.0 | 8.3 | 8.3 |
| NIFTY COVID | 1149 | 1310 | 1023 | 951 | 915 | 828 |
| NIFTY GFC | 418 | 677 | 472 | 447 | 459 | 443 |

At n=750 — the same order as the 722 real windows — the simulator already
beats real-window training on every crisis cell. So the real-vs-simulated gap
is **not** a matter of path count. That ladder is itself confounded (A3), hence
E1.

### A2 [A] "Sample count dominates" (stride-30 arm) is an optimisation artefact
`wf_mechanism.py` l.127–133: real arms use `wf.make_loader` (batch 64), the
bootstrap arms `s2r.make_loader` (batch 256); `ThreeStageTrainer` runs a fixed
number of *epochs*. Gradient updates per arm:

| arm | paths | batch | updates (30+20 epochs) |
|---|---|---|---|
| real stride 1 | 722 | 64 | 12×50 = **600** |
| real stride 30 | 24 | 64 | 1×50 = **50** |
| bootstrap / Heston 40k | 40,000 | 256 | 157×50 = **7,850** |
| Heston n=750 (ladder) | 750 | 256 | 3×50 = **150** |

The stride-30 policy (Table 3, +43…+198%) is close to untrained. Resolution:
E2 at matched updates.

### A3 [A] Real-vs-simulated comparisons change four things at once
Between "calm real window" and any simulated/bootstrap arm, the original runs
change simultaneously: (i) the measure; (ii) independence of paths;
(iii) batch size 64→256 (minibatch CVaR95 averages k=3 vs k=12 worst paths);
(iv) updates ~600→~7,850; (v) **P&L units**: real windows are in raw index
points (`make_windows` keeps raw closes; SPY ≈ 225–320, NIFTY ≈ 8,000–12,000),
simulated/bootstrap paths start at S0=100. The objective is not scale-free:
the entropic stage uses λ=1 on raw P&L (`losses.EntropicLoss`), and gradient
clipping at norm 5 acts on raw-unit gradients. For NIFTY, P&L of order 10²–10³
index points makes the entropic risk ≈ max loss of the batch. Resolution: E2
trains every arm with one procedure; per-path normalisation to S0=100 is a
pure change of units (payoff, hedge gains and proportional costs are
1-homogeneous in the path) and is applied to all arms, with a raw-unit real arm
retained to measure the scale effect.

### A4 [B] The coverage ladder is causal only *within* the simulator
Within `coverage_dose_response.sh` the simulator, architecture, budget (fixed
n=40,000 ⇒ fixed updates) and seeds are held fixed and only σmax moves. That
part is a valid intervention, and the result (risk minimised at σmax ≈
0.2–0.3, rising to σmax=1.1) is internally sound. Caveats: (a) σ takes **8
discrete equally-spaced values** in [0.15, σmax] (`simulate_regime_spanning`
l.55–56), not U[0.15, σmax]; (b) widening σmax also changes the *mean* σ of the
training measure and the share of calm paths (at σmax=1.1 only 1 of 8 buckets
is below 0.3), so "breadth" and "location" are not separated; (c) 3 seeds
(5 at endpoints). Interpretation must be "a measure concentrated near the
calm regime beats one that spreads mass to high volatility", not "narrow beats
broad" in general. Resolution: E1 crosses σmax with n; E4 varies the other
Heston parameters; E5 tests the selected σmax out of sample.

### A5 [B] "Heterogeneity" is never measured
The paper uses "heterogeneity" for: wider σ support, longer bootstrap block,
jumps, and a larger Wasserstein radius. These are different objects (mixture
dispersion, serial dependence, marginal kurtosis, an ambiguity set). No common
statistic is defined. Resolution: the revised paper uses the specific
intervention names and does not claim a single law. Two measured quantities
replace the word: (i) the number of distinct episodes among the worst 5% of
training paths (real stride-1: 37 tail windows from 4 episodes for SPY, 36 from
3 for NIFTY; `results/processed/tail_diversity.json`); (ii) the volatility
composition of the CVaR tail of a Heston mixture (92% of the tail of
[0.15,1.10] from σ ≥ 0.96, none from σ ≤ 0.60;
`results/processed/tail_composition.json`), backed by a short, correct
proposition for scale mixtures (Gaussian: the largest-scale component takes
over the tail; regularly varying: tail share ∝ w_j σ_j^β). This is offered as
a mechanism consistent with the data, not as a proof that it is the cause.

### A6 [C] Selection of the "best" measure uses the evaluation cells (R2)
`analysis/coverage_curve.py` identifies the optimum per cell on the test cells.
Resolution: E5 freezes a selection rule on the development cells and tests on
untouched markets/periods.

---

## B. Simulator vs historical information (prompt item B)

### B1 [resolved by audit] Deployment experiments are information-matched
Paper §3.1: "the volatility statistic is the trailing realised volatility on
real data and the model's instantaneous variance on the simulator". **This is
false for every sim→real experiment**: `wf_sim2real.features_real_layout`
(l.69–92), used by the coverage ladder, sample-size ladder, mechanism and
generality runs, computes the *same strictly-trailing realised-volatility
estimator* from the *simulated price path* (20-return window, in-window only,
clipped to [0.05, 1.5]). The simulated policy never sees latent variance.
Resolution: correct the text; no rerun needed (E3 recorded as resolved by
audit).

### B2 [B] In-distribution Table 1 is *not* information-matched
`in_distribution_benchmark.py` uses `DataGenerator` → `MarketEnv.get_features`,
which includes the **latent variance v_t** (`market_env.py` l.194–230), whereas
the "BS-Δ (control)" row uses a **constant σ=0.2** delta
(`market_env.py` l.95 `bs_model = BlackScholesModel(sigma=bs_sigma=0.2)`;
`indist_bs_control.py`). Hence (i) in Table 1 the networks have strictly more
information than the control; (ii) "BS-Δ control" denotes two different
policies in Tables 1 and 2. Also T=30/365 there vs 30/252 in deployment.
Resolution: the revised paper labels Table 1 as an implementation check, states
the information set of each policy, and draws no conclusion about learned vs
classical hedging from it.

### B3 [C] Within-window volatility estimator
The RV feature uses only returns *inside* the 30-day window (not the
pre-window history), so at t ∈ {0,1} it is clipped to 0.05 and for t < 20 it
is a short-sample estimate. Identical for all policies (incl. the control), so
not a bias between them, but it handicaps the control at the start of every
window and should be disclosed. (A desk would use pre-window history.)

---

## C. Effective sample size (prompt item C)

### C1 Definitions
For stride-1 30-day windows over m daily returns there are m−30 windows, but
any two windows more than 30 days apart are disjoint, so the number of
non-overlapping windows is ⌊(m−1)/30⌋ ≈ 24 for 2017–2019. Under weak dependence
of daily returns, a window-level statistic has a long-run variance inflated by
≈ (2·30−1)/… — the overlapping-observations problem of Hansen & Hodrick (1980).
Simulated Heston paths are i.i.d. across paths by construction (independent
normal draws per path; seeds distinct per σ bucket).

### C2 [B] For CVaR training the relevant quantity is the *tail* sample
CVaR95 depends on the worst 5% of paths. In the calm real window, the worst
windows cluster in a few episodes (Feb 2018 "Volmageddon", Q4 2018). We report
the number of distinct episodes represented among the worst 5% of training
paths (results/processed/e2_tail_diversity.*). This is a diagnostic, not a
causal variable.

### C3 [B] Bootstrap resampling does not create information
The i.i.d. resample (B=1) of the 754 calm daily returns produces 40,000
"independent" paths but contains no new information about the return
distribution; its benefit, if any, is a smoothing/augmentation of the empirical
path measure (it destroys the clustering and recombines returns into many
distinct paths). The original text's reading of B=1 as "more effective samples"
conflates path count with information. Resolution: language corrected; E2
compares B=1 vs real windows at **matched path count** (n=722), which isolates
independence/recombination from count.

---

## D. Statistical inference (prompt item D)

### D1 [A] CVaR95 on acute cells is the mean of two windows
`evaluate` uses `pnl <= np.percentile(pnl, 5)` (linear interpolation). Number
of windows entering CVaR95: n=26 → 2; n=30 → 2; n=220 → 11; n=402 → 21;
n=472 → 24 (E8). On SPY COVID the two tail windows start 2020-02-06 and
2020-02-07 (adjacent, sharing 29 of 30 days); on NIFTY COVID 2020-02-03 and
2020-02-18. Each acute cell is **one episode**. No resampling of 26–30 windows
can produce frequentist evidence about the population of crash episodes.

### D2 [A] The L=30 bootstrap is degenerate on acute cells (R3 correct)
`walk_forward_bootstrap.block_length` (l.~45) returns `min(L, n)`; with
L ≥ n the circular bootstrap draws a single block = a cyclic rotation of the
original sample; CVaR is order-invariant ⇒ every resample has the same CVaR.
E8 confirms: SPY COVID, LSTM vs control, L=30 interval [+18, +60] = range of
the five per-seed point estimates (+18.1…+60.4). The paper's "the RSE result
strengthens at L=30" is an artefact.

### D3 [A] Block-length sensitivity on the large cells
E8 (paired CBB, B=5000, LSTM vs control):
* SPY GFC: L=3 [+30,+85] P=0.00 … L=15 P=0.06, **L=30 [−22,+86] P=0.13** →
  the deployment gap is *not* significant at the conservative block length.
* NIFTY GFC: significant at every L (L=30 [+4,+109], P=0.02).
* SPY 2021: LSTM better than control, P(improve)=0.78–0.98 depending on L.
The paper's statement "remains significant on three of the four crisis cells
under either choice" counts NIFTY COVID at L=30, which is the degenerate case.

### D4 [A] Episode-level analysis
Cutting each cell into consecutive non-overlapping blocks of 30 window starts
and comparing worst-window losses (seed-averaged P&L), the calm-trained LSTM
is worse than the control in **3/16** SPY-GFC episodes (two-sided sign test
p=0.02 *in the opposite direction*), **6/14** NIFTY-GFC episodes (p=0.79) and
3/8 SPY-2021 episodes. The CVaR gaps on the GFC cells come from one or two
episodes each (SPY: windows starting 27 Aug–11 Sep 2008, i.e. Lehman/October
2008; NIFTY: the January 2008 crash and October 2008), see
`results/figures/fig_episodes.pdf`. This sharpens rather than refutes the paper: the
failure is a failure in the *most extreme* episode of each cell, which is what
CVaR measures, but the independent evidence is ≈ one episode per cell, ≈ four
episodes in total.

### D5 [B] "P(improve)" is not a p-value; Holm on it is approximate
`P = Pr*(ΔCVaR < 0)` is the bootstrap distribution mass below zero. The paper
converts it to "two-sided p = 2·min(P, 1−P)" and applies Holm. This is a
percentile-interval inversion, valid only asymptotically and only if the
bootstrap is consistent for CVaR under the dependence structure — which fails
in D1/D2. The revised paper reports intervals and P* as descriptive bootstrap
quantities and uses exact sign tests across independent units (episodes,
cells) for any inferential claim.

### D6 [B] Seed pooling
Draws are pooled across seeds (B per seed), so the reported interval is for a
*randomly drawn seed*, i.e. a mixture over training randomness and window
resampling. That is a defensible target ("what one gets from one training
run"), but it is not the uncertainty of the seed-average policy and it is
dominated by seed dispersion on small cells (D2). Resolution: report both the
seed-mean point estimate with its across-seed s.d. and the pooled interval.

### D7 [C] Multiple testing
Fifteen architecture-cell comparisons were Holm-corrected; the training-measure
ladders (dozens of comparisons) and the band/retraining/transfer analyses were
not. Resolution: the revised paper designates a small set of confirmatory
hypotheses (E5, pre-registered) and labels all else exploratory.

---

## E. Training-budget fairness (prompt item E)

### E1 [B] Deployment epochs 45–80 across architectures (R1, R3)
`walk_forward_backtest.py` l.225–286: LSTM 30+20, 3SCH 20+10+15, RSE 50,
W-DRO-T 80.

### E2 [A] RSE trains with a different *objective*
`rse.RSETrainer.train(epochs=50)` (l.577–604): stage1_epochs=50,
stage2_epochs=0 ⇒ **no entropic stage**; the three experts are each pretrained
for 25 CVaR epochs and the gate for 25 CVaR epochs. The LSTM baseline gets 30
CVaR + 20 entropic epochs (+ turnover penalty). Thus RSE vs LSTM confounds
architecture with objective (pure CVaR95 vs CVaR→entropic) and with compute
(75 expert-epochs + 25 gate-epochs vs 50). Resolution: E6 includes an LSTM
trained 50 epochs CVaR-only (objective control) and evaluates the same frozen
experts with uniform and constant weights.

### E3 [C] Training friction is 10 bps everywhere
`ThreeStageTrainer._compute_pnl(transaction_cost=0.001)` and
`RSETrainer._compute_pnl(tc=0.001)` are called with the default; training
friction is 10 bps for SPY, NIFTY and DAX alike; evaluation charges 3/18/5 bps.
The `wf_sim2real` docstring ("with the deployment friction") is false. This is
common to all arms (not a between-arm confound) but must be disclosed;
"friction-aware" interpretations (§5.6 "the friction level sets which policy to
prefer") are not supported, since no policy was trained at its deployment
friction.

### E4 [C] Early stopping is on the training set
`train_full(loader, loader)`: the "validation" loader is the training loader;
stage 1 restores the best of the epoch-10/20/30 states by *training* CVaR.
Not a leak, but it is not early stopping in the usual sense. The matched
trainer of the revision uses a fixed budget and no restoring.

---

## F. RSE interpretability (prompt item F)

### F1 [A] There are no regime labels
`RegimeClassifier` (l.142–185) is an MLP with softmax output trained only
through the hedging loss. "Posterior over K=4 regimes p(r_k=j | I_{0:k})"
(paper Eq. 7) is a misnomer: it is an unsupervised soft gate. Since
w(k) = p(k)ᵀ softmax(A), the gate is a convex combination of four fixed weight
vectors; regimes have no identified economic meaning.

### F2 [A] The jump feature is degenerate for t < 20
`_rolling_bipower_variation` (l.123–131) returns 0 for t < window=20, so
`jump_ratio = rv/(bv + 1e-8)` ≈ 10⁸·RV² for the first 20 of 30 decision times
of every window. The gate's input is then dominated by an ε-scaled squared
realised volatility; the "bipower-variation jump ratio" of Eq. (6) is not what
the network sees on two thirds of decision times. Also BV uses returns
t−20…t−1 while RV(20) includes t (minor).

### F3 [B] BatchNorm with calm-period statistics
The gate MLP has `BatchNorm1d` after the first layer; in evaluation it uses
running statistics from the calm training window, so crisis inputs are
evaluated far outside the normalised range: the gate can saturate in a fixed
direction irrespective of any learned "regime" semantics.

### F4 Evidence needed for the mechanism claim
"The classifier reads the shift out of the trailing statistics and reweights
the experts" requires (i) time variation of w(k) that tracks the regime and
(ii) better performance than the *same* experts with time-invariant weights.
Resolution: E6 (gate traces; RSE vs uniform vs constant-weight mixture vs each
expert, all from the same frozen experts).

---

## E′. The "inert Wasserstein penalty" (ICAIF §5.4) is an implementation artefact

### E′1 [A] Wrong scale of the penalty
Both implementations — the deployed `src/hedgers/w_dro_t.py` (l.79–111) and
the archived trainer that produced the ε-sweep
(`archive/jaws_research/train/trainer.py` l.196–212) — compute
`grad = autograd.grad(rho_batch, x)` where `rho_batch` is the **batch-level**
risk (entropic over the batch), then `grad.norm(dim=-1).mean()` (Euclidean norm
per *time step*, averaged over batch and time). Since ∂ρ_batch/∂x_i = (Z_i/B)
∇ₓL_i (Z = dual weights), the per-sample gradient is scaled by ≈ 1/B, and the
per-step averaging shrinks it by a further ≈ 1/√T relative to a full-path norm.
Measured ratio of the implemented penalty to the per-sample, full-path
first-order term: **0.0025–0.0037 at B=64 and 0.0013–0.0019 at B=128**
(`experiments/new_experiment_02/dro_penalty_scale.py` →
`results/processed/dro_penalty_scale.json`), i.e. ≈ 1/(B√T). The ε-sweep over
[0, 0.2] therefore probed effective radii of order 10⁻⁴.

### E′2 [A] The sweep was run on a different code path
The ε-sweep (`results/logs/173448_python.log`) comes from
`archive/jaws_research/experiments/ablation.py`: a separate implementation,
2,000 simulated paths, 10 CVaR + 8 entropic epochs, evaluated on a *simulated*
COVID-stress measure — not the W-DRO-T of the deployment battery. Across seeds
its CVaR varies 13.0–16.1 while across ε it varies in the third decimal: the
sweep shows that a ~10⁻⁴-scaled penalty does nothing, which is expected.

### Resolution
The ICAIF claims "the W₁ gradient penalty is inert at practical radii" and "a
negative result about a specific, widely used device" are **withdrawn**. E9b
tests a correctly scaled penalty (ε·Σᵢ‖∂ρ_batch/∂xᵢ‖_F, penalty ≈ 10% of the
risk term at ε=0.1).

---

## G. Financial interpretation (prompt item G)

### G1 [B] Synthetic options on real underlying paths (R1.6)
Payoff = (S_T − S_0)^+ with strike = first close of each window; no option
price, implied volatility or quoted spread is used; **no premium** enters the
P&L (P&L = −Z + Σδ ΔS − costs). Every number is a *hedging-error* risk for a
synthetic ATM call written at zero premium. CVaR is cash-invariant, so a
constant premium would not change any policy ranking; a premium that varies by
window (e.g. at implied vol) would. Resolution: framing corrected throughout;
the "deployment recipe" and desk-level advice are removed.

### G2 [B] P&L in index points; cells not comparable in level
CVaR is reported in raw units, so levels differ across markets (NIFTY ≈ 40×
SPY) and across time (SPY ≈ 70–150 in the GFC, ≈ 220–340 in 2020–21). All
cross-cell statements must be relative (e.g. vs the control).

### G3 [B] Rates and dividends
The simulator drifts at r (5% SPY, 6.5% NIFTY); real windows use adjusted
closes (dividends reinvested) and the d1 feature uses r=0; P&L ignores
financing of the hedge. Immaterial for 30-day horizons relative to crisis
moves, but disclosed.

### G4 [C] Data snapshot
yfinance `auto_adjust=True` back-adjusts for dividends, so levels change with
download date. The revision caches hashed CSV snapshots
(`data/data_manifest.json`); the SPY COVID control CVaR reproduces (33.25 vs
33.3 reported).

---

## H. Mathematical / textual consistency

| # | Location | Issue | Resolution |
|---|---|---|---|
| H1 | §3 "T = 30/365" | deployment code: `T_FRAC = 30/252` (Table 1 code: 30/365) | state both, per experiment |
| H2 | Eq. (1) cost term | code charges the initial purchase (δ_{−1}=0) and excludes terminal liquidation, as stated — consistent | keep |
| H3 | Eq. (3) | "which we implement exactly" + "O(ε²)": the dual is exact for the Wasserstein ball only under conditions on the loss (Lipschitz/growth); the first-order expansion is a linearisation; code penalises ‖∇_X ℓ‖₂ on *features* — the ball is therefore in feature space, not in path space | describe as "first-order gradient-norm regularisation in feature space" |
| H4 | "σ ∼ U[0.15, σmax]" | 8-point discrete grid | correct |
| H5 | Eq. (6) BV and jump ratio | see F2 | describe implementation as is; flag degeneracy |
| H6 | Eq. (7) "posterior" | see F1 | rename "gate probabilities" |
| H7 | 3SCH "α annealed 1→0" | code anneals 0.8 → 0.2 (`train_stage2` defaults) | correct |
| H8 | Limitations vs §5.3 | contradictions noted by R3 | rewritten from results |
| H9 | Entropic risk | code computes log E[exp(−λX)] (λ=1), i.e. λ·ρ_λ; units-dependent | define ρ_λ(X)=λ⁻¹ log E e^{−λX}; state λ=1 in P&L units |
| H11 | τ grid | `tau = linspace(T, 0, 30)`: τ reaches 0 at the last decision time (true remaining maturity 1/252), so the BS-delta feature and the control become a digital delta at k=29; identical for all policies | disclose |
| H12 | §5.4 "Equation (3) explains why [the penalty is inert]" | the penalty is mis-scaled by ≈1/(B√T) (E′1) | withdrawn |
| H10 | "CVaR pre-training" | minibatch CVaR = mean of the ⌊0.05·B⌋ largest losses in a batch, a biased estimator of CVaR of the training measure (bias depends on B) | state; matched B in revision |

---

## I. Resolution summary
See `logs/validation_report.md` §"Audit closure", which lists for every item
above whether it was fixed by a new experiment, by a text change, or remains a
limitation.
