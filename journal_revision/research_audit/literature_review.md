# Literature review and originality assessment

**Verification method.** Every reference used in the revised manuscript was
checked against a primary record (publisher page, Crossref/DOI, arXiv abstract
page, ACM DL). The verification log, with quotations, is
`literature_verification_raw.md`; the verified BibTeX is
`manuscript/references.bib` (built from `references_verified.bib`; entries
with unverifiable fields have those fields omitted). Items that could not be
verified are listed in §8 and are **not cited**.

---

## 1. Deep hedging: foundations
* **Buehler, Gonon, Teichmann & Wood (2019, QF 19)** — neural policies minimising
  convex risk measures of terminal P&L under frictions; trained on simulated
  (Heston) paths; shows learned hedges approach indifference pricing and beat
  the complete-market delta once costs are present. Evaluation is in-model.
* **Kozyra (2018, Oxford MSc thesis)** — the LSTM hedger with a CVaR→entropic
  curriculum and bounded ratio used as our baseline.
* Extensions: **Fecamp, Mikael & Warin (2021, J. Comput. Finance)** (discrete-time
  incomplete markets), **Imaki et al. (2023, J. Financial Data Sci.)** (no-transaction
  band network), **Carbonneau (2021, IME)** (long-dated claims), **Horvath,
  Teichmann & Žurič (2021, Risks)** (rough volatility), **Murray et al. (2022,
  ICAIF)** (continuous RL across risk aversions), RL hedging (**Kolm & Ritter 2019**;
  **Cao et al. 2021**, both JFDS), **Buehler et al. (2021, arXiv)** on removing
  simulator drift via near-martingale measures — itself a statement that the
  *training measure* matters.

## 2. Which measure to train on: historical, simulated, generated
* **Mikkilä & Kanniainen (2023, QF 23)** train on six years of intraday S&P 500
  option data and find that an agent trained on actual data outperforms one
  trained on synthetic data from a calibrated SV model. *This runs opposite to
  the simulated-measure advantage we find; the settings differ (traded options,
  intraday data, a long multi-regime training history, same-period evaluation
  structure), and we discuss the difference explicitly.*
* **Ruf & Wang (2022, JBES 40)** — HedgeNet on real option panels; most of the
  gain over BS is recovered by linear regressions with a leverage term.
* **Nian, Coleman & Li (2021, JBF 133)** — sequential hedging models learned from
  market data.
* Generators as training measures: **Wiese et al. (2019, NeurIPS workshop)**,
  **Wiese et al. (2020, QF 20, Quant GANs)**, **Bühler et al. (2026 book chapter;
  arXiv 2020)** data-driven simulator for small data, **Gao et al. (2023, ICAIF)**
  agent-based simulator, **Cont et al. (2026, Management Sci.)** Tail-GAN,
  **François et al. (2025, arXiv)** joint return/IV-surface simulator with a
  2020–23 out-of-sample test.
* **Hashimoto, Hirano, Ozaki & Imajo (2026, arXiv 2608.20842)** — the closest
  conceptual precursor to our training-measure findings: they define a
  "compatibility gap" between synthetic and real hedging risk, bound the
  degradation by learning error plus that gap, and report that "statistical
  realism does not consistently predict hedging performance". Our results on
  raw crisis paths (more realistic resamples and wider supports do not help)
  are consistent with this and add a controlled decomposition of *why* a real
  calm window is a poor training measure for CVaR objectives.

## 3. Robustness and model uncertainty in deep hedging
* **Lütkebohmert, Schmidt & Sester (2022, QF 22)** — robust deep hedging over a
  parameter-uncertainty set estimated from rolling MLE on 20 S&P 500
  constituents (2008–March 2020); **tested on one COVID window (9 March–21 April
  2020, Asian ATM put, the single realised path of each stock)** and on three
  later non-crisis windows: robust hedges do better in the high-volatility
  window and slightly worse outside it. *Prior crisis-period evaluation of deep
  hedging exists; the ICAIF draft cited this paper only for robustness and
  understated this (R3 correct).*
* **Horvath, Teichmann & Žurič (2021)** — state that "as markets shift
  sufficiently far away from a presented regime into new, previously unseen
  territories, the hedging networks may have to be retrained"; their evidence is
  synthetic (rBergomi, varying H). *Prior recognition of the problem; no real
  crisis test.*
* **Hirano, Minami & Imajo (2023, ICAIF)** — adversarial deep hedging: a
  generator learns unfavourable path distributions jointly with the hedger,
  without a price-process model; evaluated on non-overlapping 20-day windows of
  S&P 500, a 1931–50 sample and Bovespa, with differences "typically less than
  2%" and no crisis-specific breakdown. *Directly addresses how the training
  measure should be chosen (R3 correct that it must be discussed).*
* **He, Sutter & Gonon (2025, NeurIPS)** — standard deep hedgers are "highly
  vulnerable to small perturbations in the input distribution"; adversarial
  training over a Wasserstein ball; real-data test from 9 March 2020; and a
  finding that robust parameter intervals in data generation "may be
  unnecessary—or even counterproductive". *Our wide-support result is of the
  same kind.*
* **Schneider, Looser, Garin, Liu & Kuhn (2026, arXiv 2610.07162; NeurIPS 2026
  workshop)** — WRAP: two-budget DRO around a temporally weighted empirical
  reference measure trading off "statistical precision and temporal relevance";
  chronological train/validation/test (2008–19 / 2020–23 / 2024–25) on fitted
  generative models. *The closest competitor on training-measure construction
  under non-stationarity; it post-dates the ICAIF submission.*
* **Limmer & Horvath (2024, Appl. Math. Finance)** robust hedging GANs; **Wu &
  Jaimungal (2023, Appl. Math. Finance)** robust risk-aware RL hedging under
  DGP misspecification; **Neufeld & Sester (2026, Math. Finance)** Wasserstein
  robust hedging around the empirical measure, outperforming delta hedging in a
  crisis; **Schmid & Oeltz (2025, arXiv)** model embeddings for fast regime
  adaptation.
* DRO theory: **Mohajerin Esfahani & Kuhn (2018, Math. Program.)**, **Blanchet &
  Murthy (2019, MOR)**, **Gao & Kleywegt (2023, MOR)**.

## 4. Crisis-period and regime-conditional evaluation
Lütkebohmert et al. (2022) and He et al. (2025): one COVID window.
**Zernikov (2026, arXiv 2605.21696)**: TD3 hedgers on SPX options, walk-forward
by year (2015–2023), learned "delta haircut" that is "regime-fragile" in 2022.
**Kumar (2026, arXiv 2608.29025)**: BTC options, no deep hedger beats classical
benchmarks, result "depends on market regime". Schneider et al. (2026):
regime shift via fitted models. *What remains under-studied:* frozen calm-trained
hedgers evaluated on several real crisis episodes of the underlying, against a
recalibrating classical control, with inference that respects how few
independent crisis episodes exist.

## 5. CVaR optimisation and tail-sample size
**Rockafellar & Uryasev (2000, 2002)**: CVaR as a convex, sample-average-
optimisable objective. Empirical CVaR concentrates at a rate governed by the
number of tail observations, ≈ (1−α)n (**Brown 2007, ORL**; **Kolla et al. 2019,
ORL**; **Pflug 2000**). Overlapping observations inflate variance and reduce
effective sample size (**Hansen & Hodrick 1980, JPE**; **Newey & West 1987,
Econometrica**). Block resampling for dependent data: **Künsch (1989, AoS)**,
**Politis & Romano (1992; 1994, JASA)**, **Politis & White (2004)** with
**Patton, Politis & White (2009)**, **Lahiri (2003)**. Multiple testing: **Holm
(1979)**. Sample-average approximation: **Shapiro, Dentcheva & Ruszczyński
(2021)**. Convex/entropic risk: **Föllmer & Schied (2016)**.
*Implication for this paper:* with α=0.95, a 30-window crisis cell yields two
tail observations; a 722-window calm training set yields ~36 tail windows but
only 3–4 distinct episodes. Neither the ICAIF draft nor, to our knowledge, the
deep-hedging literature makes the tail-sample count of the *training* measure
explicit.

## 6. Frictions
**Leland (1985)**, **Whalley & Wilmott (1997)**, **Zakamouline (2006)**: no-trade
bands and their asymptotics (used for the banded control).

## 7. Regime switching and mixtures of experts
**Hamilton (1989)**; **Jacobs, Jordan, Nowlan & Hinton (1991)**; curriculum
learning **Bengio et al. (2009)**. No deep-hedging paper using a gated
mixture of experts was found (arXiv searches; SSRN and full-text Scholar not
searched); Schneider et al. list regime-aware reweighting as future work.
Novelty of such an architecture can only be claimed "to our knowledge", and —
given E6 — the revised paper does not claim a regime-detection mechanism.

## 8. Not cited (unverifiable)
"Ambiguity-averse deep hedging with feature clustering" (no formal record);
Kondratyev & Schwarz "The Market Generator" (author string unverified); page
ranges of Fecamp et al. (2021) and of Ruf & Wang (2020) review.

---

## 9. Originality: what is known, what is open, what this paper adds

**Already known (must be credited):**
1. Deep hedgers degrade out of their training regime (Horvath et al. 2021,
   stated; Lütkebohmert et al. 2022 and He et al. 2025, one COVID window;
   Zernikov 2026, regime fragility of RL hedgers).
2. Robustification of the training measure (parametric uncertainty sets,
   Wasserstein DRO, adversarial generators, temporal reweighting) is an active
   line (Lütkebohmert et al.; Hirano et al.; Limmer & Horvath; He et al.;
   Neufeld & Sester; Schneider et al.).
3. Statistical realism of a synthetic training measure need not predict hedging
   performance (Hashimoto et al. 2026); robust intervals in data generation can
   be counterproductive (He et al. 2025).
4. Gated mixtures, DRO dual penalties and curricula are established ML devices.

**Open questions this paper can answer with its data:**
* Q1. For a CVaR deep hedger trained on a *calm* real window and frozen, how
  large is the out-of-regime loss against a recalibrating delta on *several* real
  crisis episodes, and how much of that evidence is statistically informative?
* Q2. Why does replacing the calm real window by a simulated or resampled
  measure help, once batch size, update count and P&L units are equalised:
  path count, path independence/tail diversity, or the source of the paths?
* Q3. Within a stochastic-volatility simulator, how should the volatility
  support be chosen, does the answer depend on the other model parameters, and
  does a rule chosen on development crises survive untouched markets/periods?
* Q4. Do regime-gated ensembles actually exploit regime information?

**Contribution claimed in the revision:** a controlled, pre-registered
empirical study of the *training measure* of CVaR deep hedging under
distribution shift, with matched optimisation and inference that respects the
number of independent crisis episodes; architectures are instruments, not the
contribution.
