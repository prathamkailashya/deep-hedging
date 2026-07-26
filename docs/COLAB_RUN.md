# Running the full experiment suite on Google Colab (GPU)

This reproduces the whole evidence chain and persists the result JSONs:
in-distribution 10-seed benchmark (+ TC-inclusive rerun, + classical control),
the causal out-of-distribution battery with block-bootstrap CIs, the classical
BS-$\Delta$ control, training-regime coverage, the rolling-retrain probe, the
no-trade-band overlay, the adaptive-DRO control, cross-market transfer, and the
Wasserstein-radius ablation.

**Why a GPU.** The only heavy model is W-DRO-T, whose dual penalty needs a
double backward through attention. On Apple MPS that serialises to ~18 min per
market-seed; on a Colab T4 it is ~2–3 min. Everything else runs in seconds.
Each script auto-detects the device (CUDA → MPS → CPU).

---

### CELL 1 — Get the code
Set **Runtime → Change runtime type → GPU** first.
```python
!git clone <REPO_URL> deep-hedging      # anonymised mirror for review
%cd deep-hedging
```

### CELL 2 — Dependencies
```python
!pip -q install "torch>=2.1" numpy scipy pandas yfinance
```

### CELL 3 — Verify GPU
```python
import torch
print("CUDA:", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU only")
```

### CELL 4 — Data
No manual downloads: the OOD battery pulls SPY and ^NSEI OHLCV through
`yfinance` at run time. Optionally cache to Drive (CELL 9).

### CELL 5 — Sanity check (fast; gates the run)
```python
!python scripts/sanity_check.py
```
Expect `ALL OK`: five model forwards finite, plus the feature-causality
regression test (2 passed).

### CELL 6 — Pilot (one cell, ~2–3 min on GPU)
```python
!bash scripts/run_single_experiment.sh walkforward   # SPY COVID, seed 42, 4 models
```

### CELL 7 — Full suite (checkpointed, resume-safe)
Run the tiers separately so a disconnect never loses completed work — each
step skips cells already present in its output JSON. Total ~2–3 h on a T4.
```python
# a) causal OOD battery (5 seeds) + paired block-bootstrap CIs
!SEEDS=42,142,242 BIG_SEEDS=42,142,242,342,442 bash scripts/run_all.sh core
# b) recalibrating BS-delta control (+ Whalley-Wilmott band, K tuned on train only)
!BIG_SEEDS=42,142,242,342,442 bash scripts/run_all.sh classical
# c) training-regime coverage + the rolling-retrain probe
!SEEDS=42,142,242 bash scripts/run_all.sh coverage
# d) band overlay, adaptive-DRO control, RSE variants
!SEEDS=42,142,242 bash scripts/run_all.sh improved
# e) cross-market transfer US<->India (+ bootstrap)
!SEEDS=42,142,242 bash scripts/run_all.sh transfer
# f) in-distribution 10-seed + TC-inclusive + control row
!bash scripts/run_all.sh indist
# g) Wasserstein-radius sweep + dual-penalty share
!bash scripts/run_all.sh ablation
```
Or everything in one call: `!bash scripts/run_all.sh full`.

### CELL 8 — Check the numbers, then the figures
```python
!python analysis/verify_paper_numbers.py     # recomputes every claim from the JSONs
!python analysis/plot_pub.py                 # writes paper/figures/fig{1,2,3}*.pdf
!python analysis/analyze_band.py results/band/wf_band_results.json | head -40
```

### CELL 9 — Persist results
```python
# (a) back to a git remote — set the slug yourself; use an anonymised mirror
import getpass, os
os.environ["GITHUB_TOKEN"] = getpass.getpass("fine-grained PAT (Contents: read/write): ")
os.environ["RESULTS_REPO_SLUG"] = "<owner>/<repo>"
!bash scripts/push_results.sh        # commits only results/**/*.json to branch results/auto

# (b) and/or to Drive
from google.colab import drive; drive.mount('/content/drive')
!mkdir -p /content/drive/MyDrive/deep-hedging-results
!cp -rv results/* /content/drive/MyDrive/deep-hedging-results/
```
The token is used only to build a one-shot push URL; it is never written to
disk or to the git config. Leave `GIT_AUTHOR_NAME`/`GIT_AUTHOR_EMAIL` unset
if the mirror must stay anonymous.

---

## Runtime budget (Colab T4)

| Tier | Contents | Approx. time |
|---|---|---|
| `core` | OOD battery, 5 seeds × 4 models × 2 markets, + bootstrap | 45–75 min (W-DRO-T dominates) |
| `classical` | BS-$\Delta$ control + band, 5 seeds, no training | < 5 min |
| `coverage` | regime-spanning training + rolling retrain, 3 seeds | 30–50 min |
| `improved` | band sweep, adaptive-DRO, RSE variants, 3 seeds | 25–40 min |
| `transfer` | SPY⇄NIFTY, 3 seeds, 4 models | 25–40 min |
| `indist` | 10-seed Heston (7 models) + TC rerun + control | 40–70 min |
| `ablation` | Wasserstein-radius sweep + penalty share | 20–40 min |

**GPU memory:** under 2 GB (batch 64–256, `d_model` 64). A free **T4 is
sufficient**; Colab Pro only helps by reducing disconnects on the longer tiers.

## Disconnect recovery
Every script writes its JSON after each cell and resumes by skipping keys that
are already present. After a disconnect, re-run CELL 1–2 and re-issue the same
CELL 7 line; it continues where it stopped. Persist early and often (CELL 9).

## Determinism
MPS is not bit-deterministic at a fixed seed (we observe ~15% drift on RSE
crisis cells); CUDA is much tighter. For maximal determinism on CUDA set
`torch.use_deterministic_algorithms(True, warn_only=True)` and
`CUBLAS_WORKSPACE_CONFIG=:4096:8`. Report the cross-seed spread **and** the
block-bootstrap intervals, as the paper does.
