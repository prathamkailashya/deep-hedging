"""
Controlled training / evaluation harness for the journal revision.

Why this exists
---------------
The original study (deep_hedging_new/) compares training measures whose
training runs differ in more than the measure itself:

  * batch size        real windows: 64      simulator / bootstrap: 256
  * gradient updates  real stride-1: ~600   stride-30: ~50   sim 40k: ~7,850
                      sim n=750: ~150 (fixed epochs => updates scale with n)
  * price scale       real windows: raw index units (SPY ~250, NIFTY ~10,000)
                      simulator / bootstrap: S0 = 100
    The loss is NOT scale-free: entropic risk with lambda = 1 and gradient
    clipping at norm 5 act on raw P&L units.

This harness removes those confounds. Every arm is trained by the SAME
procedure; the ONLY thing that differs between arms is the empirical
training measure (the set of training price paths):

  * minibatches of fixed size B are drawn uniformly WITH replacement from the
    n training paths, so B and the number of updates U are identical for every
    n (including n < B);
  * the two-stage recipe of the original LSTM baseline is kept verbatim
    (CVaR_0.95 at lr 1e-3, then entropic(lambda=1) + 1e-3 * turnover penalty at
    lr 1e-4; Adam, weight decay 1e-4, grad-clip 5; training friction 10 bps,
    exactly as in ThreeStageTrainer._compute_pnl), but with a fixed number of
    updates per stage and no checkpoint restoring (the original restored the
    best stage-1 state by TRAINING loss, which is not a validation criterion);
  * optionally (normalise=True) every training path is rescaled to S0 = 100,
    which makes the P&L units identical across sources. Payoff, hedging gains
    and proportional costs are homogeneous of degree one in the price path, so
    this is a pure change of units per path.

Evaluation is the ORIGINAL code path, unmodified: walk_forward_backtest
.make_windows + .evaluate on stride-1 real windows in raw units, TC-inclusive.

The original repository is imported, never modified.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch

THESIS = Path(__file__).resolve().parents[3]
REV = THESIS / "journal_revision"
# Original research code: (1) $DH_ORIG if set; (2) the local layout
# Thesis/deep_hedging_new next to journal_revision; (3) the GitHub layout, in
# which journal_revision/ lives inside the deep-hedging repository itself.
if os.environ.get("DH_ORIG"):
    ORIG = Path(os.environ["DH_ORIG"]).resolve()
elif (THESIS / "deep_hedging_new" / "experiments" / "walk_forward_backtest.py").exists():
    ORIG = THESIS / "deep_hedging_new"
else:
    ORIG = THESIS
if not (ORIG / "experiments" / "walk_forward_backtest.py").exists():
    raise ImportError(f"original research code not found under {ORIG}; set DH_ORIG")
for _p in [ORIG / "experiments", ORIG / "src" / "hedgers", ORIG / "src", ORIG]:
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import walk_forward_backtest as wf            # noqa: E402  (original, unmodified)
import wf_sim2real as s2r                     # noqa: E402
from wf_mechanism import block_bootstrap_paths  # noqa: E402
from src.env.heston import HestonModel, HestonParams  # noqa: E402
from src.models.kozyra_models import HedgingLSTM      # noqa: E402
from src.train.losses import CVaRLoss, EntropicLoss    # noqa: E402

DATA_DIR = REV / "data" / "raw"
DATA_MANIFEST = REV / "data" / "data_manifest.json"
N_STEPS = wf.N_STEPS
T_YEARS = N_STEPS / 252.0

# --------------------------------------------------------------------------
# Markets. SPY / NIFTY settings are copied from the original WINDOWS dict.
# Held-out markets use 5 bps (the original DAX setting) and a nominal rate;
# the rate enters only the simulator drift (features use r = 0 in d1).
# --------------------------------------------------------------------------
MARKETS = {
    "SPY":   {"ticker": "SPY",    "c_tc": 0.0003, "r": 0.05},
    "NIFTY": {"ticker": "^NSEI",  "c_tc": 0.0018, "r": 0.065},
    "DAX":   {"ticker": "^GDAXI", "c_tc": 0.0005, "r": 0.02},
    "FTSE":  {"ticker": "^FTSE",  "c_tc": 0.0005, "r": 0.02},
    "N225":  {"ticker": "^N225",  "c_tc": 0.0005, "r": 0.005},
    "HSI":   {"ticker": "^HSI",   "c_tc": 0.0005, "r": 0.02},
}
TRAIN_PERIOD = ("2017-01-01", "2019-12-31")
DEV_CELLS = {   # the original paper's cells (used for any selection)
    "covid_2020": ("2020-02-01", "2020-04-30"),
    "post_covid_2021": ("2021-01-01", "2021-12-31"),
    "gfc_2008": ("2007-07-01", "2009-06-30"),
}


# --------------------------------------------------------------------------
# Data: cached, hashed snapshots (adjusted closes drift as dividends accrue)
# --------------------------------------------------------------------------
def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cached_close(ticker: str, start: str, end: str) -> np.ndarray:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    safe = ticker.replace("^", "IDX_")
    f = DATA_DIR / f"{safe}_{start}_{end}.csv"
    if not f.exists():
        import yfinance as yf
        df = None
        for attempt in range(4):          # yfinance rate-limits bursts of requests
            df = yf.download(ticker, start=start, end=end, progress=False,
                             auto_adjust=True)
            if not df.empty and "Close" in df.columns:
                break
            time.sleep(10 * (attempt + 1))
        if df is None or df.empty or "Close" not in df.columns:
            raise RuntimeError(f"empty yfinance frame for {ticker} {start}--{end}")
        close = df["Close"]
        if hasattr(close, "columns"):
            close = close.iloc[:, 0]
        close = close.dropna()
        close.to_csv(f, header=["close"])
        man = json.loads(DATA_MANIFEST.read_text()) if DATA_MANIFEST.exists() else {}
        man[f.name] = {"ticker": ticker, "start": start, "end": end,
                       "n": int(len(close)), "sha256": _sha(f),
                       "first": str(close.index[0].date()),
                       "last": str(close.index[-1].date()),
                       "downloaded": time.strftime("%Y-%m-%d"),
                       "source": "yfinance auto_adjust=True"}
        DATA_MANIFEST.write_text(json.dumps(man, indent=1))
    import pandas as pd
    s = pd.read_csv(f, index_col=0)["close"].to_numpy(dtype=np.float64)
    return s


# Route every original data access through the cache as well.
wf.fetch_close = cached_close


# --------------------------------------------------------------------------
# Training measures (sets of price paths, shape [n, N_STEPS + 1])
# --------------------------------------------------------------------------
def real_window_paths(closes: np.ndarray, stride: int = 1) -> np.ndarray:
    starts = list(range(0, len(closes) - N_STEPS - 1, stride))  # == wf.make_windows
    return np.stack([closes[i:i + N_STEPS + 1] for i in starts]).astype(np.float32)


def heston_paths(n_paths: int, seed: int, r: float, vol_lo: float, vol_hi: float,
                 kappa: float = 1.0, xi: float = 0.4, rho: float = -0.7,
                 theta_mode: str = "equal", n_buckets: int = 8) -> np.ndarray:
    """Mirror of wf_sim2real.simulate_regime_spanning with explicit parameters.

    sigma takes n_buckets equally spaced values in [vol_lo, vol_hi] (a discrete
    uniform, NOT a continuous U[vol_lo, vol_hi]); for each, v0 = sigma^2 and
    theta = sigma^2 (theta_mode='equal', the original) or theta = 0.04
    (theta_mode='fixed'). kappa, xi (vol-of-vol), rho as given. Euler scheme
    with full truncation (src/env/heston.py), 30 steps over 30/252 years.
    With the defaults this reproduces the original function bit-for-bit.
    """
    vols = np.linspace(vol_lo, vol_hi, n_buckets)
    per = max(1, n_paths // n_buckets)
    out = []
    import warnings
    for i, sig in enumerate(vols):
        th = float(sig ** 2) if theta_mode == "equal" else 0.04
        p = HestonParams(S0=100.0, v0=float(sig ** 2), r=r, kappa=kappa,
                         theta=th, sigma=xi, rho=rho)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = HestonModel(p)
        S, _ = m.simulate(T=T_YEARS, n_steps=N_STEPS, n_paths=per,
                          seed=int(seed * 1000 + i))
        out.append(np.asarray(S, dtype=np.float32))
    paths = np.concatenate(out, axis=0)
    if paths.shape[0] > n_paths:      # n_paths < n_buckets
        paths = paths[np.random.default_rng(seed).permutation(len(paths))[:n_paths]]
    return paths


def bootstrap_paths(closes: np.ndarray, n_paths: int, block: int, seed: int) -> np.ndarray:
    return block_bootstrap_paths(closes, n_paths, block, seed)


def normalise_paths(paths: np.ndarray) -> np.ndarray:
    return (paths / paths[:, :1] * 100.0).astype(np.float32)


# --------------------------------------------------------------------------
# Matched-update trainer (original LSTM recipe, fixed budget)
# --------------------------------------------------------------------------
def set_seed(s: int) -> None:
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


def _pnl(deltas, prices, payoff, tc=0.001):
    """Identical to ThreeStageTrainer._compute_pnl (training friction 10 bps)."""
    dS = prices[:, 1:] - prices[:, :-1]
    gains = (deltas * dS).sum(dim=1)
    dch = torch.zeros_like(deltas)
    dch[:, 0] = deltas[:, 0]
    dch[:, 1:] = deltas[:, 1:] - deltas[:, :-1]
    cost = (dch.abs() * prices[:, :-1] * tc).sum(dim=1)
    return -payoff + gains - cost


def train_lstm_matched(paths: np.ndarray, seed: int, u1: int = 1800, u3: int = 1200,
                       batch: int = 64, normalise: bool = True,
                       tc_train: float = 0.001, device: str = "cpu",
                       return_history: bool = False):
    """Train the baseline LSTM on an arbitrary set of price paths.

    Stage 1: u1 Adam updates of minibatch CVaR_0.95 (lr 1e-3).
    Stage 3: u3 Adam updates of entropic(lambda=1) + 1e-3 * sum|d delta| (lr 1e-4).
    Weight decay 1e-4, grad-norm clip 5. Minibatches: `batch` indices drawn
    uniformly with replacement from the n paths (torch generator seeded).
    """
    P = normalise_paths(paths) if normalise else paths.astype(np.float32)
    f, p, y = s2r.features_real_layout(P)
    f, p, y = f.to(device), p.to(device), y.to(device)
    n = f.shape[0]
    set_seed(seed)
    g = torch.Generator().manual_seed(seed + 7)
    model = HedgingLSTM(state_dim=5, hidden_size=50, num_layers=2,
                        delta_scale=1.5).to(device)
    cvar, ent = CVaRLoss(0.95), EntropicLoss(1.0)
    hist = {"stage1": [], "stage3": []}

    def run(u, lr, stage):
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
        model.train()
        for it in range(u):
            idx = torch.randint(0, n, (batch,), generator=g).to(device)
            d = model(f[idx])
            pnl = _pnl(d, p[idx], y[idx], tc_train)
            if stage == 1:
                loss = cvar(pnl)
            else:
                dch = torch.zeros_like(d)
                dch[:, 0] = d[:, 0].abs()
                dch[:, 1:] = (d[:, 1:] - d[:, :-1]).abs()
                loss = ent(pnl) + 1e-3 * dch.sum(dim=1).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            if return_history and (it % 100 == 0 or it == u - 1):
                hist[f"stage{stage}"].append((it, float(loss.item())))

    run(u1, 1e-3, 1)
    run(u3, 1e-4, 3)
    model.eval()
    return (model, hist) if return_history else model


# --------------------------------------------------------------------------
# Evaluation on real cells (original code path)
# --------------------------------------------------------------------------
_TEST_CACHE: Dict = {}


def test_loader(market: str, start: str, end: str):
    key = (market, start, end)
    if key not in _TEST_CACHE:
        closes = cached_close(MARKETS[market]["ticker"], start, end)
        if len(closes) < N_STEPS + 2:
            _TEST_CACHE[key] = None
        else:
            _TEST_CACHE[key] = wf.make_loader(wf.make_windows(closes, stride=1),
                                              shuffle=False)
    return _TEST_CACHE[key]


class BSDelta(torch.nn.Module):
    """Classical control: Phi(d1) on the trailing-RV feature (feature index 4)."""
    def __init__(self):
        super().__init__()
        self._p = torch.nn.Parameter(torch.zeros(1), requires_grad=False)

    def forward(self, x):
        return x[..., 4]


def evaluate(model, market: str, start: str, end: str, device: str = "cpu") -> Optional[dict]:
    tl = test_loader(market, start, end)
    if tl is None:
        return None
    model = model.to(device)
    return wf.evaluate(model, tl, MARKETS[market]["c_tc"], device)


def cvar95(pnl) -> float:
    x = np.asarray(pnl, dtype=np.float64)
    return float(-x[x <= np.percentile(x, 5)].mean())


# --------------------------------------------------------------------------
# Resume-safe JSON store
# --------------------------------------------------------------------------
class Store:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.state = json.loads(self.path.read_text()) if self.path.exists() else {}

    def has(self, *keys) -> bool:
        d = self.state
        for k in keys:
            if k not in d:
                return False
            d = d[k]
        return True

    def put(self, value, *keys):
        d = self.state
        for k in keys[:-1]:
            d = d.setdefault(k, {})
        d[keys[-1]] = value

    def save(self):
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state))
        os.replace(tmp, self.path)
