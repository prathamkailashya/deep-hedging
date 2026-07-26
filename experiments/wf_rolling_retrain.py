#!/usr/bin/env python3
"""Rolling-retrain pilot: does retraining at deployment repair the OOD failure?

The paper's protocol trains once on calm 2017-19 and freezes -- the design
isolates distribution shift, but a reviewer will object that "no desk deploys
a frozen hedger". This pilot answers that objection directly, on the paper's
own cells, by refitting the LSTM baseline on a strictly-trailing ~3-year
window ending the day before each deployment cell begins:

  cell         deploy               refit-training window (trailing)
  covid_2020   2020-02-01..04-30    2017-02-01..2020-01-31  (calm; no crisis vol)
  gfc_h1       2007-07-01..08-06-30 2004-07-01..2007-06-30  (calm; no crisis vol)
  gfc_h2       2008-07-01..09-06-30 2005-07-01..2008-06-30  (contains 2007-08 vol)

Hypothesis (the training-support thesis): retraining helps ONLY where the
trailing window has already entered the new regime (gfc_h2), and does NOT
help where the crisis is the first of its kind in the window (covid, gfc_h1)
-- i.e. retraining is coverage acquired with a lag, not a substitute for it.

Arms per cell: LSTM (frozen, calm 2017-19), LSTM_refit (trailing window),
BS (the recalibrating classical control = feature column 4; deterministic,
stored under every seed so the paired bootstrap can pair it window-for-window).

Output: wf_rolling_retrain.json, schema state[market][cell][model][seed],
bootstrappable via:
  python walk_forward_bootstrap.py --results wf_rolling_retrain.json \
      --ref LSTM --models LSTM,LSTM_refit,BS
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]   # repository root
import sys
sys.path.insert(0, str(ROOT))

import walk_forward_backtest as wf  # noqa: E402

OUT = ROOT / "results" / "retraining" / "wf_rolling_retrain.json"
SEEDS = [42, 142, 242]
C_TC = 0.0003  # SPY
CALM_TRAIN = ("2017-01-01", "2019-12-31")

CELLS = {
    "covid_2020": {"deploy": ("2020-02-01", "2020-04-30"),
                   "refit": ("2017-02-01", "2020-01-31")},
    "gfc_h1": {"deploy": ("2007-07-01", "2008-06-30"),
               "refit": ("2004-07-01", "2007-06-30")},
    "gfc_h2": {"deploy": ("2008-07-01", "2009-06-30"),
               "refit": ("2005-07-01", "2008-06-30")},
}


def fetch_close_robust(ticker: str, start: str, end: str) -> np.ndarray:
    """yfinance via wf.fetch_close, falling back to the committed parquet cache."""
    try:
        return wf.fetch_close(ticker, start, end)
    except Exception as e:  # offline: use the jaws cache
        import pandas as pd
        cache = ROOT / "jaws_research" / "outputs" / "cache" / \
            f"{ticker}_2005-01-01_2026-05-02.parquet"
        df = pd.read_parquet(cache)
        df = df.loc[(df.index >= start) & (df.index <= end)]
        closes = df["Close"].to_numpy().flatten()
        print(f"    [fallback] {ticker} {start}..{end}: parquet cache, "
              f"{len(closes)} days (yfinance: {type(e).__name__})", flush=True)
        return closes


class BSFeaturePolicy(nn.Module):
    """The classical control: emit the (trailing-realised-vol) BS delta feature."""

    def __init__(self, delta_idx: int = 4):
        super().__init__()
        self.delta_idx = delta_idx
        self._dummy = nn.Parameter(torch.zeros(1))  # gives the module a device

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return features[..., self.delta_idx]


def train_windows(start: str, end: str):
    closes = fetch_close_robust("SPY", start, end)
    if len(closes) < wf.N_STEPS + 2:
        raise RuntimeError(f"insufficient data {start}..{end} ({len(closes)})")
    data = wf.make_windows(closes, stride=1)
    print(f"    {data['features'].shape[0]} training windows "
          f"({start}..{end}, {len(closes)} closes)", flush=True)
    return data


def main() -> None:
    dev = wf.device()
    print(f"[rolling_retrain] device={dev} seeds={SEEDS} out={OUT.name}",
          flush=True)
    state = json.loads(OUT.read_text()) if OUT.exists() else {}
    state.setdefault("SPY", {})

    # deterministic control + test loaders, once per cell
    test_loaders = {}
    for cell, cfg in CELLS.items():
        closes = fetch_close_robust("SPY", *cfg["deploy"])
        test_loaders[cell] = wf.make_loader(wf.make_windows(closes, stride=1),
                                            shuffle=False)
        state["SPY"].setdefault(cell, {})
        if "BS" not in state["SPY"][cell]:
            m = wf.evaluate(BSFeaturePolicy().to(dev), test_loaders[cell],
                            C_TC, dev)
            state["SPY"][cell]["BS"] = {str(s): m for s in SEEDS}
            OUT.write_text(json.dumps(state, indent=2))
            print(f"  BS control {cell}: CVaR={m['cvar_95']:.3f} "
                  f"turn={m['turnover']:.3f} n={m['n_windows']}", flush=True)

    calm_data = None
    refit_data = {}
    for seed in SEEDS:
        # ---- frozen arm: one calm-trained model per seed, evaluated everywhere
        need_frozen = any(str(seed) not in state["SPY"][c].get("LSTM", {})
                          for c in CELLS)
        if need_frozen:
            if calm_data is None:
                print(f"  calm training window {CALM_TRAIN[0]}..{CALM_TRAIN[1]}",
                      flush=True)
                calm_data = train_windows(*CALM_TRAIN)
            t0 = time.time()
            frozen = wf.train_lstm_on(wf.make_loader(calm_data), dev, seed)
            print(f"  seed {seed}: trained frozen LSTM in {time.time()-t0:.0f}s",
                  flush=True)
            for cell in CELLS:
                node = state["SPY"][cell].setdefault("LSTM", {})
                if str(seed) in node:
                    continue
                m = wf.evaluate(frozen, test_loaders[cell], C_TC, dev)
                node[str(seed)] = m
                OUT.write_text(json.dumps(state, indent=2))
                print(f"    LSTM[{seed}] {cell}: CVaR={m['cvar_95']:.3f} "
                      f"n={m['n_windows']}", flush=True)

        # ---- refit arm: one model per (cell, seed) on the trailing window
        for cell, cfg in CELLS.items():
            node = state["SPY"][cell].setdefault("LSTM_refit", {})
            if str(seed) in node:
                continue
            if cell not in refit_data:
                print(f"  refit training window for {cell}: "
                      f"{cfg['refit'][0]}..{cfg['refit'][1]}", flush=True)
                refit_data[cell] = train_windows(*cfg["refit"])
            t0 = time.time()
            model = wf.train_lstm_on(wf.make_loader(refit_data[cell]), dev, seed)
            m = wf.evaluate(model, test_loaders[cell], C_TC, dev)
            node[str(seed)] = m
            OUT.write_text(json.dumps(state, indent=2))
            print(f"    LSTM_refit[{seed}] {cell}: CVaR={m['cvar_95']:.3f} "
                  f"(trained {time.time()-t0:.0f}s)", flush=True)

    print("[rolling_retrain] done", flush=True)


if __name__ == "__main__":
    main()
