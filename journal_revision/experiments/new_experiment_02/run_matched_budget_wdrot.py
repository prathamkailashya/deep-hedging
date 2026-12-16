#!/usr/bin/env python3
"""
E7 (GPU part) -- W-DRO-T at a matched 50-epoch budget, paired with a fresh
LSTM baseline on the same backend.

Original deployment schedule: W-DRO-T 80 epochs = 50 CVaR + 30 (entropic +
Wasserstein gradient penalty, epsilon annealed 0 -> 0.1, lr x 0.1).
NOTE: calling WDROTrainer.train(epochs=50) would give 50 CVaR epochs and ZERO
DRO epochs (phase2 = epochs - 50), silently removing the penalty. The matched
arm therefore calls the phases directly with the LSTM baseline's split:
30 CVaR epochs + 20 (entropic + DRO) epochs.

Arms per (market, seed):  LSTM_orig (wf.train_lstm_on), WDROT_80 (original),
WDROT_50 (30 + 20, matched).  Evaluated frozen on the development cells.

Runs on CUDA if available (Colab), else CPU (slow: double backward through
attention). Output: results/raw/matched_budget/<market>__<seed>.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "shared_utilities"))


def main():
    import torch
    import harness as H
    wf = H.wf
    from w_dro_t import WDROTransformerHedger, WDROTrainer
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="42,142,242,342,442")
    ap.add_argument("--markets", default="SPY,NIFTY")
    ap.add_argument("--out", default=str(HERE.parents[1] / "results" / "raw" / "matched_budget"))
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cells = {"SPY": ["covid_2020", "post_covid_2021", "gfc_2008"], "NIFTY": ["covid_2020", "gfc_2008"]}
    print(f"[E7] device={dev}", flush=True)
    for mk in a.markets.split(","):
        cfg = H.MARKETS[mk]
        train_d = wf.make_windows(H.cached_close(cfg["ticker"], *H.TRAIN_PERIOD), stride=1)
        for sd in [int(s) for s in a.seeds.split(",")]:
            f = out / f"{mk}__{sd}.json"
            if f.exists():
                print("skip", f.name); continue
            t0 = time.time()
            models, times = {}, {}
            t = time.time(); models["LSTM_orig"] = wf.train_lstm_on(wf.make_loader(train_d), dev, sd); times["LSTM_orig"] = time.time() - t
            t = time.time(); models["WDROT_80"] = wf.train_wdrot_on(wf.make_loader(train_d), dev, sd); times["WDROT_80"] = time.time() - t
            t = time.time()
            wf.set_seed(sd)
            m = WDROTransformerHedger(input_dim=5, d_model=64, n_heads=4, n_layers=3, epsilon=0.1, delta_max=1.5)
            tr = WDROTrainer(m, lr=1e-3, weight_decay=1e-4, device=dev)
            tr.train_phase1(wf.make_loader(train_d), epochs=30)
            for g in tr.optimizer.param_groups:
                g["lr"] = g["lr"] * 0.1
            tr.train_phase2(wf.make_loader(train_d), epochs=20, epsilon_start=0.0, epsilon_end=0.1)
            models["WDROT_50"] = m; times["WDROT_50"] = time.time() - t
            res = {"market": mk, "seed": sd, "device": dev, "train_seconds": times, "cells": {}}
            for c in cells[mk]:
                s, e = H.DEV_CELLS[c]
                res["cells"][c] = {}
                for name, mdl in models.items():
                    mdl.eval()
                    r = H.evaluate(mdl, mk, s, e, device=dev)
                    if r is not None:
                        res["cells"][c][name] = r
            tmp = f.with_suffix(".tmp"); tmp.write_text(json.dumps(res)); os.replace(tmp, f)
            print(f"done {f.name} {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
