#!/usr/bin/env python3
"""
E6 (RSE mechanism decomposition + gate analysis) and E7-local (matched-epoch
architecture comparison), using the ORIGINAL training functions and the
ORIGINAL deployment protocol (raw price units, batch 64, calm 2017-19 window).

Per (market, seed) job, trained on the same calm real windows:
  LSTM_orig   wf.train_lstm_on   (30 CVaR + 20 entropic epochs; the baseline)
  LSTM_cvar50 HedgingLSTM, 50 CVaR epochs, no entropic stage
              -> objective control: RSE's experts and gate see CVaR only
  3SCH_50     ThreeStageTrainer 20 + 10 + 20 epochs (matched 50 epochs;
              the original deployment schedule was 20 + 10 + 15 = 45)
  RSE         wf.train_rse_on    (original: 3 experts x 25 CVaR epochs,
              then 25 CVaR epochs of gating; no entropic stage)
and, from the SAME trained RSE with its experts frozen (no retraining):
  RSE_uniform     equal-weight average of the three experts
  RSE_constw      time-invariant mixture with the RSE's own average gate
                  weights on the training set (removes only gate dynamics)
  RSE_lstm / RSE_transformer / RSE_signature   each expert alone
Gate traces (expert weights and regime probabilities) are stored per window
and decision time for every cell, plus the calm training window.

Output: results/raw/rse_decomposition/<market>__<seed>.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "shared_utilities"))

SEEDS = [42, 142, 242, 342, 442]
MARKETS = ["SPY", "NIFTY"]
CELLS = {"SPY": ["covid_2020", "post_covid_2021", "gfc_2008"],
         "NIFTY": ["covid_2020", "gfc_2008"]}


def job(market: str, seed: int, outdir: str) -> str:
    import numpy as np
    import torch
    torch.set_num_threads(1)
    import harness as H
    wf = H.wf
    from three_stage import ThreeStageTrainer
    from src.models.kozyra_models import HedgingLSTM

    f = Path(outdir) / f"{market}__{seed}.json"
    if f.exists():
        return f"skip {f.name}"
    t0 = time.time()
    dev = "cpu"
    cfg = H.MARKETS[market]
    train_d = wf.make_windows(H.cached_close(cfg["ticker"], *H.TRAIN_PERIOD), stride=1)
    times = {}

    def loader():
        return wf.make_loader(train_d)  # batch 64, shuffle (original)

    models = {}
    t = time.time(); models["LSTM_orig"] = wf.train_lstm_on(loader(), dev, seed); times["LSTM_orig"] = time.time() - t
    t = time.time()
    wf.set_seed(seed)
    m = HedgingLSTM(state_dim=5, hidden_size=50, num_layers=2, delta_scale=1.5)
    ThreeStageTrainer(m, lr_stage1=1e-3, lr_stage3=1e-4, weight_decay=1e-4,
                      epochs_stage1=50, epochs_stage3=0, patience_stage1=10,
                      patience_stage3=8, grad_clip=5.0, device=dev).train_full(loader(), loader())
    models["LSTM_cvar50"] = m; times["LSTM_cvar50"] = time.time() - t
    t = time.time()
    wf.set_seed(seed)
    m = HedgingLSTM(state_dim=5, hidden_size=50, num_layers=2, delta_scale=1.5)
    ThreeStageTrainer(m, lr_stage1=1e-3, lr_stage2=5e-4, lr_stage3=1e-4, weight_decay=1e-4,
                      epochs_stage1=20, epochs_stage2=10, epochs_stage3=20,
                      patience_stage1=10, patience_stage3=8, grad_clip=5.0,
                      device=dev).train_full(loader(), loader())
    models["3SCH_50"] = m; times["3SCH_50"] = time.time() - t
    t = time.time(); rse = wf.train_rse_on(loader(), dev, seed); times["RSE"] = time.time() - t
    rse.eval()
    for mm in models.values():
        mm.eval()

    # ---- frozen-expert variants of the same RSE ------------------------
    import torch.nn.functional as F

    def gate(features):
        an = rse.get_regime_analysis(features)          # prices=None, as in wf.evaluate
        return an["model_weights"], an["regime_probs"]

    def experts(features):
        return torch.stack([rse.models[k](features) for k in rse.models], dim=-1)

    full_train = wf.make_loader(train_d, shuffle=False)
    with torch.no_grad():
        W = torch.cat([gate(b["features"])[0] for b in full_train])  # [N,T,3]
    wbar = W.mean(dim=(0, 1))                                          # [3]

    class Wrap(torch.nn.Module):
        def __init__(self, kind):
            super().__init__(); self.kind = kind
            self._p = torch.nn.Parameter(torch.zeros(1), requires_grad=False)

        def forward(self, x):
            E = experts(x)
            if self.kind == "uniform":
                d = E.mean(-1)
            elif self.kind == "constw":
                d = (E * wbar).sum(-1)
            else:
                d = E[..., list(rse.models).index(self.kind)]
            return torch.clamp(d, -rse.delta_max, rse.delta_max)

    models["RSE"] = rse
    models["RSE_uniform"] = Wrap("uniform")
    models["RSE_constw"] = Wrap("constw")
    for k in rse.models:
        models[f"RSE_{k}"] = Wrap(k)

    # consistency check: regime features from normalised spot (evaluation path)
    # equal those from raw prices (training path)
    b0 = next(iter(full_train))
    with torch.no_grad():
        rf_eval = rse.feature_extractor(b0["features"][:, :, 0])
        rf_train = rse.feature_extractor(b0["prices"][:, :-1])
    feat_consistency = float((rf_eval - rf_train).abs().max())

    res = {"market": market, "seed": seed, "train_seconds": {k: round(v, 1) for k, v in times.items()},
           "affinity_softmax": F.softmax(rse.regime_model_affinity, -1).tolist(),
           "expert_order": list(rse.models), "train_mean_weights": wbar.tolist(),
           "regime_feature_eval_vs_train_maxabsdiff": feat_consistency,
           "cells": {}, "gate": {}}

    def gate_trace(d):
        tl = wf.make_loader(d, shuffle=False)
        Ws, Ps, RV = [], [], []
        with torch.no_grad():
            for b in tl:
                w, p = gate(b["features"])
                Ws.append(w); Ps.append(p); RV.append(b["features"][:, :, 2])
        Wt, Pt, RVt = torch.cat(Ws), torch.cat(Ps), torch.cat(RV)
        ent = -(Pt.clamp_min(1e-12) * Pt.clamp_min(1e-12).log()).sum(-1)
        from scipy.stats import spearmanr
        rho = [float(spearmanr(RVt.flatten().numpy(), Wt[..., m].flatten().numpy())[0])
               for m in range(Wt.shape[-1])]
        return {"weights_mean_by_window": Wt.mean(1).numpy().round(4).tolist(),
                "weights_by_window_time": Wt.numpy().round(3).tolist(),
                "regime_probs_mean_by_window": Pt.mean(1).numpy().round(4).tolist(),
                "regime_entropy_mean": float(ent.mean()),
                "rv_feature_by_window_time": RVt.numpy().round(3).tolist(),
                "spearman_weight_vs_trailing_rv": rho,
                "weight_range_across_windows": (Wt.mean(1).max(0).values - Wt.mean(1).min(0).values).tolist()}

    res["gate"]["train_2017_2019"] = gate_trace(train_d)
    for cell in CELLS[market]:
        s, e = H.DEV_CELLS[cell]
        res["cells"][cell] = {}
        for name, mdl in models.items():
            r = H.evaluate(mdl, market, s, e)
            if r is not None:
                res["cells"][cell][name] = r
        closes = H.cached_close(cfg["ticker"], s, e)
        res["gate"][cell] = gate_trace(wf.make_windows(closes, stride=1))
    res["total_seconds"] = round(time.time() - t0, 1)
    tmp = f.with_suffix(".tmp"); tmp.write_text(json.dumps(res)); os.replace(tmp, f)
    return f"done {f.name} {res['total_seconds']}s feat_diff={feat_consistency:.2e}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default=str(HERE.parents[1] / "results" / "raw" / "rse_decomposition"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    jobs = [(mk, sd) for mk in MARKETS for sd in SEEDS if not (out / f"{mk}__{sd}.json").exists()]
    print(f"[rse] {len(jobs)} jobs", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(job, mk, sd, str(out)) for mk, sd in jobs]
        for i, fu in enumerate(as_completed(futs), 1):
            try:
                msg = fu.result()
            except Exception as e:
                import traceback; msg = "FAILED " + traceback.format_exc()[-800:]
            print(f"[{i}/{len(jobs)} {time.time()-t0:.0f}s] {msg}", flush=True)


if __name__ == "__main__":
    main()
