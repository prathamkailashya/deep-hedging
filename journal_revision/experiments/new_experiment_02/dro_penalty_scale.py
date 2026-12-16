#!/usr/bin/env python3
"""
A3 (audit diagnostic, registered in methodology_audit.md) -- scale of the implemented
Wasserstein gradient penalty relative to the Blanchet-Murthy first-order term.

Implemented (src/hedgers/w_dro_t.py and archive/jaws_research/train/trainer.py):
    pen_impl = mean_{i,t} || d rho_batch / d x_{i,t} ||_2          (rho_batch = batch-level risk)
First-order Wasserstein-DRO term for an expectation loss E[l(theta;X)] with a
Euclidean ground cost on the whole feature path:
    pen_BM   = mean_i || d l(theta; X_i) / d x_i ||_2              (per-sample, full path)
For the entropic stage we use l_i = -X_i (the loss inside the risk measure) and,
separately, the softmax-weighted form. Ratio pen_impl / pen_BM, batch sizes 64/128.
"""
import sys, json
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared_utilities"))
import harness as H
torch.set_num_threads(1)
cfg = H.MARKETS["SPY"]
paths = H.real_window_paths(H.cached_close(cfg["ticker"], *H.TRAIN_PERIOD), 1)
out = {}
for trained in [False, True]:
    model = (H.train_lstm_matched(paths, 42, u1=600, u3=400, normalise=False) if trained
             else H.HedgingLSTM(state_dim=5, hidden_size=50, num_layers=2, delta_scale=1.5))
    model.eval()
    f, p, y = H.s2r.features_real_layout(paths.astype(np.float32))
    for B in [64, 128]:
        g = torch.Generator().manual_seed(0)
        ratios = []
        for _ in range(20):
            idx = torch.randint(0, len(f), (B,), generator=g)
            x = f[idx].clone().requires_grad_(True)
            pnl = H._pnl(model(x), p[idx], y[idx], 0.001)
            rho = torch.logsumexp(-pnl, 0) - np.log(B)           # entropic, lambda=1
            gx = torch.autograd.grad(rho, x, retain_graph=True)[0]
            pen_impl = gx.norm(dim=-1).mean()
            gi = torch.autograd.grad((-pnl).sum(), x)[0]          # per-sample d(-X_i)/dx_i
            pen_bm = gi.flatten(1).norm(dim=1).mean()
            ratios.append(float(pen_impl / pen_bm))
        out[f"{'trained' if trained else 'init'}_B{B}"] = {"ratio_mean": float(np.mean(ratios)),
                                                           "ratio_sd": float(np.std(ratios)),
                                                           "one_over_B_sqrtT": 1 / (B * np.sqrt(30))}
dst = H.REV / "results" / "processed" / "dro_penalty_scale.json"
dst.write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
