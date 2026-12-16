#!/usr/bin/env python3
"""
E10 (second architecture) and E11 (second payoff) -- the key training-measure
arms re-run under the matched procedure (registered before running).

E10: Buehler et al. (2019)-style semi-recurrent feedforward hedger: at each
     step an MLP maps (I_k, delta_{k-1}) to delta_k (6 -> 64 -> 64 -> 1, ReLU,
     1.5 tanh). ATM 30-day call, as in E1/E2.
E11: the LSTM baseline on a 30-day 95% out-of-the-money PUT (strike 0.95 S0;
     put BS-delta feature Phi(d1) - 1; original wf_generality window builders).
Arms (both): real stride-1 windows (n=722), i.i.d. bootstrap n=722, Heston
[0.15,0.30] n in {24, 722, 40000}, Heston [0.15,1.10] n=40000.
Matched optimisation identical to harness.train_lstm_matched (U=3000: 1800 CVaR
+ 1200 entropic+turnover; batch 64 with replacement; normalised S0=100;
10 bp training friction). Seeds 42, 142, 242. Dev cells, original evaluation.

Output: results/raw/generality_matched/<exp>__<arm>__<market>__<seed>.json
"""
from __future__ import annotations
import json, os, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "shared_utilities"))
OUT = HERE.parents[1] / "results" / "raw" / "generality_matched"
CELLS = {"SPY": ["covid_2020", "post_covid_2021", "gfc_2008"], "NIFTY": ["covid_2020", "gfc_2008"]}
ARMS_E15 = {f"H{h:.2f}_n40000": dict(src="heston", hi=h, n=40000) for h in [0.45, 0.60, 0.80]}
ARMS = {"R1norm_n722": dict(src="real"), "B1_n722": dict(src="boot", n=722),
        "H0.30_n24": dict(src="heston", hi=0.30, n=24), "H0.30_n722": dict(src="heston", hi=0.30, n=722),
        "H0.30_n40000": dict(src="heston", hi=0.30, n=40000), "H1.10_n40000": dict(src="heston", hi=1.10, n=40000)}


def make_mlp():
    import torch, torch.nn as nn

    class SemiRecurrentMLP(nn.Module):
        def __init__(self, d=5, h=64, dmax=1.5):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(d + 1, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 1))
            self.dmax = dmax

        def forward(self, x):
            B, T, _ = x.shape
            prev = torch.zeros(B, 1, device=x.device); out = []
            for t in range(T):
                prev = self.dmax * torch.tanh(self.net(torch.cat([x[:, t], prev], -1)))
                out.append(prev)
            return torch.cat(out, 1)
    return SemiRecurrentMLP()


def job(exp, arm, market, seed):
    import numpy as np, torch
    torch.set_num_threads(1)
    import harness as H
    import wf_generality as G
    f = OUT / f"{exp}__{arm}__{market}__{seed}.json"
    if f.exists():
        return f"skip {f.name}"
    t0 = time.time()
    spec = {**ARMS, **ARMS_E15}[arm]; cfg = H.MARKETS[market]
    closes = H.cached_close(cfg["ticker"], *H.TRAIN_PERIOD)
    if spec["src"] == "real":
        paths = H.real_window_paths(closes, 1)
    elif spec["src"] == "boot":
        paths = H.bootstrap_paths(closes, spec["n"], 1, seed)
    else:
        paths = H.heston_paths(spec["n"], seed, cfg["r"], 0.15, spec["hi"])
    paths = H.normalise_paths(paths)
    if exp in ("E11", "E15"):
        d = G.paths_to_windows(paths, "put", 0.95, 30); X, P, Y = d["features"], d["prices"], d["payoff"]
    else:
        X, P, Y = H.s2r.features_real_layout(paths)
    H.set_seed(seed)
    g = torch.Generator().manual_seed(seed + 7)
    model = make_mlp() if exp == "E10" else H.HedgingLSTM(state_dim=5, hidden_size=50, num_layers=2, delta_scale=1.5)
    cvar, ent = H.CVaRLoss(0.95), H.EntropicLoss(1.0)
    n = X.shape[0]
    for stage, (u, lr) in enumerate([(1800, 1e-3), (1200, 1e-4)], start=1):
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4); model.train()
        for _ in range(u):
            idx = torch.randint(0, n, (64,), generator=g)
            dl = model(X[idx]); pnl = H._pnl(dl, P[idx], Y[idx], 0.001)
            if stage == 1:
                loss = cvar(pnl)
            else:
                dch = torch.zeros_like(dl); dch[:, 0] = dl[:, 0].abs(); dch[:, 1:] = (dl[:, 1:] - dl[:, :-1]).abs()
                loss = ent(pnl) + 1e-3 * dch.sum(1).mean()
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
    model.eval()
    res = {"exp": exp, "arm": arm, "market": market, "seed": seed, "train_seconds": round(time.time() - t0, 1), "cells": {}}
    for c in CELLS[market]:
        s, e = H.DEV_CELLS[c]
        cl = H.cached_close(cfg["ticker"], s, e)
        if exp in ("E11", "E15"):
            dd = G.make_windows(cl, "put", 0.95, 30)
            res["cells"][c] = H.wf.evaluate(model, H.wf.make_loader(dd, shuffle=False), cfg["c_tc"], "cpu")
            res["cells"][c]["bs_control"] = G.bs_control(dd, cfg["c_tc"], "put")["cvar_95"]
        else:
            res["cells"][c] = H.evaluate(model, market, s, e)
            res["cells"][c]["bs_control"] = H.evaluate(H.BSDelta(), market, s, e)["cvar_95"]
    tmp = f.with_suffix(".tmp"); tmp.write_text(json.dumps(res)); os.replace(tmp, f)
    return f"done {f.name} {res['train_seconds']}s"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(e, a, mk, sd) for e in ["E10", "E11"] for a in ARMS for mk in CELLS for sd in [42, 142, 242]
            if not (OUT / f"{e}__{a}__{mk}__{sd}.json").exists()]
    jobs += [("E15", a, mk, sd) for a in ARMS_E15 for mk in CELLS for sd in [42, 142, 242]
             if not (OUT / f"E15__{a}__{mk}__{sd}.json").exists()]
    w = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    print(f"[E10/E11] {len(jobs)} jobs", flush=True)
    with ProcessPoolExecutor(max_workers=w) as ex:
        for fu in as_completed([ex.submit(job, *j) for j in jobs]):
            try:
                print(fu.result(), flush=True)
            except Exception as e:
                import traceback; print("FAILED", traceback.format_exc()[-600:], flush=True)


if __name__ == "__main__":
    main()
