#!/usr/bin/env python3
"""
E9b -- a correctly scaled first-order Wasserstein penalty (registered in
experiment_registry.csv before running).

Audit finding: the original penalty (src/hedgers/w_dro_t.py; archive ablation)
is eps * mean_{i,t} || d rho_batch / d x_{i,t} ||, i.e. per-sample gradients of a
BATCH-level risk (scaled by ~1/B) normed per time step and averaged over time;
measured ratio to the per-sample, full-path term ~ 1/(B sqrt(T)) ~ 0.003
(results/processed/dro_penalty_scale.json). The eps-sweep in [0, 0.2] therefore
probed effective radii ~ 1e-4.

Here, for a risk functional rho with dual weights Z (CVaR, entropic), the first-
order Wasserstein-1 expansion with Euclidean ground cost on the feature path is
    rho_eps ~ rho + eps * E[ Z || grad_x L ||_2 ],
and since d rho_batch / d x_i = Z_i / B * grad_x L_i, the correct penalty is
    eps * sum_i || d rho_batch / d x_i ||_F        (Frobenius over time x feature).
Applied in the entropic stage only (as in the original design), LSTM baseline,
matched trainer (U = 3000, batch 64, normalised units), calm real window.
eps in {0, 0.02, 0.1} (feature units; features are scale-free), SPY and NIFTY,
seeds 42, 142, 242. Penalty share (penalty / risk term) is logged.
"""
from __future__ import annotations
import json, os, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "shared_utilities"))
OUT = HERE.parents[1] / "results" / "raw" / "dro_corrected"
CELLS = {"SPY": ["covid_2020", "post_covid_2021", "gfc_2008"], "NIFTY": ["covid_2020", "gfc_2008"]}


def job(market, seed, eps):
    import numpy as np, torch
    torch.set_num_threads(1)
    import harness as H
    f = OUT / f"eps{eps:g}__{market}__{seed}.json"
    if f.exists():
        return f"skip {f.name}"
    t0 = time.time()
    cfg = H.MARKETS[market]
    paths = H.normalise_paths(H.real_window_paths(H.cached_close(cfg["ticker"], *H.TRAIN_PERIOD), 1))
    X, P, Y = H.s2r.features_real_layout(paths)
    n = X.shape[0]
    H.set_seed(seed)
    g = torch.Generator().manual_seed(seed + 7)
    model = H.HedgingLSTM(state_dim=5, hidden_size=50, num_layers=2, delta_scale=1.5)
    cvar, ent = H.CVaRLoss(0.95), H.EntropicLoss(1.0)
    shares = []
    U1, U3 = int(os.environ.get('E9B_U1', 1800)), int(os.environ.get('E9B_U3', 1200))
    for stage, (u, lr) in enumerate([(U1, 1e-3), (U3, 1e-4)], start=1):
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
        model.train()
        for it in range(u):
            idx = torch.randint(0, n, (64,), generator=g)
            x = X[idx].clone().requires_grad_(stage == 2 and eps > 0)
            d = model(x)
            pnl = H._pnl(d, P[idx], Y[idx], 0.001)
            if stage == 1:
                loss = cvar(pnl)
            else:
                rho = ent(pnl)
                dch = torch.zeros_like(d); dch[:, 0] = d[:, 0].abs(); dch[:, 1:] = (d[:, 1:] - d[:, :-1]).abs()
                loss = rho + 1e-3 * dch.sum(1).mean()
                if eps > 0:
                    gx = torch.autograd.grad(rho, x, create_graph=True)[0]
                    pen = eps * gx.flatten(1).norm(dim=1).sum()
                    loss = loss + pen
                    if it % 100 == 0:
                        shares.append(float(pen.detach() / rho.detach().abs().clamp_min(1e-8)))
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
    model.eval()
    res = {"market": market, "seed": seed, "eps": eps, "penalty_share_samples": shares,
           "penalty_share_mean": float(np.mean(shares)) if shares else 0.0,
           "train_seconds": round(time.time() - t0, 1), "cells": {}}
    for c in CELLS[market]:
        m = H.evaluate(model, market, *H.DEV_CELLS[c])
        if m is not None:
            res["cells"][c] = m
    tmp = f.with_suffix(".tmp"); tmp.write_text(json.dumps(res)); os.replace(tmp, f)
    return f"done {f.name} {res['train_seconds']}s share={res['penalty_share_mean']:.3f}"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    import harness as H
    for mk in CELLS:
        H.cached_close(H.MARKETS[mk]["ticker"], *H.TRAIN_PERIOD)
    jobs = [(mk, sd, e) for e in [0.0, 0.02, 0.1] for mk in CELLS for sd in [42, 142, 242]
            if not (OUT / f"eps{e:g}__{mk}__{sd}.json").exists()]
    w = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    print(f"[E9b] {len(jobs)} jobs", flush=True)
    with ProcessPoolExecutor(max_workers=w) as ex:
        for fu in as_completed([ex.submit(job, *j) for j in jobs]):
            try:
                print(fu.result(), flush=True)
            except Exception as e:
                print("FAILED", type(e).__name__, e, flush=True)


if __name__ == "__main__":
    main()
