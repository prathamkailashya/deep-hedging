#!/usr/bin/env python3
"""
Simulator-to-real transfer: the deep-hedging protocol as the literature
actually practises it.

Why this experiment exists. Our first OOD battery trained the networks on
~720 stride-1 overlapping windows of calm 2017-2019 real data -- roughly 36
independent months, all at sigma ~ 12-15%. It then asked them to hedge at
sigma ~ 60-80%. A frozen network that never saw crisis volatility is being
asked to extrapolate, so its failure may say more about a starved training
set than about deep hedging. Buehler et al. train on 1e5-1e6 *simulated*
paths whose stochastic-volatility dynamics span calm and crisis regimes.

This script reproduces that setting:
  * train on Heston paths whose volatility regime is SAMPLED PER PATH across
    calm -> crisis (sigma in [15%, 80%]), with the deployment friction, so the
    crisis state is inside the training support;
  * freeze; evaluate on the SAME real OHLCV crisis windows as the OOD battery;
  * compare against the classical BS-delta hedge.

Feature contract. The simulator's native layout is
[S/S0, ttm_norm, log-moneyness, VARIANCE, bs_delta], while the real pipeline
uses [S/S0, log-moneyness, VOL, tau_years, bs_delta]. They are neither in the
same order nor in the same units. We build the simulated features directly in
the *real* layout so a network trained here can be applied to real windows.

Output: wf_sim2real_results.json (schema-compatible with the OOD battery).
"""
from __future__ import annotations
import argparse, json, math, time
from pathlib import Path

import numpy as np
import torch

import walk_forward_backtest as wf
from src.env.heston import HestonModel, HestonParams
from src.models.kozyra_models import HedgingLSTM
from three_stage import ThreeStageTrainer
from rse import RegimeSwitchingEnsemble, RSETrainer
from no_trade_band import apply_no_trade_band

ROOT = Path(__file__).resolve().parents[1]   # repository root
N_STEPS = wf.N_STEPS                 # 30
T_YEARS = N_STEPS / 252.0
DT = T_YEARS / N_STEPS


def simulate_regime_spanning(n_paths: int, seed: int, r: float,
                             vol_lo: float = 0.15, vol_hi: float = 0.80):
    """Heston paths whose volatility regime is sampled per path across
    calm->crisis, so the deployed regime lies INSIDE the training support."""
    rng = np.random.default_rng(seed)
    # one regime per bucket; sigma_long ~ U[vol_lo, vol_hi]
    n_buckets = 8
    vols = np.linspace(vol_lo, vol_hi, n_buckets)
    paths = []
    per = n_paths // n_buckets
    for i, sig in enumerate(vols):
        p = HestonParams(S0=100.0, v0=float(sig ** 2), r=r, kappa=1.0,
                         theta=float(sig ** 2), sigma=0.4, rho=-0.7)
        m = HestonModel(p)
        S, _ = m.simulate(T=T_YEARS, n_steps=N_STEPS, n_paths=per,
                          seed=int(seed * 1000 + i))
        paths.append(np.asarray(S, dtype=np.float32))
    return np.concatenate(paths, axis=0)      # [n_paths, N_STEPS+1]


def features_real_layout(paths: np.ndarray):
    """Build features in the WALK-FORWARD layout from raw price paths:
    [S/S0, log-moneyness, trailing realised vol, tau(years), BS delta].
    Strike = first price of the path (ATM), matching make_windows."""
    from scipy.stats import norm as _norm
    S0 = paths[:, :1]
    strike = paths[:, 0]
    norm_p = paths / S0
    log_mny = np.log(np.maximum(paths[:, :-1], 1e-8) / strike[:, None])
    log_ret = np.diff(np.log(np.maximum(paths, 1e-8)), axis=1)
    rv = np.zeros_like(log_mny)
    for t in range(1, log_mny.shape[1]):
        seg = log_ret[:, max(0, t - 20):t]          # strictly trailing
        rv[:, t] = seg.std(axis=1) * math.sqrt(252)
    rv = np.clip(rv, 0.05, 1.5)
    tau = np.linspace(T_YEARS, 0, N_STEPS)
    tau_b = np.broadcast_to(tau[None, :], log_mny.shape)
    d1 = (log_mny + 0.5 * rv ** 2 * tau_b) / (rv * np.sqrt(np.maximum(tau_b, 1e-8)))
    bs = _norm.cdf(d1)
    feats = np.stack([norm_p[:, :-1], log_mny, rv, tau_b, bs], axis=-1)
    payoff = np.maximum(paths[:, -1] - strike, 0.0)
    return (torch.from_numpy(feats.astype(np.float32)),
            torch.from_numpy(paths.astype(np.float32)),
            torch.from_numpy(payoff.astype(np.float32)))


def make_loader(feats, prices, payoff, bs=256):
    from torch.utils.data import DataLoader, TensorDataset
    ds = TensorDataset(feats, prices, payoff)
    def coll(b):
        f, p, y = zip(*b)
        return {"features": torch.stack(f), "prices": torch.stack(p),
                "stock_paths": torch.stack(p), "payoff": torch.stack(y)}
    return DataLoader(ds, batch_size=bs, shuffle=True, collate_fn=coll)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="42,142,242")
    ap.add_argument("--n-paths", type=int, default=40000)
    ap.add_argument("--regime", choices=["calm", "spanning"], default="spanning",
                    help="calm = train only at sigma~15%% (the starved setting); "
                         "spanning = sigma in [15%%,80%%] (the literature's setting)")
    ap.add_argument("--vol-hi", type=float, default=None,
                    help="override the top of the training volatility support. "
                         "Sweeping this traces the coverage dose-response: how "
                         "deployment risk falls as the training support widens.")
    ap.add_argument("--vol-lo", type=float, default=0.15)
    ap.add_argument("--models", default="LSTM,RSE",
                    help="which architectures to train (LSTM is enough for a sweep)")
    ap.add_argument("--out", default=str(ROOT / "results" / "coverage" / "wf_sim2real_results.json"))
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    want = {m.strip().upper() for m in args.models.split(",") if m.strip()}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    dev = wf.device()
    state = json.loads(out.read_text()) if out.exists() else {}
    print(f"[sim2real] dev={dev} regime={args.regime} paths={args.n_paths} "
          f"vol_hi={args.vol_hi} models={sorted(want)}", flush=True)

    for market, cfg in wf.WINDOWS.items():
        c, r = cfg["c_tc"], cfg["r"]
        key = (f"{market}_{args.regime}" if args.vol_hi is None
               else f"{market}_hi{args.vol_hi:g}")
        if args.vol_hi is not None and args.n_paths != 40000:
            key += f"_n{args.n_paths}"
        state.setdefault(key, {})
        for seed in seeds:
            wf.set_seed(seed)
            lo, hi = (0.15, 0.18) if args.regime == "calm" else (0.15, 0.80)
            if args.vol_hi is not None:
                lo, hi = args.vol_lo, args.vol_hi
            paths = simulate_regime_spanning(args.n_paths, seed, r, lo, hi)
            f, p, y = features_real_layout(paths)
            loader = make_loader(f, p, y)
            print(f"  {market} seed {seed}: {paths.shape[0]} sim paths "
                  f"(vol {lo:.2f}-{hi:.2f}), training...", flush=True)

            models = {}
            if "LSTM" in want:
              t0 = time.time()
              wf.set_seed(seed)
              m = HedgingLSTM(state_dim=5, hidden_size=50, num_layers=2,
                              delta_scale=1.5).to(dev)
              ThreeStageTrainer(m, lr_stage1=1e-3, lr_stage3=1e-4,
                                weight_decay=1e-4, epochs_stage1=30,
                                epochs_stage3=20, patience_stage1=10,
                                patience_stage3=8, grad_clip=5.0,
                                device=dev).train_full(loader, loader)
              models["LSTM_sim"] = m
              print(f"    LSTM trained in {time.time()-t0:.0f}s", flush=True)

            if "RSE" in want:
              t0 = time.time()
              wf.set_seed(seed)
              m2 = RegimeSwitchingEnsemble(input_dim=5, n_regimes=4,
                                           delta_max=1.5).to(dev)
              RSETrainer(m2, device=dev).train(loader, loader, epochs=50)
              models["RSE_sim"] = m2
              print(f"    RSE trained in {time.time()-t0:.0f}s", flush=True)

            # evaluate frozen on the REAL crisis windows
            for tname, (s0, s1) in cfg["tests"].items():
                state[key].setdefault(tname, {})
                closes = wf.fetch_close(cfg["ticker"], s0, s1)
                if len(closes) < N_STEPS + 2:
                    continue
                tl = wf.make_loader(wf.make_windows(closes, stride=1), shuffle=False)
                for name, mdl in models.items():
                    met = wf.evaluate(mdl, tl, c, dev)
                    state[key][tname].setdefault(name, {})[str(seed)] = met
                    out.write_text(json.dumps(state, indent=2))
                    print(f"    {tname}/{name}[{seed}]: CVaR={met['cvar_95']:.3f} "
                          f"turn={met['turnover']:.3f} n={met['n_windows']}", flush=True)
    print("[sim2real] done", flush=True)


if __name__ == "__main__":
    main()
