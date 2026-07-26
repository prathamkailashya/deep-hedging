#!/usr/bin/env python3
"""Does "more samples, not more realism" hold beyond the paper's one setting?

The mechanism result is a claim about the *training measure*, so it should not
depend on which option is being hedged, on the maturity, or on the market. It
should also survive adding jumps to the best measure -- and our law predicts
that adding them makes deployment WORSE, since jumps are one more step toward
realism and heterogeneity.

This script re-runs the three informative training measures under new settings
and holds everything else fixed:

  real_stride1     the calm real window (the measure that fails)
  heston_narrow    sigma ~ U[0.15,0.20], 40k paths (the measure that wins)
  heston_jump      the same, plus compound-Poisson jumps (Merton overlay)
  boot_b10         40k block-bootstrap paths, B=10 (the most realistic measure)
  BS               the recalibrating Black-Scholes control

Settings (``--setting``):
  base    30-day ATM call     -- reproduces the main protocol, as a control
  put60   60-day ATM put      -- different payoff AND maturity (long cells only:
                              a 3-month acute cell cannot hold 60-day windows)
  otm     30-day 95% OTM put  -- where a desk's tail risk actually sits

PRE-REGISTERED PREDICTIONS (written before running):
  1. In every setting, heston_narrow < real_stride1 and boot_b10 > real_stride1
     in deployment CVaR_95, i.e. the ordering of measures is preserved.
  2. heston_jump > heston_narrow: adding jumps to the winning measure costs
     tail risk, because it adds heterogeneity to the CVaR tail.
  3. If instead the ordering flips with payoff or maturity, the claim is
     specific to the 30-day ATM call and must be scoped to it.

Usage:
    python experiments/wf_generality.py --setting put60
    python experiments/wf_generality.py --setting base --markets DAX
Output: results/generality/wf_generality.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import norm as _norm

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "src", ROOT / "src" / "hedgers", ROOT / "experiments"):
    sys.path.insert(0, str(_p))

import walk_forward_backtest as wf                      # noqa: E402
import wf_sim2real as s2r                               # noqa: E402
from wf_mechanism import block_bootstrap_paths, train_lstm   # noqa: E402

OUT = ROOT / "results" / "generality" / "wf_generality.json"

SETTINGS = {                       # name: (option type, moneyness, n_steps)
    "base":  ("call", 1.00, 30),
    "put60": ("put",  1.00, 60),
    "otm":   ("put",  0.95, 30),
}

# A third market, pulled from the same yfinance feed. The friction sits between
# the US and Indian levels: DAX index futures/ETFs are liquid but carry wider
# spreads and higher exchange fees than SPY.
EXTRA_MARKETS = {
    "DAX": {"ticker": "^GDAXI", "c_tc": 0.0005, "r": 0.02,
            "train": ("2017-01-01", "2019-12-31"),
            "tests": {"covid_2020": ("2020-02-01", "2020-04-30"),
                      "gfc_2008": ("2007-07-01", "2009-06-30")}},
}


def make_windows(closes, opt: str, mny: float, n_steps: int, stride: int = 1):
    """``wf.make_windows`` generalised to option type, moneyness and maturity.

    Identical construction otherwise: strike is set from the first close of the
    window, the realised-volatility feature is strictly trailing, and the
    Black--Scholes delta feature uses that same trailing volatility.
    """
    starts = list(range(0, len(closes) - n_steps - 1, stride))
    if not starts:
        raise RuntimeError("not enough data for window")
    paths = np.stack([closes[i:i + n_steps + 1] for i in starts]).astype(np.float32)
    S0 = paths[:, :1]
    strike = paths[:, 0] * mny
    payoff = (np.maximum(paths[:, -1] - strike, 0) if opt == "call"
              else np.maximum(strike - paths[:, -1], 0))
    return _features(paths, S0, strike, payoff, opt, n_steps)


def _features(paths, S0, strike, payoff, opt, n_steps):
    log_mny = np.log(np.maximum(paths[:, :-1], 1e-8) / strike[:, None])
    log_returns = np.diff(np.log(np.maximum(paths, 1e-8)), axis=1)
    rv = np.zeros_like(log_mny)
    for t in range(1, log_mny.shape[1]):
        rv[:, t] = log_returns[:, max(0, t - 20):t].std(axis=1) * math.sqrt(252)
    rv = np.clip(rv, 0.05, 1.5)
    tau = np.linspace(n_steps / 252.0, 0, n_steps)
    tau_b = np.broadcast_to(tau[None, :], log_mny.shape)
    d1 = (log_mny + 0.5 * rv ** 2 * tau_b) / (rv * np.sqrt(np.maximum(tau_b, 1e-8)))
    bs_delta = _norm.cdf(d1) if opt == "call" else _norm.cdf(d1) - 1.0
    feats = np.stack([paths[:, :-1] / S0, log_mny, rv, tau_b, bs_delta], axis=-1)
    return {"features": torch.from_numpy(feats.astype(np.float32)),
            "prices": torch.from_numpy(paths),
            "payoff": torch.from_numpy(payoff.astype(np.float32)),
            "bs_delta": torch.from_numpy(bs_delta.astype(np.float32))}


def paths_to_windows(paths: np.ndarray, opt: str, mny: float, n_steps: int):
    S0 = paths[:, :1]
    strike = paths[:, 0] * mny
    payoff = (np.maximum(paths[:, -1] - strike, 0) if opt == "call"
              else np.maximum(strike - paths[:, -1], 0))
    return _features(paths, S0, strike, payoff, opt, n_steps)


def heston_paths(n_paths, seed, r, lo, hi, n_steps, jump=False):
    p = s2r.simulate_regime_spanning(n_paths, seed, r, lo, hi)
    if n_steps != 30:                       # stitch two 30-day blocks for 60d
        q = s2r.simulate_regime_spanning(n_paths, seed + 7, r, lo, hi)
        p = np.concatenate([p, p[:, -1:] * (q[:, 1:] / q[:, :1])], axis=1)[:, :n_steps + 1]
    if jump:
        rng = np.random.default_rng(seed + 991)
        lam, mu_j, sig_j = 0.5, -0.03, 0.05          # ~0.5 jumps/yr, -3% mean
        dt = 1.0 / 252.0
        n_j = rng.poisson(lam * dt, size=(p.shape[0], p.shape[1] - 1))
        sizes = rng.normal(mu_j, sig_j, size=n_j.shape) * n_j
        p = p[:, :1] * np.exp(np.concatenate(
            [np.zeros((p.shape[0], 1)), np.cumsum(np.diff(np.log(p), axis=1) + sizes, axis=1)],
            axis=1))
    return p.astype(np.float32)


def bs_control(d, c_tc, opt):
    """Recalibrating BS-delta control on the same windows and cost model."""
    delta = d["bs_delta"].numpy()
    S = d["prices"].numpy()
    pnl = (-d["payoff"].numpy()
           + (delta * np.diff(S, axis=1)).sum(1)
           - c_tc * (np.abs(np.diff(np.concatenate(
               [np.zeros((delta.shape[0], 1)), delta], axis=1), axis=1)) * S[:, :-1]).sum(1))
    thr = np.percentile(pnl, 5)
    return {"cvar_95": float(-pnl[pnl <= thr].mean()),
            "turnover": float(np.mean(np.abs(np.diff(delta, axis=1)).sum(1))),
            "n_windows": int(len(pnl)),
            "pnl": [round(float(x), 5) for x in pnl.tolist()]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", default="put60", choices=list(SETTINGS))
    ap.add_argument("--seeds", default="42,142,242")
    ap.add_argument("--markets", default="SPY,NIFTY")
    ap.add_argument("--n-paths", type=int, default=40000)
    ap.add_argument("--arms", default="real_stride1,heston_narrow,heston_jump,boot_b10")
    a = ap.parse_args()
    opt, mny, n_steps = SETTINGS[a.setting]
    seeds = [int(s) for s in a.seeds.split(",")]
    arms = [x.strip() for x in a.arms.split(",")]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    state = json.loads(OUT.read_text()) if OUT.exists() else {}
    dev = wf.device()
    print(f"[generality] {a.setting}: {opt} mny={mny} n_steps={n_steps} dev={dev}", flush=True)

    cfgs = dict(wf.WINDOWS); cfgs.update(EXTRA_MARKETS)
    for market in [m.strip() for m in a.markets.split(",")]:
        cfg = cfgs[market]
        c, r = cfg["c_tc"], cfg["r"]
        train_closes = wf.fetch_close(cfg["ticker"], *cfg["train"])
        root = f"{market}_{a.setting}"
        state.setdefault(root, {})

        # classical control (deterministic; stored once per cell)
        for tname, (s0, s1) in cfg["tests"].items():
            closes = wf.fetch_close(cfg["ticker"], s0, s1)
            if len(closes) < n_steps + 12:      # need >=10 windows to be worth reporting
                continue
            d = make_windows(closes, opt, mny, n_steps)
            state[root].setdefault(tname, {}).setdefault("BS", {})["0"] = bs_control(d, c, opt)
        OUT.write_text(json.dumps(state, indent=2))

        for arm in arms:
            for seed in seeds:
                if all(state[root].get(t, {}).get(arm, {}).get(str(seed))
                       for t in cfg["tests"]):
                    continue
                wf.set_seed(seed)
                if arm == "real_stride1":
                    d = make_windows(train_closes, opt, mny, n_steps)
                elif arm == "boot_b10":
                    d = paths_to_windows(block_bootstrap_paths(
                        train_closes, a.n_paths, 10, seed, n_steps), opt, mny, n_steps)
                else:
                    d = paths_to_windows(heston_paths(
                        a.n_paths, seed, r, 0.15, 0.20, n_steps,
                        jump=(arm == "heston_jump")), opt, mny, n_steps)
                loader = wf.make_loader(d)
                print(f"  {market} {arm} seed {seed}: {d['features'].shape[0]} windows",
                      flush=True)
                t0 = time.time()
                model = train_lstm(loader, dev, seed)
                print(f"    trained in {time.time()-t0:.0f}s", flush=True)
                for tname, (s0, s1) in cfg["tests"].items():
                    closes = wf.fetch_close(cfg["ticker"], s0, s1)
                    if len(closes) < n_steps + 2:
                        continue
                    tl = wf.make_loader(make_windows(closes, opt, mny, n_steps), shuffle=False)
                    met = wf.evaluate(model, tl, c, dev)
                    state[root].setdefault(tname, {}).setdefault(arm, {})[str(seed)] = met
                    OUT.write_text(json.dumps(state, indent=2))
                    print(f"    {tname}[{seed}]: CVaR={met['cvar_95']:.4g} "
                          f"n={met['n_windows']}", flush=True)
    print("[generality] done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
