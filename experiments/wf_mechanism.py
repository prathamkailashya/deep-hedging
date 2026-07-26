#!/usr/bin/env python3
"""Which property of the training measure repairs deployment?

The coverage ladder rules out regime breadth and the size ladder rules out raw
path count, which leaves two candidates for why a simulator beats the calm real
window. The real window's 30-day training windows are cut at stride one, so
they overlap in 29 of 30 days and supply of order 25 *independent* months; and
its dynamics are the market's own rather than a specified model's.
\\citet{buehler2019deep} train on $10^5$--$10^6$ simulated paths without
separating these, so the question is also a question about the standard recipe.

This script separates them. Every arm trains the identical Kozyra two-stage
LSTM under the identical budget and deploys it frozen on the identical real
cells; only the training measure changes.

  real_stride1     the calm 2017-19 window at stride 1 (the status quo):
                   real dynamics, ~25 independent months
  real_stride30    the same window at stride 30, i.e. disjoint windows:
                   real dynamics, ~25 independent months, no redundancy
  blockboot_b{B}   40,000 paths built by resampling blocks of B consecutive
                   daily log-returns from the calm window with replacement:
                   REAL dynamics preserved up to lag B, sample independence
                   restored.  B=1 keeps only the return marginal (fat tails);
                   B=10 also keeps short-horizon volatility clustering
  (heston_hi0.20   already produced by the coverage ladder: specified dynamics,
                   independent sample -- the comparison arm)

Reading the result:
  * blockboot ~ heston  => the gain is sample independence. A desk does not
    need a simulator; it needs to bootstrap the window it already has.
  * blockboot ~ real    => the gain is the specification. A calibrated model is
    a better teacher than the market's own calm period, which is the implicit
    claim of the deep-hedging literature and has not been tested.

Usage:  python experiments/wf_mechanism.py [--seeds 42,142,242]
Output: results/coverage/wf_mechanism.json  (schema-compatible with the battery)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
import sys
for _p in (ROOT, ROOT / "src", ROOT / "src" / "hedgers", ROOT / "experiments"):
    sys.path.insert(0, str(_p))

import walk_forward_backtest as wf          # noqa: E402
import wf_sim2real as s2r                   # noqa: E402
from src.models.kozyra_models import HedgingLSTM   # noqa: E402
from three_stage import ThreeStageTrainer          # noqa: E402

OUT = ROOT / "results" / "coverage" / "wf_mechanism.json"


def block_bootstrap_paths(closes: np.ndarray, n_paths: int, block: int,
                          seed: int, n_steps: int = 30) -> np.ndarray:
    """Synthesise 30-day price paths from the calm window's own returns.

    Circular block bootstrap on daily log-returns: draw ceil(n_steps/block)
    blocks of `block` consecutive returns, uniformly at random with
    replacement and wrapping, concatenate and truncate to n_steps, then cumulate
    from S0 = 100. Short-range dependence up to lag `block` is preserved; paths
    are independent by construction.
    """
    rng = np.random.default_rng(seed)
    r = np.diff(np.log(np.maximum(np.asarray(closes, dtype=np.float64), 1e-8)))
    m = len(r)
    nb = int(np.ceil(n_steps / block))
    starts = rng.integers(0, m, size=(n_paths, nb))
    off = np.arange(block)
    idx = (starts[:, :, None] + off[None, None, :]) % m
    draws = r[idx.reshape(n_paths, nb * block)[:, :n_steps]]
    logp = np.concatenate([np.zeros((n_paths, 1)), np.cumsum(draws, axis=1)], axis=1)
    return (100.0 * np.exp(logp)).astype(np.float32)


def train_lstm(loader, dev, seed):
    """The Kozyra two-stage LSTM, identical to the deployment battery."""
    wf.set_seed(seed)
    m = HedgingLSTM(state_dim=5, hidden_size=50, num_layers=2,
                    delta_scale=1.5).to(dev)
    ThreeStageTrainer(m, lr_stage1=1e-3, lr_stage3=1e-4, weight_decay=1e-4,
                      epochs_stage1=30, epochs_stage3=20, patience_stage1=10,
                      patience_stage3=8, grad_clip=5.0, device=dev).train_full(loader, loader)
    return m


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="42,142,242")
    ap.add_argument("--n-paths", type=int, default=40000)
    ap.add_argument("--blocks", default="1,5,10")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    seeds = [int(s) for s in a.seeds.split(",")]
    blocks = [int(b) for b in a.blocks.split(",")]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    state = json.loads(out.read_text()) if out.exists() else {}
    dev = wf.device()
    print(f"[mechanism] dev={dev} paths={a.n_paths} blocks={blocks}", flush=True)

    for market, cfg in wf.WINDOWS.items():
        c = cfg["c_tc"]
        train_closes = wf.fetch_close(cfg["ticker"], *cfg["train"])
        arms = {"real_stride30": ("real", 30)}
        for b in blocks:
            arms[f"blockboot_b{b}"] = ("boot", b)

        for arm, (kind, param) in arms.items():
            key = f"{market}_{arm}"
            state.setdefault(key, {})
            for seed in seeds:
                # skip work already present for every cell
                done = all(state[key].get(t, {}).get("LSTM_mech", {}).get(str(seed))
                           for t in cfg["tests"])
                if done:
                    continue
                wf.set_seed(seed)
                if kind == "real":
                    d = wf.make_windows(train_closes, stride=param)
                    loader = wf.make_loader(d)
                    n_tr = d["features"].shape[0]
                else:
                    paths = block_bootstrap_paths(train_closes, a.n_paths, param, seed)
                    f, p_, y = s2r.features_real_layout(paths)
                    loader = s2r.make_loader(f, p_, y)
                    n_tr = paths.shape[0]
                print(f"  {market} {arm} seed {seed}: {n_tr} training windows, training...",
                      flush=True)
                t0 = time.time()
                model = train_lstm(loader, dev, seed)
                print(f"    trained in {time.time()-t0:.0f}s", flush=True)

                for tname, (s0, s1) in cfg["tests"].items():
                    closes = wf.fetch_close(cfg["ticker"], s0, s1)
                    if len(closes) < wf.N_STEPS + 2:
                        continue
                    tl = wf.make_loader(wf.make_windows(closes, stride=1), shuffle=False)
                    met = wf.evaluate(model, tl, c, dev)
                    state[key].setdefault(tname, {}).setdefault("LSTM_mech", {})[str(seed)] = met
                    out.write_text(json.dumps(state, indent=2))
                    print(f"    {tname}[{seed}]: CVaR={met['cvar_95']:.3f} "
                          f"n={met['n_windows']}", flush=True)
    print("[mechanism] done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
