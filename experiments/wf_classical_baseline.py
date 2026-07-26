#!/usr/bin/env python3
"""
Classical (non-learned) hedging baselines on the causal walk-forward cells.

Reviewer question this answers: *do the learned hedgers actually beat a
well-tuned classical hedge under the same frictions?* Without this, every
comparison in the paper is neural-vs-neural.

Baselines (no training; both consume the SAME strictly-trailing features
and are scored by the SAME TC-inclusive evaluator as the networks):

  BS        : Black-Scholes delta hedge, delta_t = N(d1_t), rebalanced every step.
              (This is feature index 4 of the walk-forward feature vector.)
  BS+band   : the same BS delta filtered through the Whalley-Wilmott /
              Zakamouline no-trade band of half-width
                  h_t = K (c S_t Gamma_t / gamma)^{1/3},
              i.e. hold the position until the target delta leaves the band.

Fairness of K: the band strength K is selected on the *training* window
(2017-2019 calm, the same data the networks see), by minimising TC-inclusive
CVaR_95 there, and then applied unchanged to the test cells. K is never tuned
on test data.

Output: wf_classical_results.json, schema-compatible with the battery
(state[market][cell][model][seed] = metrics incl. per-window pnl), so the
existing block-bootstrap script can compare it against the networks.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path

import numpy as np
import torch

import walk_forward_backtest as wf
from no_trade_band import apply_no_trade_band

ROOT = Path(__file__).resolve().parents[1]   # repository root
K_GRID = [0.0, 0.15, 0.3, 0.45, 0.6, 0.8, 1.0, 1.3, 1.6, 2.0]


class BSDelta(torch.nn.Module):
    """delta_t = N(d1_t) — read straight off the causal feature vector."""
    def __init__(self, delta_idx: int = 4):
        super().__init__()
        self.delta_idx = delta_idx
        self._p = torch.nn.Parameter(torch.zeros(1), requires_grad=False)  # device probe

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return features[..., self.delta_idx]


class BSBanded(torch.nn.Module):
    def __init__(self, c: float, K: float, delta_idx: int = 4):
        super().__init__()
        self.bs = BSDelta(delta_idx)
        self.c, self.K = c, K
        self._p = torch.nn.Parameter(torch.zeros(1), requires_grad=False)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        raw = self.bs(features)
        return apply_no_trade_band(raw, features, self.c, self.K)


def select_K_on_train(train_loader, c: float, dev: str) -> tuple[float, dict]:
    """Choose the band strength on the TRAINING window only."""
    scores = {}
    for K in K_GRID:
        m = wf.evaluate(BSBanded(c, K).to(dev), train_loader, c, dev)
        scores[K] = m["cvar_95"]
    best = min(scores, key=scores.get)
    return best, scores


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(ROOT / "results" / "ood" / "wf_classical_results.json"))
    args = p.parse_args()
    out = Path(args.out)
    dev = wf.device()
    print(f"[classical] dev={dev}", flush=True)
    state = json.loads(out.read_text()) if out.exists() else {}

    for market, cfg in wf.WINDOWS.items():
        c = cfg["c_tc"]
        state.setdefault(market, {})
        train_loader = wf.make_loader(
            wf.make_windows(wf.fetch_close(cfg["ticker"], *cfg["train"]), stride=1),
            shuffle=False)
        K, scores = select_K_on_train(train_loader, c, dev)
        print(f"=== {market} (c={c}) band K selected on TRAIN = {K} ===", flush=True)
        print("    train CVaR by K: " +
              "  ".join(f"{k}:{v:.2f}" for k, v in scores.items()), flush=True)

        models = {"BS": BSDelta().to(dev), "BS_band": BSBanded(c, K).to(dev)}
        for tname, (s0, s1) in cfg["tests"].items():
            state[market].setdefault(tname, {})
            closes = wf.fetch_close(cfg["ticker"], s0, s1)
            if len(closes) < wf.N_STEPS + 2:
                continue
            test_loader = wf.make_loader(wf.make_windows(closes, stride=1),
                                         shuffle=False)
            for name, model in models.items():
                m = wf.evaluate(model, test_loader, c, dev)
                m["band_K"] = K
                # deterministic policy: no seed dependence. Store under every
                # battery seed so the paired bootstrap can pair it window-for-window.
                cell = state[market][tname].setdefault(name, {})
                for sd in ["42", "142", "242", "342", "442"]:
                    cell[sd] = m
                out.write_text(json.dumps(state, indent=2))
                print(f"    {tname}/{name}: CVaR={m['cvar_95']:.3f} "
                      f"turn={m['turnover']:.3f} n={m['n_windows']}", flush=True)
    print("[classical] done", flush=True)


if __name__ == "__main__":
    main()
