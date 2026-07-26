#!/usr/bin/env python3
"""In-distribution BS-delta control on the full_tc_validation Heston benchmark.

Evaluates the recalibrating Black-Scholes delta (the control column of the
paper's in-distribution table) on exactly the test sets used by
``full_tc_validation.py`` (same DataGenerator, same seeds, same P&L and TC
formulas), so the BS row of the in-distribution table is reproducible from a
saved artifact rather than an ad-hoc session computation.

Output: indist_bs_control.json
"""

import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]   # repository root
import sys
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

from src.env.heston import HestonParams  # noqa: E402
from src.env.data_generator import DataGenerator  # noqa: E402

R = 0.05
C_TC = 1e-3
SEEDS = [42, 142, 242, 342, 442, 542, 642, 742, 842, 942]


def set_seed(seed: int) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def cvar95(x: np.ndarray) -> float:
    return float(-x[x <= np.percentile(x, 5)].mean())


def evaluate_bs(seed: int) -> dict:
    set_seed(seed)
    gen = DataGenerator(
        n_steps=30, T=30 / 365, S0=100.0, K=100.0, r=R,
        model_type="heston",
        heston_params=HestonParams(S0=100.0, v0=0.04, r=R,
                                   kappa=1.0, theta=0.04, sigma=0.2, rho=-0.7),
    )
    _, _, test_data = gen.generate_train_val_test(
        n_train=64, n_val=64, n_test=10000,
        base_seed=seed, compute_bs_delta=True,
    )
    deltas = test_data.bs_deltas.numpy()
    prices = test_data.stock_paths.numpy()
    payoffs = test_data.payoffs.numpy()

    # identical P&L computation to full_tc_validation.evaluate
    price_changes = prices[:, 1:] - prices[:, :-1]
    n = min(deltas.shape[1], price_changes.shape[1])
    hedge = (deltas[:, :n] * price_changes[:, :n]).sum(axis=1)
    pnl_notc = -payoffs + hedge

    d = deltas[:, :n]
    delta_changes = np.zeros_like(d)
    delta_changes[:, 0] = d[:, 0]
    delta_changes[:, 1:] = d[:, 1:] - d[:, :-1]
    s_at_trade = np.concatenate([prices[:, :1], prices[:, 1:n]], axis=1)
    tc = (np.abs(delta_changes) * s_at_trade * C_TC).sum(axis=1)
    pnl_tc = pnl_notc - tc

    turnover = float(np.mean(np.sum(np.abs(np.diff(d, axis=1)), axis=1)))
    return {
        "cvar_95_notc": cvar95(pnl_notc),
        "cvar_95_tc": cvar95(pnl_tc),
        "turnover": turnover,
        "n_test": int(prices.shape[0]),
    }


def main() -> None:
    out = {}
    for seed in SEEDS:
        out[str(seed)] = evaluate_bs(seed)
        r = out[str(seed)]
        print(f"seed {seed}: notc={r['cvar_95_notc']:.3f} "
              f"tc={r['cvar_95_tc']:.3f} turnover={r['turnover']:.3f}")
    notc = [v["cvar_95_notc"] for v in out.values()]
    tcv = [v["cvar_95_tc"] for v in out.values()]
    to = [v["turnover"] for v in out.values()]
    print(f"mean: notc={np.mean(notc):.3f}±{np.std(notc):.3f} "
          f"tc={np.mean(tcv):.3f}±{np.std(tcv):.3f} turnover={np.mean(to):.3f}")
    with open(ROOT / "results" / "in_distribution" / "indist_bs_control.json", "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
