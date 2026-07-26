#!/usr/bin/env python3
"""Measure the share of the training loss carried by the Wasserstein-DRO penalty.

The paper claims the Blanchet--Murthy dual penalty
``eps * E[||grad_x l||_2]`` is a first-order term worth a fraction of a
per-cent of the nominal loss at the radii that train stably, which is the
mechanistic explanation for the flat epsilon-sweep in
``results/logs/173448_python.log``.  This script measures that share directly
instead of asserting it.

Protocol: the W-DRO-T of ``src/hedgers/w_dro_t.py`` is trained on the
in-distribution Heston measure under the paper's two-phase schedule with
epsilon annealed 0 -> 0.1, at a reduced path count and epoch budget (the share
is a property of the loss landscape, not of full convergence).  For each seed
we report, over the whole training set at the terminal radius:

    penalty_share = eps * E[||grad_x l||_2] / L_nominal

Usage:  python dro_penalty_share.py [--seeds 42,142,242] [--n-train 20000]
Output: dro_penalty_share.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]   # repository root
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "hedgers"))

import importlib.util

_spec = importlib.util.spec_from_file_location(
    "in_distribution_benchmark", Path(__file__).resolve().parent / "in_distribution_benchmark.py"
)
_rfe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_rfe)

from w_dro_t import WDROTransformerHedger, WDROTrainer  # noqa: E402


def device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def measure(seed: int, n_train: int, epochs1: int, epochs2: int, eps: float) -> dict:
    dev = device()
    _rfe.set_seed(seed)
    train_loader, val_loader, _, _ = _rfe.generate_data(seed, n_train, 0.0)

    model = WDROTransformerHedger(input_dim=5, d_model=64, n_heads=4,
                                  n_layers=3, delta_max=1.5, epsilon=eps).to(dev)
    trainer = WDROTrainer(model, lr=1e-3, device=dev)
    t0 = time.time()
    trainer.train_phase1(train_loader, epochs=epochs1)
    trainer.train_phase2(train_loader, epochs=epochs2, epsilon_start=0.0, epsilon_end=eps)
    train_s = time.time() - t0

    # Terminal radius, whole training set, one pass.
    model.dro_loss.epsilon = eps
    base_tot, pen_tot, gn_tot, nb = 0.0, 0.0, 0.0, 0
    for batch in train_loader:
        x, S, Z = trainer._unpack_batch(batch)
        _, m = model.compute_dro_loss(x, S, Z)
        base_tot += float(m["base_loss"])
        pen_tot += float(m["dro_penalty"])
        gn_tot += float(m["grad_norm"])
        nb += 1
    base, pen, gn = base_tot / nb, pen_tot / nb, gn_tot / nb
    return {
        "seed": seed, "epsilon": eps, "base_loss": base, "dro_penalty": pen,
        "grad_norm_mean": gn, "penalty_share_pct": 100.0 * pen / abs(base),
        "n_batches": nb, "train_time_s": train_s, "device": dev,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="42,142,242")
    ap.add_argument("--n-train", type=int, default=20000)
    ap.add_argument("--epochs1", type=int, default=10)
    ap.add_argument("--epochs2", type=int, default=10)
    ap.add_argument("--eps", type=float, default=0.1)
    ap.add_argument("--out", default=str(ROOT / "results" / "dro" / "dro_penalty_share.json"))
    a = ap.parse_args()

    rows = [measure(int(s), a.n_train, a.epochs1, a.epochs2, a.eps)
            for s in a.seeds.split(",")]
    shares = [r["penalty_share_pct"] for r in rows]
    out = {
        "meta": {
            "script": "dro_penalty_share.py",
            "quantity": "eps * E[||grad_x l||_2] / |L_nominal|, entropic stage, terminal radius",
            "n_train": a.n_train, "epochs_phase1": a.epochs1, "epochs_phase2": a.epochs2,
            "epsilon": a.eps,
            "note": ("reduced path/epoch budget relative to the 10-seed benchmark; the "
                     "penalty share is a property of the loss landscape at a given radius, "
                     "not of full convergence"),
        },
        "runs": rows,
        "penalty_share_pct_mean": float(np.mean(shares)),
        "penalty_share_pct_sd": float(np.std(shares)),
        "penalty_share_pct_range": [float(min(shares)), float(max(shares))],
    }
    Path(a.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(out["runs"], indent=2))
    print(f"\npenalty share: {out['penalty_share_pct_mean']:.4f}% "
          f"+- {out['penalty_share_pct_sd']:.4f}  range {out['penalty_share_pct_range']}")


if __name__ == "__main__":
    main()
