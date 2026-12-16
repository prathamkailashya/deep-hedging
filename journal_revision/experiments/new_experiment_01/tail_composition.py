#!/usr/bin/env python3
"""Diagnostic (no training): which volatility buckets populate the CVaR tail of
a Heston training measure? Paths are generated bucket by bucket
(harness.heston_paths), so the bucket of each path is known. For the reference
hedge (BS delta on the trailing-RV feature, normalised units, 10 bp) and for
an unhedged short call, report the share of the worst 5% of paths coming from
each sigma bucket. Output: results/processed/tail_composition.json"""
import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared_utilities"))
import harness as H
out = {}
for hi in [0.20, 0.30, 0.60, 1.10]:
    P = H.normalise_paths(H.heston_paths(40000, 42, 0.05, 0.15, hi))
    sig = np.repeat(np.linspace(0.15, hi, 8), 5000)
    X, Pp, Y = H.s2r.features_real_layout(P)
    res = {}
    for name, d in [("bs_delta_hedge", X[..., 4]), ("unhedged", 0 * X[..., 4])]:
        pnl = H._pnl(d, Pp, Y, 0.001).numpy()
        tail = pnl <= np.percentile(pnl, 5)
        share = {f"{s:.3f}": float((sig[tail] == s).mean()) for s in np.unique(sig)}
        res[name] = {"tail_share_by_sigma": share,
                     "share_from_top_two_buckets": float(np.isin(sig[tail], np.unique(sig)[-2:]).mean())}
    out[f"[0.15,{hi:.2f}]"] = res
(H.REV / "results" / "processed" / "tail_composition.json").write_text(json.dumps(out, indent=1))
for k, v in out.items():
    print(k, {n: round(r["share_from_top_two_buckets"], 2) for n, r in v.items()},
          {s: round(x, 2) for s, x in v["bs_delta_hedge"]["tail_share_by_sigma"].items()})
