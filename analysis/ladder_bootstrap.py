#!/usr/bin/env python3
"""Paired block-bootstrap intervals for the training-measure ladder.

The coverage dose-response of ``analysis/coverage_curve.py`` reports cross-seed
means and s.d. Every other comparison in the manuscript carries a paired
circular moving-block bootstrap over windows, and the ladder should be held to
the same standard: its per-window P&L is stored, so no retraining is needed.

This script reshapes the ladder into the schema
``state[market][cell][measure][seed]`` -- where the "models" are training
measures (``calm_real``, ``sim_hi0.20`` ... ``sim_hi1.10``, ``BS``) rather than
architectures -- and hands it to ``analysis/walk_forward_bootstrap.py``. Every
measure is then compared against a common reference on identical windows.

    python analysis/ladder_bootstrap.py                    # ref = best measure
    python analysis/ladder_bootstrap.py --ref calm_real    # ref = real window
    python analysis/ladder_bootstrap.py --ref BS           # ref = classical control

Output: results/coverage/ladder_state.json (the reshaped input) and
        results/coverage/ladder_bootstrap<suffix>.json
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"


def build_state() -> tuple[dict, list[str]]:
    D = json.loads((R / "coverage" / "coverage_dose_response.json").read_text())
    W = json.loads((R / "ood" / "wf_with_classical.json").read_text())

    state: dict = {}
    measures: set[str] = set()
    for key, node in D.items():
        m = re.match(r"^(SPY|NIFTY)_hi([0-9.]+)$", key)   # width ladder only
        if not m:
            continue
        mkt, hi = m.group(1), float(m.group(2))
        name = f"sim_hi{hi:.2f}"
        measures.add(name)
        for cellname, models in node.items():
            if "LSTM_sim" not in models:
                continue
            state.setdefault(mkt, {}).setdefault(cellname, {})[name] = {
                s: v for s, v in models["LSTM_sim"].items() if "pnl" in v
            }

    # reference arms: the calm real window, and the classical control
    for mkt in list(state):
        for cellname in state[mkt]:
            for src, dst in (("LSTM", "calm_real"), ("BS", "BS")):
                node = W.get(mkt, {}).get(cellname, {}).get(src)
                if node:
                    state[mkt][cellname][dst] = {s: v for s, v in node.items() if "pnl" in v}
                    measures.add(dst)
    order = ["calm_real"] + sorted(m for m in measures if m.startswith("sim_")) + ["BS"]
    return state, order


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="sim_hi0.30",
                    help="reference measure for the paired deltas")
    ap.add_argument("--suffix", default=None)
    a = ap.parse_args()

    state, order = build_state()
    src = R / "coverage" / "ladder_state.json"
    src.write_text(json.dumps(state, indent=1))
    suffix = a.suffix if a.suffix is not None else f"_ref_{a.ref}"
    out = R / "coverage" / f"ladder_bootstrap{suffix}.json"

    cmd = [sys.executable, str(ROOT / "analysis" / "walk_forward_bootstrap.py"),
           "--results", str(src), "--ref", a.ref,
           "--models", ",".join(order), "--out", str(out)]
    rc = subprocess.call(cmd)
    if rc:
        return rc

    B = json.loads(out.read_text())
    print(f"\n=== paired block bootstrap, reference = {a.ref} ===")
    print(f"{'cell':22s} {'measure':13s} {'dCVaR%':>9s} {'95% CI':>20s} {'P(improve)':>11s}")
    for mkt in ("SPY", "NIFTY"):
        if mkt not in B:
            continue
        for cellname, node in B[mkt].items():
            for m, v in node["models"].items():
                if "delta_pct_point" not in v:
                    continue
                lo, hi = v["delta_pct_ci95"]
                print(f"{mkt+' '+cellname:22s} {m:13s} {v['delta_pct_point']:+9.2f} "
                      f"[{lo:+8.1f},{hi:+8.1f}] {v['p_improve']:11.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
