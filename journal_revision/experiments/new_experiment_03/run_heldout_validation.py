#!/usr/bin/env python3
"""
E5 -- held-out validation of the training-measure choice (answers R2).

Protocol (registered in experiment_registry.csv before running):
  Step 1 (selection, development cells only). Read the E1 results
    (n = 40,000, U = 3000, five seeds) for sigma_max in {0.20, 0.30, 1.10} on
    the five ORIGINAL development cells (SPY covid/2021/gfc, NIFTY covid/gfc),
    compute for each sigma_max the mean over cells of (CVaR95 / CVaR95_BS - 1)
    using seed-mean CVaR, and select sigma_max* = argmin. The selection and the
    full table it was based on are written to selection.json and the file is
    hashed BEFORE any held-out data is loaded. Comparators are fixed in
    advance: calm real window (stride 1, normalised units), sigma_max*, the
    wide support sigma_max = 1.10, and the BS control.
  Step 2 (evaluation, held-out cells). Same matched trainer (harness), same
    seeds; evaluate frozen policies on cells never used for any decision:
      new periods x {SPY, NIFTY, DAX, FTSE, N225, HSI}:
        euro_2011   2011-07-01 .. 2011-12-31
        china_2015  2015-08-01 .. 2016-02-29
        bear_2022   2022-01-01 .. 2022-10-31
        tariff_2025 2025-03-01 .. 2025-05-31
      original periods x new markets {DAX, FTSE, N225, HSI}:
        covid_2020, gfc_2008   (same global episodes as development cells, so
        correlated with them; reported separately as 'secondary')
  No retuning after viewing held-out results. Training measures depend on the
  market only through r (simulator drift) and the calm window (real arm).

Output: results/raw/heldout/<arm>__<market>__<seed>.json, selection.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "shared_utilities"))

SEEDS = [42, 142, 242, 342, 442]
MARKETS = ["SPY", "NIFTY", "DAX", "FTSE", "N225", "HSI"]
NEW_PERIODS = {"euro_2011": ("2011-07-01", "2011-12-31"),
               "china_2015": ("2015-08-01", "2016-02-29"),
               "bear_2022": ("2022-01-01", "2022-10-31"),
               "tariff_2025": ("2025-03-01", "2025-05-31")}
OLD_PERIODS = {"covid_2020": ("2020-02-01", "2020-04-30"),
               "gfc_2008": ("2007-07-01", "2009-06-30")}
DEV = {"SPY": ["covid_2020", "post_covid_2021", "gfc_2008"], "NIFTY": ["covid_2020", "gfc_2008"]}
OUTROOT = HERE.parents[1] / "results" / "raw" / "heldout"
E1DIR = HERE.parents[1] / "results" / "raw" / "measure_factorial"


def cells_for(market):
    c = dict(NEW_PERIODS)
    if market not in DEV:
        c.update(OLD_PERIODS)
    return c


def select_sigma_max() -> dict:
    import harness as H
    bs = {}
    for mk, cells in DEV.items():
        for c in cells:
            bs[(mk, c)] = H.evaluate(H.BSDelta(), mk, *H.DEV_CELLS[c])["cvar_95"]
    table = {}
    for hi in ["0.20", "0.30", "1.10"]:
        rel = {}
        for mk, cells in DEV.items():
            for c in cells:
                v = []
                for sd in SEEDS:
                    f = E1DIR / f"H{hi}_n40000__{mk}__{sd}.json"
                    if not f.exists():
                        raise SystemExit(f"selection needs {f.name}; run E1 first")
                    v.append(json.loads(f.read_text())["cells"][c]["cvar_95"])
                rel[f"{mk}/{c}"] = float(np.mean(v) / bs[(mk, c)] - 1)
        table[hi] = {"per_cell_rel_to_BS": rel, "mean_rel_to_BS": float(np.mean(list(rel.values())))}
    star = min(table, key=lambda k: table[k]["mean_rel_to_BS"])
    return {"rule": "argmin_sigma_max mean_over_dev_cells(seedmean CVaR95 / CVaR95_BS - 1); E1 n=40000 U=3000 5 seeds",
            "table": table, "sigma_max_star": float(star),
            "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S")}


def run(arm, spec, market, seed, outdir):
    import torch
    torch.set_num_threads(1)
    import harness as H
    f = Path(outdir) / f"{arm}__{market}__{seed}.json"
    if f.exists():
        return f"skip {f.name}"
    t0 = time.time()
    cfg = H.MARKETS[market]
    if spec["src"] == "real":
        paths = H.real_window_paths(H.cached_close(cfg["ticker"], "2017-01-01", "2019-12-31"), 1)
    else:
        paths = H.heston_paths(40000, seed, cfg["r"], 0.15, spec["hi"])
    model = H.train_lstm_matched(paths, seed, u1=1800, u3=1200, batch=64, normalise=True)
    res = {"arm": arm, "spec": spec, "market": market, "seed": seed,
           "n_train_paths": int(paths.shape[0]), "cells": {},
           "train_seconds": round(time.time() - t0, 1)}
    for c, (s, e) in cells_for(market).items():
        m = H.evaluate(model, market, s, e)
        if m is not None:
            res["cells"][c] = m
    sd_dir = Path(outdir) / "state_dicts"; sd_dir.mkdir(exist_ok=True)
    torch.save(model.state_dict(), sd_dir / f"{arm}__{market}__{seed}.pt")
    tmp = f.with_suffix(".tmp"); tmp.write_text(json.dumps(res)); os.replace(tmp, f)
    return f"done {f.name} {res['train_seconds']}s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--select-only", action="store_true")
    a = ap.parse_args()
    OUTROOT.mkdir(parents=True, exist_ok=True)
    sel_f = OUTROOT / "selection.json"
    import harness as H
    if not sel_f.exists():
        sel = select_sigma_max()
        sel_f.write_text(json.dumps(sel, indent=1))
        h = hashlib.sha256(sel_f.read_bytes()).hexdigest()
        with open(H.REV / "logs" / "execution.log", "a") as lg:
            lg.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} E5 selection frozen: sigma_max*={sel['sigma_max_star']} sha256={h}\n")
    sel = json.loads(sel_f.read_text())
    print(f"[E5] sigma_max* = {sel['sigma_max_star']} (frozen {sel['frozen_at']})", flush=True)
    if a.select_only:
        return
    star = sel["sigma_max_star"]
    arms = [("calm_real", {"src": "real"}),
            (f"sim_star_{star:.2f}", {"src": "heston", "hi": star}),
            ("sim_wide_1.10", {"src": "heston", "hi": 1.10})]
    # BS control + data (deterministic; also warms the cache before forking)
    bs = {}
    for mk in MARKETS:
        H.cached_close(H.MARKETS[mk]["ticker"], "2017-01-01", "2019-12-31")
        for c, (s, e) in cells_for(mk).items():
            try:
                m = H.evaluate(H.BSDelta(), mk, s, e)
            except Exception as ex:
                print(f"  data unavailable {mk} {c}: {ex}", flush=True); m = None
            if m is not None:
                bs.setdefault(mk, {})[c] = m
    (OUTROOT / "bs_control.json").write_text(json.dumps(bs))
    jobs = [(arm, spec, mk, sd) for arm, spec in arms for mk in MARKETS for sd in SEEDS
            if not (OUTROOT / f"{arm}__{mk}__{sd}.json").exists()]
    print(f"[E5] {len(jobs)} jobs", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(run, *j, str(OUTROOT)) for j in jobs]
        for i, fu in enumerate(as_completed(futs), 1):
            try:
                msg = fu.result()
            except Exception as e:
                msg = f"FAILED {type(e).__name__}: {e}"
            print(f"[{i}/{len(jobs)} {time.time()-t0:.0f}s] {msg}", flush=True)


if __name__ == "__main__":
    main()
