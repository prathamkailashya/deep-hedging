#!/usr/bin/env python3
"""
E1 / E2 / E2b / E4 -- controlled training-measure factorial (see
experiments/experiment_registry.csv for hypotheses, predictions and
acceptance criteria, which were written before this script was run).

Every arm trains the baseline LSTM with the SAME matched-update procedure
(shared_utilities/harness.train_lstm_matched); arms differ ONLY in the set of
training price paths. Every trained policy is evaluated, frozen, on the
original development cells with the original evaluation code.

One JSON per job:  results/raw/measure_factorial/<arm>__<market>__<seed>.json
Resume-safe: existing job files are skipped.

Usage:
  python run_measure_factorial.py --groups E1,E2 --workers 6
  python run_measure_factorial.py --groups E2b,E4 --workers 6
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "shared_utilities"))

SEEDS5 = [42, 142, 242, 342, 442]
SEEDS3 = [42, 142, 242]
MARKETS = ["SPY", "NIFTY"]
CELLS = {"SPY": ["covid_2020", "post_covid_2021", "gfc_2008"],
         "NIFTY": ["covid_2020", "gfc_2008"]}
U_DEFAULT = 3000
PSETS = {  # E4 alternative Heston parameterisations
    "base": dict(kappa=1.0, xi=0.4, rho=-0.7, theta_mode="equal"),
    "xi0.8": dict(kappa=1.0, xi=0.8, rho=-0.7, theta_mode="equal"),
    "xi0.1": dict(kappa=1.0, xi=0.1, rho=-0.7, theta_mode="equal"),
    "rho-0.3": dict(kappa=1.0, xi=0.4, rho=-0.3, theta_mode="equal"),
    "kappa5": dict(kappa=5.0, xi=0.4, rho=-0.7, theta_mode="equal"),
    "thetafix": dict(kappa=1.0, xi=0.4, rho=-0.7, theta_mode="fixed"),
}


def arms_for(group: str):
    """Return list of (arm_id, spec, seeds)."""
    out = []
    if group == "E1":
        for hi in [0.20, 0.30, 1.10]:
            for n in [24, 96, 722, 3000, 40000]:
                out.append((f"H{hi:.2f}_n{n}", dict(src="heston", hi=hi, n=n), SEEDS5))
    elif group == "E2":
        out += [("R1norm_n722", dict(src="real", stride=1, norm=True), SEEDS5),
                ("R1raw_n722", dict(src="real", stride=1, norm=False), SEEDS5),
                ("R30norm_n24", dict(src="real", stride=30, norm=True), SEEDS5)]
        for n in [24, 722, 40000]:
            out.append((f"B1_n{n}", dict(src="boot", block=1, n=n), SEEDS5))
        for n in [722, 40000]:
            out.append((f"B10_n{n}", dict(src="boot", block=10, n=n), SEEDS5))
    elif group == "E13":
        out += [("R1norm_n722_tcdep", dict(src="real", stride=1, norm=True, tcdep=True), SEEDS3),
                ("B1_n722_tcdep", dict(src="boot", block=1, n=722, tcdep=True), SEEDS3),
                ("H0.30_n40000_tcdep", dict(src="heston", hi=0.30, n=40000, tcdep=True), SEEDS3),
                ("H1.10_n40000_tcdep", dict(src="heston", hi=1.10, n=40000, tcdep=True), SEEDS3)]
    elif group == "E14":
        for n in [48, 96, 192, 384]:
            out.append((f"B1_n{n}", dict(src="boot", block=1, n=n), SEEDS5))
    elif group == "E2c":
        for tgt in [0.175, 0.225]:
            for n in [722, 40000]:
                out.append((f"B1s{tgt:.3f}_n{n}", dict(src="boot", block=1, n=n, scale_to=tgt), SEEDS5))
    elif group == "E2b":
        for U in [600, 7800]:
            out.append((f"R1norm_n722_U{U}", dict(src="real", stride=1, norm=True, U=U), SEEDS3))
            for n in [722, 40000]:
                out.append((f"H0.30_n{n}_U{U}", dict(src="heston", hi=0.30, n=n, U=U), SEEDS3))
    elif group == "E4":
        for ps in PSETS:
            if ps == "base":
                continue
            for hi in [0.30, 1.10]:
                out.append((f"H{hi:.2f}_n40000_{ps}",
                            dict(src="heston", hi=hi, n=40000, pset=ps), SEEDS3))
    else:
        raise ValueError(group)
    return out


def run_job(arm: str, spec: dict, market: str, seed: int, outdir: str) -> str:
    import torch
    torch.set_num_threads(1)
    import harness as H
    f = Path(outdir) / f"{arm}__{market}__{seed}.json"
    if f.exists():
        return f"skip {f.name}"
    t0 = time.time()
    cfg = H.MARKETS[market]
    train_closes = H.cached_close(cfg["ticker"], *H.TRAIN_PERIOD)
    src = spec["src"]
    if src == "heston":
        ps = PSETS[spec.get("pset", "base")]
        paths = H.heston_paths(spec["n"], seed, cfg["r"], 0.15, spec["hi"], **ps)
    elif src == "real":
        paths = H.real_window_paths(train_closes, spec["stride"])
    elif src == "boot":
        paths = H.bootstrap_paths(train_closes, spec["n"], spec["block"], seed)
        if spec.get("scale_to"):
            import numpy as np
            r_calm = np.diff(np.log(train_closes))
            k = spec["scale_to"] / (np.std(r_calm) * np.sqrt(252))
            lr = np.diff(np.log(paths.astype(np.float64)), axis=1) * k
            paths = (100.0 * np.exp(np.concatenate([np.zeros((len(lr), 1)), np.cumsum(lr, 1)], 1))).astype(np.float32)
    else:
        raise ValueError(src)
    U = spec.get("U", U_DEFAULT)
    u1 = int(round(0.6 * U)); u3 = U - u1
    model = H.train_lstm_matched(paths, seed, u1=u1, u3=u3, batch=64,
                                 normalise=spec.get("norm", True),
                                 tc_train=(cfg["c_tc"] if spec.get("tcdep") else 0.001))
    res = {"arm": arm, "spec": spec, "market": market, "seed": seed,
           "n_train_paths": int(paths.shape[0]), "U": U, "u1": u1, "u3": u3,
           "batch": 64, "train_seconds": round(time.time() - t0, 1), "cells": {}}
    for cell in CELLS[market]:
        s, e = H.DEV_CELLS[cell]
        m = H.evaluate(model, market, s, e)
        if m is not None:
            res["cells"][cell] = m
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(res))
    os.replace(tmp, f)
    return f"done {f.name} {res['train_seconds']}s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", default="E1,E2")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default=str(HERE.parents[1] / "results" / "raw" / "measure_factorial"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    # warm the data cache in the parent so workers never race on downloads
    import harness as H
    for mk in MARKETS:
        H.cached_close(H.MARKETS[mk]["ticker"], *H.TRAIN_PERIOD)
        for c in CELLS[mk]:
            H.cached_close(H.MARKETS[mk]["ticker"], *H.DEV_CELLS[c])
    jobs = []
    for g in a.groups.split(","):
        for arm, spec, seeds in arms_for(g.strip()):
            for mk in MARKETS:
                for sd in seeds:
                    if not (out / f"{arm}__{mk}__{sd}.json").exists():
                        jobs.append((arm, spec, mk, sd))
    print(f"[factorial] {len(jobs)} jobs, {a.workers} workers -> {out}", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(run_job, *j, str(out)) for j in jobs]
        for i, fu in enumerate(as_completed(futs), 1):
            try:
                msg = fu.result()
            except Exception as e:  # never hide failures
                msg = f"FAILED: {type(e).__name__}: {e}"
            print(f"[{i}/{len(jobs)} {time.time()-t0:.0f}s] {msg}", flush=True)
    print("[factorial] finished", flush=True)


if __name__ == "__main__":
    main()
