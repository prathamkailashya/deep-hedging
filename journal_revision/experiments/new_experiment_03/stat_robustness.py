#!/usr/bin/env python3
"""
E8 -- statistical robustness of the crisis-cell evidence (analysis only).

Reads the ORIGINAL per-window P&L artefacts (deep_hedging_new/results/ood/
wf_with_classical.json; never modified) and reports, per cell:

  1. n windows, number of windows that actually enter CVaR95 (np.percentile
     convention used throughout the original code), their start dates, and the
     number of non-overlapping 30-day spans the cell contains;
  2. block-length sensitivity of the paired circular block bootstrap of
     dCVaR% (LSTM vs BS control), including the degenerate L >= n case;
  3. a variance decomposition: seed-only spread vs window-resampling spread;
  4. an episode-level paired analysis: the cell is cut into consecutive,
     non-overlapping blocks of 30 window-starts ("episodes"); in each episode
     the worst-window loss of each policy (seed-averaged P&L) is compared, and
     a two-sided exact sign test is applied across episodes. Episodes are the
     unit of replication; this uses no resampling and cannot manufacture
     observations.

Output: results/statistical_analysis/e8_stat_robustness.json (+ .md summary)
"""
from __future__ import annotations

import json
import sys
from math import comb
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "shared_utilities"))
import harness as H  # noqa: E402

ORIG = H.ORIG
OUT = H.REV / "results" / "statistical_analysis"
OUT.mkdir(parents=True, exist_ok=True)
SRC = ORIG / "results" / "ood" / "wf_with_classical.json"
B = 5000
RNG = 12345


def cvar95(x):
    x = np.asarray(x, float)
    return float(-x[x <= np.percentile(x, 5)].mean())


def n_tail(n):
    x = np.arange(n, dtype=float)
    return int((x <= np.percentile(x, 5)).sum())


def cbb_idx(n, L, B, rng):
    L = max(1, min(L, n))
    nb = int(np.ceil(n / L))
    st = rng.integers(0, n, size=(B, nb))
    idx = (st[:, :, None] + np.arange(L)[None, None, :]) % n
    return idx.reshape(B, nb * L)[:, :n]


def paired_boot(pa, pb, L, rng):
    """pa, pb: dict seed->pnl arrays. Returns pooled dCVaR% draws (a vs b)."""
    draws = []
    for s in sorted(set(pa) & set(pb), key=int):
        a, b = np.asarray(pa[s]), np.asarray(pb[s])
        idx = cbb_idx(len(a), L, B, rng)
        A, Bb = a[idx], b[idx]
        thrA = np.percentile(A, 5, axis=1, keepdims=True)
        thrB = np.percentile(Bb, 5, axis=1, keepdims=True)
        ca = -(np.where(A <= thrA, A, 0).sum(1) / (A <= thrA).sum(1))
        cb = -(np.where(Bb <= thrB, Bb, 0).sum(1) / (Bb <= thrB).sum(1))
        draws.append(100 * (ca - cb) / cb)
    d = np.concatenate(draws)
    return {"ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
            "P_improve": float((d < 0).mean()), "mean": float(d.mean())}


def sign_test(diffs):
    d = [x for x in diffs if x != 0]
    n = len(d); k = sum(1 for x in d if x > 0)
    if n == 0:
        return {"n": 0, "k_pos": 0, "p_two_sided": None}
    p = sum(comb(n, i) for i in range(0, n + 1)
            if abs(i - n / 2) >= abs(k - n / 2)) / 2 ** n
    return {"n": n, "k_pos": k, "p_two_sided": float(min(1.0, p))}


def episode_analysis(pa_mean, pb_mean, ep_len=30):
    """Worst-window loss per non-overlapping episode for two policies."""
    n = len(pa_mean)
    eps = [(i, min(i + ep_len, n)) for i in range(0, n, ep_len)]
    rows = []
    for (s, e) in eps:
        la = -np.min(pa_mean[s:e]); lb = -np.min(pb_mean[s:e])
        rows.append({"start_idx": s, "end_idx": e, "worst_loss_a": float(la),
                     "worst_loss_b": float(lb), "diff": float(la - lb)})
    return rows, sign_test([r["diff"] for r in rows])


def main():
    st = json.loads(SRC.read_text())
    rng = np.random.default_rng(RNG)
    report = {"source": str(SRC.relative_to(H.THESIS)), "B": B, "rng_seed": RNG, "cells": {}}
    md = ["# E8: statistical robustness of the crisis cells (original artefacts)\n"]
    for mk, cells in st.items():
        if mk == "meta":
            continue
        tk = H.MARKETS[mk]["ticker"]
        for cell, models in cells.items():
            s0, s1 = H.DEV_CELLS[cell]
            import pandas as pd
            closes_df = None
            H.cached_close(tk, s0, s1)
            f = H.DATA_DIR / f"{tk.replace('^', 'IDX_')}_{s0}_{s1}.csv"
            closes_df = pd.read_csv(f, index_col=0)
            dates = list(closes_df.index)
            pnl = {m: {s: np.asarray(v["pnl"]) for s, v in sd.items()} for m, sd in models.items()}
            n = len(next(iter(pnl["LSTM"].values())))
            seeds = sorted(pnl["LSTM"], key=int)
            lstm_mean = np.mean([pnl["LSTM"][s] for s in seeds], axis=0)
            bs = pnl["BS"][seeds[0]]
            thr = np.percentile(lstm_mean, 5)
            tail_idx = np.where(lstm_mean <= thr)[0].tolist()
            thr_b = np.percentile(bs, 5)
            tail_idx_bs = np.where(bs <= thr_b)[0].tolist()
            entry = {
                "n_windows": n, "n_tail_windows_in_cvar95": n_tail(n),
                "nonoverlapping_30d_spans": n // 30 + (1 if n % 30 else 0),
                "first_window_start": dates[0], "last_window_start": dates[n - 1],
                "LSTM_seedmean_tail_window_starts": [dates[i] for i in tail_idx],
                "BS_tail_window_starts": [dates[i] for i in tail_idx_bs],
                "cvar_per_seed": {m: {s: cvar95(pnl[m][s]) for s in pnl[m]} for m in ["LSTM", "RSE", "BS"] if m in pnl},
            }
            # block-length sensitivity, LSTM vs BS
            sens = {}
            for L in [1, 2, 3, 5, 8, 10, 15, 20, 30]:
                sens[str(L)] = paired_boot(pnl["LSTM"], {s: bs for s in seeds}, L, rng)
                sens[str(L)]["effective_L"] = max(1, min(L, n))
                sens[str(L)]["n_blocks"] = int(np.ceil(n / max(1, min(L, n))))
            entry["block_length_sensitivity_LSTM_vs_BS"] = sens
            # seed-only spread (no window resampling)
            per_seed = [100 * (cvar95(pnl["LSTM"][s]) - cvar95(bs)) / cvar95(bs) for s in seeds]
            entry["seed_only_dCVaR_pct"] = {"values": per_seed, "min": min(per_seed), "max": max(per_seed)}
            # RSE vs LSTM likewise (the paper's headline architectural effect)
            if "RSE" in pnl:
                entry["RSE_vs_LSTM_block_sensitivity"] = {
                    str(L): paired_boot(pnl["RSE"], pnl["LSTM"], L, rng) for L in [3, 30]}
            # episode-level analysis
            rows, sg = episode_analysis(lstm_mean, bs)
            for r in rows:
                r["start_date"] = dates[r["start_idx"]]
            entry["episodes_LSTM_vs_BS"] = rows
            entry["episode_sign_test_LSTM_worse_than_BS"] = sg
            report["cells"][f"{mk}/{cell}"] = entry
            md.append(f"## {mk} {cell}: n={n}, tail windows in CVaR95={n_tail(n)}, "
                      f"non-overlapping 30d spans={entry['nonoverlapping_30d_spans']}")
            md.append(f"- LSTM tail-window starts: {', '.join(entry['LSTM_seedmean_tail_window_starts'][:8])}"
                      + (" ..." if len(tail_idx) > 8 else ""))
            md.append(f"- seed-only dCVaR% LSTM vs BS: {', '.join(f'{v:+.1f}' for v in per_seed)}")
            md.append("- block-length sensitivity (L: CI, P_improve): " + "; ".join(
                f"L={k}->{v['effective_L']} [{v['ci95'][0]:+.0f},{v['ci95'][1]:+.0f}] P={v['P_improve']:.2f}"
                for k, v in sens.items()))
            md.append(f"- episode sign test (LSTM worst-window loss > BS): {sg['k_pos']}/{sg['n']} episodes, p={sg['p_two_sided']}")
            if "RSE" in pnl:
                r3, r30 = entry["RSE_vs_LSTM_block_sensitivity"]["3"], entry["RSE_vs_LSTM_block_sensitivity"]["30"]
                md.append(f"- RSE vs LSTM: L=3 [{r3['ci95'][0]:+.1f},{r3['ci95'][1]:+.1f}] P={r3['P_improve']:.2f}; "
                          f"L=30 [{r30['ci95'][0]:+.1f},{r30['ci95'][1]:+.1f}] P={r30['P_improve']:.2f}")
            md.append("")
    (OUT / "e8_stat_robustness.json").write_text(json.dumps(report, indent=1))
    (OUT / "e8_stat_robustness.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
