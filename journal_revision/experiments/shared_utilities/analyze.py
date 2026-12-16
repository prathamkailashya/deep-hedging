#!/usr/bin/env python3
"""
Aggregation and inference for the revision experiments (E1, E2, E2b, E4, E5, E6).

Conventions (identical for every table in the revised manuscript):
  * CVaR95 of TC-inclusive P&L, original estimator (mean of P&L <= 5th pct).
  * 'rel' = seed-mean CVaR95 / CVaR95_BS - 1, in percent (BS = classical control
    on the identical windows; deterministic).
  * dispersion: across-seed s.d. (ddof=0) of the per-seed rel.
  * paired comparisons A vs B (same seeds, same windows):
      - per-seed dCVaR% = 100 (CVaR_A,s - CVaR_B,s)/CVaR_B,s, summarised by the
        seed mean, and an exact sign count over seeds;
      - for cells with >= 8 non-overlapping 30-day spans only: paired circular
        block bootstrap with L = 30 (whole windows), B = 2000, pooled over
        seeds (reported as interval and P* = Pr*(dCVaR < 0), a bootstrap
        quantity, not a p-value);
      - acute cells (n < 60 windows, one episode): no window-level interval.
  * cross-cell replication: exact two-sided sign test over cells.
"""
from __future__ import annotations

import glob
import json
import sys
from math import comb
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import harness as H  # noqa: E402

REV = H.REV
RAW = REV / "results" / "raw"
PROC = REV / "results" / "processed"
PROC.mkdir(parents=True, exist_ok=True)
SEEDS5 = ["42", "142", "242", "342", "442"]
DEV_CELLS = [("SPY", "covid_2020"), ("SPY", "post_covid_2021"), ("SPY", "gfc_2008"),
             ("NIFTY", "covid_2020"), ("NIFTY", "gfc_2008")]
CELL_LABEL = {("SPY", "covid_2020"): "SPY COVID", ("SPY", "post_covid_2021"): "SPY 2021",
              ("SPY", "gfc_2008"): "SPY GFC", ("NIFTY", "covid_2020"): "NIFTY COVID",
              ("NIFTY", "gfc_2008"): "NIFTY GFC"}
_BS = {}


def cvar95(x):
    x = np.asarray(x, float)
    return float(-x[x <= np.percentile(x, 5)].mean())


def bs_metrics(market, cell, period=None):
    key = (market, cell)
    if key not in _BS:
        s, e = period if period else H.DEV_CELLS[cell]
        _BS[key] = H.evaluate(H.BSDelta(), market, s, e)
    return _BS[key]


def sign_test(k, n):
    if n == 0:
        return None
    return float(min(1.0, sum(comb(n, i) for i in range(n + 1)
                              if abs(i - n / 2) >= abs(k - n / 2)) / 2 ** n))


def cbb_dcvar(pa: dict, pb: dict, L=30, B=2000, seed=12345):
    rng = np.random.default_rng(seed)
    draws = []
    for s in sorted(set(pa) & set(pb), key=int):
        a, b = np.asarray(pa[s], float), np.asarray(pb[s], float)
        n = len(a); L_ = min(L, n); nb = int(np.ceil(n / L_))
        st = rng.integers(0, n, size=(B, nb))
        idx = ((st[:, :, None] + np.arange(L_)[None, None, :]) % n).reshape(B, nb * L_)[:, :n]
        A, Bm = a[idx], b[idx]
        ta = np.percentile(A, 5, axis=1, keepdims=True); tb = np.percentile(Bm, 5, axis=1, keepdims=True)
        ca = -(np.where(A <= ta, A, 0).sum(1) / (A <= ta).sum(1))
        cb = -(np.where(Bm <= tb, Bm, 0).sum(1) / (Bm <= tb).sum(1))
        draws.append(100 * (ca - cb) / cb)
    d = np.concatenate(draws)
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))], float((d < 0).mean())


def load_factorial():
    """arm -> market -> cell -> seed -> metrics"""
    out = {}
    for f in glob.glob(str(RAW / "measure_factorial" / "*.json")):
        d = json.loads(Path(f).read_text())
        for c, m in d["cells"].items():
            out.setdefault(d["arm"], {}).setdefault(d["market"], {}).setdefault(c, {})[str(d["seed"])] = m
    return out


def summarise_arm(arm_d, market, cell, bs_cvar):
    seeds = arm_d.get(market, {}).get(cell, {})
    if not seeds:
        return None
    rel = [100 * (seeds[s]["cvar_95"] / bs_cvar - 1) for s in seeds]
    cv = [seeds[s]["cvar_95"] for s in seeds]
    to = [seeds[s]["turnover"] for s in seeds]
    return {"n_seeds": len(seeds), "cvar_mean": float(np.mean(cv)), "cvar_sd": float(np.std(cv)),
            "rel_mean": float(100 * (np.mean(cv) / bs_cvar - 1)), "rel_sd": float(np.std(rel)),
            "turnover_mean": float(np.mean(to))}


def paired(arm_a, arm_b, market, cell, n_windows):
    """Per-seed difference in PERCENTAGE POINTS OF THE CONTROL'S CVaR:
    100 (CVaR_A,s - CVaR_B,s) / CVaR_BS. Well defined even when CVaR_B is near
    zero or negative (which happens for some n=24 policies)."""
    A = arm_a.get(market, {}).get(cell, {}); Bd = arm_b.get(market, {}).get(cell, {})
    common = sorted(set(A) & set(Bd), key=int)
    if not common:
        return None
    ref = bs_metrics(market, cell)["cvar_95"]
    per = [100 * (A[s]["cvar_95"] - Bd[s]["cvar_95"]) / ref for s in common]
    k = sum(1 for x in per if x < 0)
    out = {"seeds": len(common), "dcvar_seed_mean": float(np.mean(per)),
           "dcvar_seed_sd": float(np.std(per)), "seeds_A_better": k,
           "seed_sign_p": sign_test(k, len(common))}
    if n_windows >= 8 * 30:
        ci, P = cbb_dcvar({s: A[s]["pnl"] for s in common}, {s: Bd[s]["pnl"] for s in common})
        out.update({"cbb_L30_ci95": ci, "cbb_L30_Pstar": P})
    else:
        out.update({"cbb_L30_ci95": None, "cbb_L30_Pstar": None,
                    "note": "single-episode cell: no window-level interval"})
    return out


def analyze_factorial():
    F = load_factorial()
    bs = {k: bs_metrics(*k) for k in DEV_CELLS}
    nwin = {k: bs[k]["n_windows"] for k in DEV_CELLS}
    summ = {arm: {f"{mk}/{c}": summarise_arm(F[arm], mk, c, bs[(mk, c)]["cvar_95"])
                  for (mk, c) in DEV_CELLS} for arm in F}
    for arm in summ:
        vals = [v["rel_mean"] for v in summ[arm].values() if v]
        summ[arm]["_mean_rel_over_cells"] = float(np.mean(vals)) if len(vals) == 5 else None
    comps = {}

    def comp(a, b, tag):
        if a in F and b in F:
            comps[tag] = {f"{mk}/{c}": paired(F[a], F[b], mk, c, nwin[(mk, c)]) for (mk, c) in DEV_CELLS}
            ks = [v["dcvar_seed_mean"] < 0 for v in comps[tag].values() if v]
            comps[tag]["_cells_A_better"] = f"{sum(ks)}/{len(ks)}"
            comps[tag]["_cell_sign_p"] = sign_test(sum(ks), len(ks))

    for hi in ["0.20", "0.30", "1.10"]:
        comp(f"H{hi}_n40000", f"H{hi}_n722", f"E1 n40000 vs n722 (sigma_max={hi})")
        comp(f"H{hi}_n722", f"H{hi}_n24", f"E1 n722 vs n24 (sigma_max={hi})")
        comp(f"H{hi}_n3000", f"H{hi}_n722", f"E1 n3000 vs n722 (sigma_max={hi})")
    for n in ["24", "96", "722", "3000", "40000"]:
        comp(f"H0.30_n{n}", f"H1.10_n{n}", f"E1 narrow(0.30) vs wide(1.10) at n={n}")
        comp(f"H0.20_n{n}", f"H1.10_n{n}", f"E1 narrow(0.20) vs wide(1.10) at n={n}")
    comp("H0.30_n722", "R1norm_n722", "E2 Heston(0.30) vs real stride-1, n=722")
    comp("H0.20_n722", "R1norm_n722", "E2 Heston(0.20) vs real stride-1, n=722")
    comp("B1_n722", "R1norm_n722", "E2 iid-bootstrap vs real stride-1, n=722")
    comp("B10_n722", "R1norm_n722", "E2 block-bootstrap(10) vs real stride-1, n=722")
    comp("B1_n722", "B10_n722", "E2 iid vs block(10) bootstrap, n=722")
    comp("B1_n40000", "B10_n40000", "E2 iid vs block(10) bootstrap, n=40000")
    comp("B1_n40000", "B1_n722", "E2 iid bootstrap n40000 vs n722")
    comp("R1norm_n722", "R1raw_n722", "E2 real normalised vs real raw units")
    comp("B1_n722_tcdep", "R1norm_n722_tcdep", "E13 iid bootstrap vs real, deployment friction")
    comp("H0.30_n40000_tcdep", "R1norm_n722_tcdep", "E13 Heston vs real, deployment friction")
    comp("H0.30_n40000_tcdep", "H1.10_n40000_tcdep", "E13 narrow vs wide, deployment friction")
    comp("R1norm_n722", "R30norm_n24", "E2 real stride-1 vs stride-30")
    comp("B1_n24", "R30norm_n24", "E2 iid bootstrap vs real stride-30, n=24")
    comp("H0.30_n24", "R30norm_n24", "E2 Heston(0.30) vs real stride-30, n=24")
    comp("H0.30_n40000", "R1norm_n722", "E2 Heston(0.30) n40000 vs real stride-1")
    for U in ["600", "7800"]:
        comp(f"H0.30_n722_U{U}", f"R1norm_n722_U{U}", f"E2b Heston(0.30) n722 vs real, U={U}")
        comp(f"H0.30_n40000_U{U}", f"R1norm_n722_U{U}", f"E2b Heston(0.30) n40000 vs real, U={U}")
        comp(f"H0.30_n40000_U{U}", f"H0.30_n722_U{U}", f"E2b Heston(0.30) n40000 vs n722, U={U}")
    for ps in ["xi0.8", "xi0.1", "rho-0.3", "kappa5", "thetafix"]:
        comp(f"H0.30_n40000_{ps}", f"H1.10_n40000_{ps}", f"E4 narrow vs wide, {ps}")
    out = {"bs_control": {f"{mk}/{c}": {"cvar_95": bs[(mk, c)]["cvar_95"],
                                        "turnover": bs[(mk, c)]["turnover"],
                                        "n_windows": nwin[(mk, c)]} for (mk, c) in DEV_CELLS},
           "arms": summ, "comparisons": comps}
    (PROC / "factorial_summary.json").write_text(json.dumps(out, indent=1))
    return out


def tail_diversity():
    """Distinct non-overlapping episodes among the worst 5% of training paths
    under the BS-delta hedge (normalised units, 10 bps), per training measure."""
    import torch
    res = {}
    for mk in ["SPY", "NIFTY"]:
        cfg = H.MARKETS[mk]
        closes = H.cached_close(cfg["ticker"], *H.TRAIN_PERIOD)
        arms = {"real stride 1": H.real_window_paths(closes, 1),
                "real stride 30": H.real_window_paths(closes, 30),
                "iid bootstrap n=722": H.bootstrap_paths(closes, 722, 1, 42),
                "Heston [0.15,0.30] n=722": H.heston_paths(722, 42, cfg["r"], 0.15, 0.30)}
        res[mk] = {}
        for name, P in arms.items():
            Pn = H.normalise_paths(P)
            f, p, y = H.s2r.features_real_layout(Pn)
            d = f[..., 4]
            pnl = H._pnl(d, p, y, 0.001).numpy()
            thr = np.percentile(pnl, 5)
            tail = np.where(pnl <= thr)[0]
            if name.startswith("real stride 1"):
                eps = 1 + int(np.sum(np.diff(np.sort(tail)) > 30))
            else:
                eps = len(tail)  # disjoint or independent paths
            ann_vol = float(np.std(np.diff(np.log(Pn), axis=1)) * np.sqrt(252))
            res[mk][name] = {"n_paths": int(len(P)), "n_tail_paths": int(len(tail)),
                             "distinct_tail_episodes": int(eps), "ann_vol": ann_vol}
    (PROC / "tail_diversity.json").write_text(json.dumps(res, indent=1))
    return res


def analyze_rse():
    fs = sorted(glob.glob(str(RAW / "rse_decomposition" / "*.json")))
    rows, gates = {}, {}
    for f in fs:
        d = json.loads(Path(f).read_text())
        mk, sd = d["market"], str(d["seed"])
        for c, ms in d["cells"].items():
            for m, v in ms.items():
                rows.setdefault(m, {}).setdefault(mk, {}).setdefault(c, {})[sd] = v
        for c, g in d["gate"].items():
            gates.setdefault(f"{mk}/{c}", []).append({
                "seed": sd, "spearman_w_vs_rv": g["spearman_weight_vs_trailing_rv"],
                "weight_range": g["weight_range_across_windows"],
                "regime_entropy": g["regime_entropy_mean"],
                "mean_w": np.mean(g["weights_mean_by_window"], axis=0).tolist()})
    bs = {k: bs_metrics(*k) for k in DEV_CELLS}
    nwin = {k: bs[k]["n_windows"] for k in DEV_CELLS}
    summ = {m: {f"{mk}/{c}": summarise_arm(rows[m], mk, c, bs[(mk, c)]["cvar_95"]) for (mk, c) in DEV_CELLS}
            for m in rows}
    comps = {}
    for a, b in [("RSE", "LSTM_orig"), ("RSE", "RSE_uniform"), ("RSE", "RSE_constw"),
                 ("RSE_lstm", "RSE"), ("LSTM_cvar50", "LSTM_orig"), ("3SCH_50", "LSTM_orig"),
                 ("RSE_lstm", "LSTM_cvar50"), ("LSTM_orig", "BS")]:
        if a in rows and (b in rows or b == "BS"):
            if b == "BS":
                Bd = {mk: {c: {s: bs[(mk, c)] for s in SEEDS5} for (m2, c) in DEV_CELLS if m2 == mk} for mk in ["SPY", "NIFTY"]}
            else:
                Bd = rows[b]
            comps[f"{a} vs {b}"] = {f"{mk}/{c}": paired(rows[a], Bd, mk, c, nwin[(mk, c)]) for (mk, c) in DEV_CELLS}
    out = {"arms": summ, "comparisons": comps, "gate": gates}
    (PROC / "rse_decomposition_summary.json").write_text(json.dumps(out, indent=1))
    return out


def analyze_effective_pathcount():
    """E14: path count n* of an i.i.d. bootstrap of the calm returns whose
    out-of-period CVaR equals that of the overlapping real-window policy
    (log-linear interpolation of seed-mean relative CVaR on the n grid)."""
    F = load_factorial()
    ns = [24, 48, 96, 192, 384, 722, 40000]
    out = {}
    for (mk, c) in DEV_CELLS:
        b = bs_metrics(mk, c)["cvar_95"]
        real = summarise_arm(F["R1norm_n722"], mk, c, b)["rel_mean"]
        curve = [summarise_arm(F[f"B1_n{n}"], mk, c, b)["rel_mean"] for n in ns]
        nstar = None
        for i in range(len(ns) - 1):
            if curve[i] >= real >= curve[i + 1]:
                x0, x1 = np.log(ns[i]), np.log(ns[i + 1])
                nstar = float(np.exp(x0 + (real - curve[i]) * (x1 - x0) / (curve[i + 1] - curve[i])))
                break
        out[f"{mk}/{c}"] = {"real_rel": real, "bootstrap_curve": dict(zip(map(str, ns), curve)), "n_star": nstar}
    (PROC / "effective_pathcount.json").write_text(json.dumps(out, indent=1))
    return out


def analyze_heldout():
    """E5: held-out cells. Unit of replication = cell (primary: new periods) and,
    conservatively, calendar period (cells in the same period are dependent)."""
    hd = RAW / "heldout"
    sel = json.loads((hd / "selection.json").read_text())
    star = f"sim_star_{sel['sigma_max_star']:.2f}"
    arms = ["calm_real", star, "sim_wide_1.10"]
    labels = ["calm real", rf"Heston $[0.15,{sel['sigma_max_star']:.2f}]$", r"Heston $[0.15,1.10]$"]
    bs = json.loads((hd / "bs_control.json").read_text())
    runs = {}
    for f in glob.glob(str(hd / "*__*__*.json")):
        d = json.loads(Path(f).read_text())
        for c, m in d["cells"].items():
            runs.setdefault((d["market"], c), {}).setdefault(d["arm"], {})[str(d["seed"])] = m
    sys.path.insert(0, str(REV / "experiments" / "new_experiment_03"))
    import run_heldout_validation as E5
    out = {"selection": sel, "arms": arms, "arm_labels": labels, "cells": {}, "cells_order": []}
    for mk in E5.MARKETS:
        for c, (s, e) in E5.cells_for(mk).items():
            if (mk, c) not in runs or mk not in bs or c not in bs[mk]:
                continue
            closes = H.cached_close(H.MARKETS[mk]["ticker"], s, e)
            rv = float(np.std(np.diff(np.log(closes))) * np.sqrt(252) * 100)
            b = bs[mk][c]["cvar_95"]
            R = runs[(mk, c)]
            rel = {}
            for a in arms:
                if a in R:
                    v = [R[a][sd]["cvar_95"] for sd in R[a]]
                    rel[a] = {"mean": float(100 * (np.mean(v) / b - 1)),
                              "sd": float(np.std([100 * (x / b - 1) for x in v])), "n_seeds": len(v),
                              "cvar_mean": float(np.mean(v))}
            if len(rel) < 3:
                continue
            key = f"{mk}/{c}"
            per = {}
            for (a, bb, tag) in [(star, "calm_real", "star_vs_real"), (star, "sim_wide_1.10", "star_vs_wide"),
                                 ("calm_real", "BS", "real_vs_BS")]:
                A = R[a]; seeds = sorted(A, key=int)
                if bb == "BS":
                    per[tag] = sum(1 for sd in seeds if A[sd]["cvar_95"] < b)
                else:
                    per[tag] = sum(1 for sd in seeds if sd in R[bb] and A[sd]["cvar_95"] < R[bb][sd]["cvar_95"])
            out["cells"][key] = {"label": f"{mk} {c.replace('_', ' ')}", "market": mk, "period": c,
                                 "category": "new period" if c in E5.NEW_PERIODS else "new market, dev period",
                                 "n_windows": bs[mk][c]["n_windows"], "rv_ann": rv, "rel": rel,
                                 "seeds_first_better": per}
            out["cells_order"].append(key)
    tests = {}
    for cat in ["new period", "new market, dev period", "all"]:
        keys = [k for k in out["cells_order"] if cat == "all" or out["cells"][k]["category"] == cat]
        def wins(a, bb, keys=keys):
            w = 0
            for k in keys:
                r = out["cells"][k]["rel"]
                ra = r[a]["mean"]; rb = 0.0 if bb == "BS" else r[bb]["mean"]
                w += ra < rb
            return w
        T = {"H5a star beats calm real": wins(star, "calm_real"),
             "H5b star beats wide": wins(star, "sim_wide_1.10"),
             "star beats BS control": wins(star, "BS"),
             "calm real beats BS control": wins("calm_real", "BS")}
        hv = [k for k in keys if out["cells"][k]["rv_ann"] > 30]
        T["H5c calm real worse than BS on cells with RV>30%"] = sum(
            out["cells"][k]["rel"]["calm_real"]["mean"] > 0 for k in hv)
        tests[cat] = {name: {"wins": v, "n": (len(hv) if name.startswith("H5c") else len(keys)),
                             "sign_p": sign_test(v, len(hv) if name.startswith("H5c") else len(keys))}
                      for name, v in T.items()}
    # conservative: one unit per calendar period (majority across markets)
    per_period = {}
    for c in sorted({out["cells"][k]["period"] for k in out["cells_order"]}):
        ks = [k for k in out["cells_order"] if out["cells"][k]["period"] == c]
        per_period[c] = {"n_markets": len(ks),
                         "star_beats_real": sum(out["cells"][k]["rel"][star]["mean"] < out["cells"][k]["rel"]["calm_real"]["mean"] for k in ks),
                         "star_beats_wide": sum(out["cells"][k]["rel"][star]["mean"] < out["cells"][k]["rel"]["sim_wide_1.10"]["mean"] for k in ks)}
    out["tests"] = tests; out["per_period"] = per_period
    (PROC / "heldout_summary.json").write_text(json.dumps(out, indent=1))
    return out


def analyze_dro():
    """E9b: correctly scaled first-order Wasserstein penalty, eps > 0 vs eps = 0."""
    rows = {}
    shares = {}
    for f in glob.glob(str(RAW / "dro_corrected" / "*.json")):
        d = json.loads(Path(f).read_text())
        arm = f"eps{d['eps']:g}"
        shares.setdefault(arm, []).append(d["penalty_share_mean"])
        for c, m in d["cells"].items():
            rows.setdefault(arm, {}).setdefault(d["market"], {}).setdefault(c, {})[str(d["seed"])] = m
    bs = {k: bs_metrics(*k) for k in DEV_CELLS}
    nwin = {k: bs[k]["n_windows"] for k in DEV_CELLS}
    out = {"arms": {a: {f"{mk}/{c}": summarise_arm(rows[a], mk, c, bs[(mk, c)]["cvar_95"]) for (mk, c) in DEV_CELLS}
                    for a in rows},
           "penalty_share": {a: float(np.mean(v)) for a, v in shares.items()}, "comparisons": {}}
    for a in ["eps0.02", "eps0.1"]:
        if a in rows and "eps0" in rows:
            cmp = {f"{mk}/{c}": paired(rows[a], rows["eps0"], mk, c, nwin[(mk, c)]) for (mk, c) in DEV_CELLS}
            ks = [v["dcvar_seed_mean"] < 0 for v in cmp.values() if v]
            cmp["_cells_A_better"] = f"{sum(ks)}/{len(ks)}"
            out["comparisons"][f"{a} vs eps0"] = cmp
    (PROC / "dro_corrected_summary.json").write_text(json.dumps(out, indent=1))
    return out


def analyze_generality():
    """E10 (semi-recurrent MLP, ATM call) and E11 (LSTM, 95% OTM put). Paired
    differences in points of each cell's control CVaR (the control is the
    payoff-specific BS delta stored with every run)."""
    R = {}
    for f in glob.glob(str(RAW / "generality_matched" / "*.json")):
        d = json.loads(Path(f).read_text())
        for c, m in d["cells"].items():
            R.setdefault(d["exp"], {}).setdefault(d["arm"], {}).setdefault(f"{d['market']}/{c}", {})[str(d["seed"])] = m
    out = {}
    for e, arms in R.items():
        o = {"arms": {}, "comparisons": {}}
        for a, cells in arms.items():
            o["arms"][a] = {}
            for k, seeds in cells.items():
                bs = next(iter(seeds.values()))["bs_control"]
                rel = [100 * (v["cvar_95"] / bs - 1) for v in seeds.values()]
                o["arms"][a][k] = {"rel_mean": float(100 * (np.mean([v["cvar_95"] for v in seeds.values()]) / bs - 1)),
                                   "rel_sd": float(np.std(rel)), "n_seeds": len(rel)}
        for A_, B_ in [("B1_n722", "R1norm_n722"), ("H0.30_n722", "R1norm_n722"), ("H0.30_n722", "H0.30_n24"),
                       ("H0.30_n40000", "H1.10_n40000"), ("H0.30_n40000", "H0.30_n722")]:
            if A_ not in arms or B_ not in arms:
                continue          # E15 has only the support-sweep arms
            cmp = {}
            for k in arms[A_]:
                a_, b_ = arms[A_][k], arms[B_][k]
                bs = next(iter(a_.values()))["bs_control"]
                sd = sorted(set(a_) & set(b_), key=int)
                per = [100 * (a_[x]["cvar_95"] - b_[x]["cvar_95"]) / bs for x in sd]
                cmp[k] = {"dcvar_seed_mean": float(np.mean(per)), "seeds_A_better": sum(x < 0 for x in per), "seeds": len(sd)}
            ks = [v["dcvar_seed_mean"] < 0 for v in cmp.values()]
            cmp["_cells_A_better"] = f"{sum(ks)}/{len(ks)}"
            cmp["_pairs_A_better"] = f"{sum(v['seeds_A_better'] for kk, v in cmp.items() if not kk.startswith('_'))}/{sum(v['seeds'] for kk, v in cmp.items() if not kk.startswith('_'))}"
            o["comparisons"][f"{A_} vs {B_}"] = cmp
        out[e] = o
    (PROC / "generality_matched_summary.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("generality", "all") and (RAW / "generality_matched").exists():
        analyze_generality()
    if what in ("dro", "all") and (RAW / "dro_corrected").exists():
        analyze_dro()
    if what in ("e14", "all"):
        analyze_effective_pathcount()
    if what in ("heldout", "all") and (RAW / "heldout" / "selection.json").exists():
        analyze_heldout()
    if what in ("factorial", "all"):
        analyze_factorial()
    if what in ("tail", "all"):
        print(json.dumps(tail_diversity(), indent=1))
    if what in ("rse", "all"):
        analyze_rse()
