#!/usr/bin/env python3
"""Does one scalar — how often a deployed policy acts outside its training
support — predict how far it lands above the recalibrating classical control?

The manuscript argues that deployment risk in deep hedging is a training-support
problem. That argument is qualitative unless the support distance is measured.
This script measures it, on every (training measure, deployment cell) pair for
which a result exists, and regresses degradation on it.

Support statistic (pre-specified, parameter-free).  Every policy reads the same
trailing 20-day realised volatility feature, built by the identical routine on
real and simulated paths.  Let RV_train be the pooled set of that feature's
values over the training measure and RV_deploy the same over the deployment
cell.  Define

    s = Pr[ RV_deploy > max(RV_train) ],

the fraction of deployment decision times at which the policy is asked to act
on a volatility it never saw in training.  s = 0 means the cell lies inside the
training support; s -> 1 means it lies almost entirely outside it.

Degradation is measured against the per-cell classical control, which absorbs
the cell's intrinsic difficulty and makes cells comparable:

    y = 100 * (CVaR_policy - CVaR_control) / CVaR_control.

Decision times t < 2 are dropped: with no in-window history the RV estimate
degenerates to the 0.05 clip floor and carries no information about the regime.

Usage:  python analysis/support_distance.py [--figure]
Output: results/support/support_distance.json   (+ paper/figures/fig4_support.pdf)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "hedgers"))
sys.path.insert(0, str(ROOT / "experiments"))

import walk_forward_backtest as wf          # noqa: E402
import wf_sim2real as s2r                   # noqa: E402

R = ROOT / "results"
OUT = R / "support" / "support_distance.json"

RV_IDX = 2          # feature index of trailing realised volatility
T_MIN = 2           # drop degenerate decision times


def rv_pool(features: np.ndarray) -> np.ndarray:
    """Pooled trailing-RV values a policy actually acts on."""
    return np.asarray(features[:, T_MIN:, RV_IDX]).ravel()


def rv_real(ticker: str, start: str, end: str) -> np.ndarray:
    closes = wf.fetch_close(ticker, start, end)
    return rv_pool(wf.make_windows(closes)["features"].numpy())


def rv_spanning(seed: int, r: float, lo: float, hi: float,
                n_paths: int = 8000) -> np.ndarray:
    paths = s2r.simulate_regime_spanning(n_paths, seed, r, vol_lo=lo, vol_hi=hi)
    feats, _, _ = s2r.features_real_layout(paths)
    return rv_pool(feats.numpy())


def outside_support(rv_train: np.ndarray, rv_deploy: np.ndarray) -> float:
    return float(np.mean(rv_deploy > rv_train.max()))


def load(rel: str):
    return json.loads((R / rel).read_text())


def mean_cvar(node) -> float:
    return float(np.mean([node[s]["cvar_95"] for s in node]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--figure", action="store_true", help="also write fig4_support.pdf")
    args = ap.parse_args()

    W = load("ood/wf_with_classical.json")
    S = load("coverage/wf_sim2real_results.json")
    X = load("transfer/wf_cross_market_results.json")
    RT = load("retraining/wf_rolling_retrain.json")

    CELLS = {"SPY": ["covid_2020", "post_covid_2021", "gfc_2008"],
             "NIFTY": ["covid_2020", "gfc_2008"]}
    NICE = {"covid_2020": "COVID", "post_covid_2021": "2021", "gfc_2008": "GFC",
            "gfc_h1": "GFC pre-Lehman", "gfc_h2": "GFC Lehman yr"}

    # ---- deployment-cell volatility, and the control level, per cell --------
    dep_rv, ctrl = {}, {}
    for mkt, cells in CELLS.items():
        cfg = wf.WINDOWS[mkt]
        for c in cells:
            a, b = cfg["tests"][c]
            dep_rv[(mkt, c)] = rv_real(cfg["ticker"], a, b)
            ctrl[(mkt, c)] = mean_cvar(W[mkt][c]["BS"])

    # ---- training supports -------------------------------------------------
    calm_rv = {mkt: rv_real(wf.WINDOWS[mkt]["ticker"], *wf.WINDOWS[mkt]["train"])
               for mkt in CELLS}
    span_rv = rv_spanning(42, 0.05, 0.15, 0.80)

    rows = []

    def add(arm, mkt, cell, model, rv_train, cvar, ctrl_lvl, note=""):
        s = outside_support(rv_train, dep_rv[(mkt, cell)])
        rows.append({
            "arm": arm, "market": mkt, "cell": cell, "cell_label": NICE[cell],
            "model": model, "outside_support": s,
            "cvar": cvar, "control": ctrl_lvl,
            "degradation_pct": 100.0 * (cvar - ctrl_lvl) / ctrl_lvl,
            "train_rv_max": float(rv_train.max()),
            "deploy_rv_median": float(np.median(dep_rv[(mkt, cell)])),
            "note": note,
        })

    # (a) calm-trained, every architecture, in market
    for mkt, cells in CELLS.items():
        for c in cells:
            for m in ("LSTM", "3SCH", "RSE", "WDROT"):
                add("calm", mkt, c, m, calm_rv[mkt],
                    mean_cvar(W[mkt][c][m]), ctrl[(mkt, c)])

    # (b) regime-spanning simulator, same cells (support widened by design)
    for mkt, cells in CELLS.items():
        for c in cells:
            node = S.get(f"{mkt}_spanning", {}).get(c, {})
            for m, lab in (("LSTM_sim", "LSTM"), ("RSE_sim", "RSE")):
                if m in node:
                    add("spanning", mkt, c, lab, span_rv,
                        mean_cvar(node[m]), ctrl[(mkt, c)])

    # (c) cross-market transfer: support comes from the OTHER market's calm window
    for src, dst in (("SPY", "NIFTY"), ("NIFTY", "SPY")):
        key = f"{src}__to__{dst}"
        for c in X.get(key, {}):
            if (dst, c) not in ctrl:
                continue
            for m in ("LSTM", "3SCH", "RSE", "WDROT"):
                if m in X[key][c]:
                    add("transfer", dst, c, m, calm_rv[src],
                        mean_cvar(X[key][c][m]), ctrl[(dst, c)],
                        note=f"trained on {src}")

    # (d) rolling retrain: each refit carries the support of its own window
    cfg = wf.WINDOWS["SPY"]
    RETRAIN_CELLS = {"covid_2020": ("2020-02-01", "2020-04-30"),
                     "gfc_h1": ("2007-07-01", "2008-06-30"),
                     "gfc_h2": ("2008-07-01", "2009-06-30")}
    REFIT_TRAIN = {"covid_2020": ("2017-02-01", "2020-01-31"),
                   "gfc_h1": ("2004-07-01", "2007-06-30"),
                   "gfc_h2": ("2005-07-01", "2008-06-30")}
    for c, (a, b) in RETRAIN_CELLS.items():
        if c not in RT["SPY"]:
            continue
        dep_rv[("SPY", c)] = rv_real(cfg["ticker"], a, b)
        ctrl[("SPY", c)] = mean_cvar(RT["SPY"][c]["BS"])
        NICE.setdefault(c, c)
        add("frozen-calm", "SPY", c, "LSTM", calm_rv["SPY"],
            mean_cvar(RT["SPY"][c]["LSTM"]), ctrl[("SPY", c)],
            note="rolling-retrain arm, frozen")
        ra, rb = REFIT_TRAIN[c]
        add("refit", "SPY", c, "LSTM", rv_real(cfg["ticker"], ra, rb),
            mean_cvar(RT["SPY"][c]["LSTM_refit"]), ctrl[("SPY", c)],
            note=f"refit on {ra}..{rb}")

    # ---- the law -----------------------------------------------------------
    x = np.array([r["outside_support"] for r in rows])
    y = np.array([r["degradation_pct"] for r in rows])
    n = len(rows)

    def pearson(a, b):
        return float(np.corrcoef(a, b)[0, 1])

    def spearman(a, b):
        ra = np.argsort(np.argsort(a)).astype(float)
        rb = np.argsort(np.argsort(b)).astype(float)
        return pearson(ra, rb)

    slope, intercept = np.polyfit(x, y, 1)
    resid = y - (slope * x + intercept)
    r2 = 1.0 - float(resid.var() / y.var())
    # two-sided p for Pearson r via the t transform
    r = pearson(x, y)
    t = r * math.sqrt((n - 2) / max(1e-12, 1 - r * r))
    try:
        from scipy import stats
        p = float(2 * stats.t.sf(abs(t), n - 2))
        p_spear = float(stats.spearmanr(x, y).pvalue)
    except Exception:
        p = p_spear = float("nan")

    # leave-one-arm-out: is the law an artefact of any single experimental arm?
    loo = {}
    for arm in sorted({r_["arm"] for r_ in rows}):
        keep = np.array([r_["arm"] != arm for r_ in rows])
        if keep.sum() > 3:
            loo[f"without_{arm}"] = {
                "n": int(keep.sum()),
                "pearson_r": pearson(x[keep], y[keep]),
                "spearman_rho": spearman(x[keep], y[keep]),
            }

    out = {
        "meta": {
            "script": "analysis/support_distance.py",
            "statistic": "s = Pr[RV_deploy > max(RV_train)], trailing 20-day "
                         "realised volatility, decision times t >= 2",
            "degradation": "100 * (CVaR_policy - CVaR_control) / CVaR_control, "
                           "control = per-cell recalibrating BS-delta",
            "n_pairs": n,
        },
        "fit": {
            "pearson_r": r, "r_squared": r2, "p_value": p,
            "spearman_rho": spearman(x, y), "spearman_p": p_spear,
            "slope_pct_per_unit_s": float(slope), "intercept_pct": float(intercept),
        },
        "leave_one_arm_out": loo,
        "rows": sorted(rows, key=lambda d: d["outside_support"]),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2))

    print(f"n = {n} (training measure, deployment cell, architecture) triples")
    print(f"Pearson  r = {r:+.3f}   R^2 = {r2:.3f}   p = {p:.2e}")
    print(f"Spearman rho = {out['fit']['spearman_rho']:+.3f}  p = {p_spear:.2e}")
    print(f"slope = {slope:+.1f}%% degradation per unit of outside-support mass")
    print("\nleave-one-arm-out:")
    for k, v in loo.items():
        print(f"  {k:22s} n={v['n']:3d}  r={v['pearson_r']:+.3f}  rho={v['spearman_rho']:+.3f}")
    print(f"\n{'arm':13s} {'cell':22s} {'model':6s} {'s':>6s} {'degr%':>8s}")
    for d in out["rows"]:
        print(f"{d['arm']:13s} {d['market']+' '+d['cell_label']:22s} "
              f"{d['model']:6s} {d['outside_support']:6.3f} {d['degradation_pct']:+8.1f}")

    if args.figure:
        make_figure(out)
    return 0


def make_figure(out: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "cm", "font.size": 9, "axes.labelsize": 9.5,
        "legend.fontsize": 8, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "axes.edgecolor": "#444444", "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "grid.color": "#CCCCCC", "grid.linewidth": 0.6, "grid.alpha": 0.7,
        "figure.dpi": 400, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "axes.axisbelow": True,
    })
    STY = {"calm":        ("#D62728", "o", "calm real window"),
           "frozen-calm": ("#D62728", "o", None),
           "spanning":    ("#2CA02C", "s", "regime-spanning simulator"),
           "transfer":    ("#1F77B4", "^", "other market's calm window"),
           "refit":       ("#9467BD", "D", "trailing 3-year refit")}
    rows = out["rows"]
    fig, ax = plt.subplots(figsize=(3.4, 2.7))
    ax.grid(True)
    ax.axhline(0, color="#111111", lw=1.0, zorder=2)
    x = np.array([r["outside_support"] for r in rows])
    y = np.array([r["degradation_pct"] for r in rows])
    xs = np.linspace(0, max(x.max(), 0.01), 100)
    f = out["fit"]
    ax.plot(xs, f["slope_pct_per_unit_s"] * xs + f["intercept_pct"],
            color="#555555", lw=1.2, ls="--", zorder=3)
    seen = set()
    for r_ in rows:
        col, mk, lab = STY[r_["arm"]]
        show = lab if lab and lab not in seen else None
        if show:
            seen.add(lab)
        ax.plot(r_["outside_support"], r_["degradation_pct"], mk, color=col,
                ms=4.5, alpha=0.85, mew=0.4, mec="white", label=show, zorder=4)
    ax.set_xlabel(r"outside-support mass $s$")
    ax.set_ylabel("CVaR$_{95}$ above control (\\%)")
    ax.text(0.03, 0.95, f"$R^2={f['r_squared']:.2f}$, $n={out['meta']['n_pairs']}$",
            transform=ax.transAxes, va="top", fontsize=8.5)
    ax.legend(loc="lower right", frameon=True, framealpha=0.95,
              edgecolor="#BBBBBB", handletextpad=0.4, borderpad=0.4)
    fig.savefig(ROOT / "paper" / "figures" / "fig4_support.pdf")
    plt.close(fig)
    print("\nfig4_support.pdf")


if __name__ == "__main__":
    sys.exit(main())
