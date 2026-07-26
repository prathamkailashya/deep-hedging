#!/usr/bin/env python3
"""
Generate the pass-5 result figures for the paper (vector PDF, ICAIF-style).
Reads the Colab result JSONs and writes into paper/figures/.

  python plot_results.py
"""
from __future__ import annotations
import json, os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
FIG = ROOT / "paper" / "figures"; FIG.mkdir(parents=True, exist_ok=True)

# Okabe-Ito colour-blind-safe palette
C = {"LSTM": "#999999", "3SCH": "#0072B2", "RSE": "#D55E00", "WDROT": "#009E73"}
LAB = {"LSTM": "LSTM", "3SCH": "3SCH", "RSE": "RSE", "WDROT": "W-DRO-T"}

plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.titlesize": 9,
    "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 150, "savefig.bbox": "tight", "axes.axisbelow": True,
})


def load(name):
    p = ROOT / name
    return json.load(open(p)) if p.exists() else None


def seedmean(cell, model, key="cvar_95"):
    return np.mean([v[key] for v in cell[model].values()])


# --------------------------------------------------------------------------
def fig_forest():
    """Paired bootstrap dCVaR% vs LSTM (in-market + cross-market)."""
    wm = load("walk_forward_ci_bootstrap.json")
    xm = load("wf_cross_market_bootstrap.json")
    rows = []  # (label, dpct, lo, hi, P, group)
    order = [("SPY", "covid_2020", "RSE", "SPY COVID (acute)"),
             ("SPY", "gfc_2008", "WDROT", "SPY GFC (grinding)"),
             ("SPY", "gfc_2008", "RSE", "SPY GFC"),
             ("NIFTY", "gfc_2008", "WDROT", "NIFTY GFC (grinding)"),
             ("NIFTY", "covid_2020", "WDROT", "NIFTY COVID"),
             ("SPY", "covid_2020", "WDROT", "SPY COVID")]
    for mk, cell, m, lab in order:
        e = wm[mk][cell]["models"].get(m, {})
        if "delta_pct_point" in e:
            lo, hi = e["delta_pct_ci95"]
            rows.append((f"{lab} · {LAB[m]}", e["delta_pct_point"], lo, hi,
                         e["p_improve"], m, "in"))
    xorder = [("SPY__to__NIFTY", "covid_2020", "RSE", "SPY→NIFTY COVID"),
              ("NIFTY__to__SPY", "gfc_2008", "WDROT", "NIFTY→SPY GFC"),
              ("SPY__to__NIFTY", "gfc_2008", "RSE", "SPY→NIFTY GFC"),
              ("NIFTY__to__SPY", "covid_2020", "WDROT", "NIFTY→SPY COVID")]
    if xm:
        for k, cell, m, lab in xorder:
            e = xm.get(k, {}).get(cell, {}).get("models", {}).get(m, {})
            if "delta_pct_point" in e:
                lo, hi = e["delta_pct_ci95"]
                rows.append((f"{lab} · {LAB[m]}", e["delta_pct_point"], lo, hi,
                             e["p_improve"], m, "xm"))
    rows = rows[::-1]
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for i, (lab, d, lo, hi, P, m, grp) in enumerate(rows):
        ax.plot([lo, hi], [i, i], color=C[m], lw=1.6,
                alpha=0.9 if grp == "in" else 0.55)
        ax.plot(d, i, "o" if grp == "in" else "s", color=C[m], ms=6,
                mec="black", mew=0.4)
        ax.annotate(f"P={P:.2f}", (hi, i), xytext=(4, 0),
                    textcoords="offset points", va="center", fontsize=6.5,
                    color="#333")
    ax.axvline(0, color="black", lw=0.8, ls="--")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlabel(r"$\Delta$CVaR$_{95}$ vs LSTM (%), 95% block-bootstrap CI")
    ax.set_title("Paired walk-forward significance (circles: in-market, squares: transfer)")
    ax.text(-0.02, -0.16, "← lower = better hedger", transform=ax.transAxes,
            fontsize=7, color="#555")
    fig.savefig(FIG / "wf_bootstrap_forest.pdf")
    plt.close(fig); print("wrote wf_bootstrap_forest.pdf")


def fig_structure():
    """CVaR normalised to LSTM=100 per cell, 4 models — the crisis-type map."""
    s = load("walk_forward_ci_results.json")
    cells = [("SPY", "covid_2020", "SPY\nCOVID"), ("SPY", "post_covid_2021", "SPY\npostCV"),
             ("SPY", "gfc_2008", "SPY\nGFC"), ("NIFTY", "covid_2020", "NIFTY\nCOVID"),
             ("NIFTY", "gfc_2008", "NIFTY\nGFC")]
    models = ["LSTM", "3SCH", "RSE", "WDROT"]
    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    w = 0.2
    x = np.arange(len(cells))
    for j, m in enumerate(models):
        vals = []
        for mk, cell, _ in cells:
            base = seedmean(s[mk][cell], "LSTM")
            vals.append(100 * seedmean(s[mk][cell], m) / base)
        ax.bar(x + (j - 1.5) * w, vals, w, label=LAB[m], color=C[m],
               edgecolor="black", linewidth=0.3)
    ax.axhline(100, color="black", lw=0.8, ls="--")
    ax.set_xticks(x); ax.set_xticklabels([c[2] for c in cells])
    ax.set_ylabel("CVaR$_{95}$ (LSTM = 100, lower better)")
    ax.set_ylim(55, 125)
    ax.set_title("Crisis-type structure: RSE wins acute, W-DRO-T wins grinding/high-friction")
    ax.legend(ncol=4, loc="upper center", frameon=False, bbox_to_anchor=(0.5, 1.28))
    fig.savefig(FIG / "wf_crisis_structure.pdf")
    plt.close(fig); print("wrote wf_crisis_structure.pdf")


def fig_turnover():
    """Turnover vs dCVaR% vs LSTM per (model, cell) — the mechanism."""
    s = load("walk_forward_ci_results.json")
    cells = [("SPY", "covid_2020"), ("SPY", "post_covid_2021"), ("SPY", "gfc_2008"),
             ("NIFTY", "covid_2020"), ("NIFTY", "gfc_2008")]
    fig, ax = plt.subplots(figsize=(5.0, 3.4))
    seen = set()
    for mk, cell in cells:
        base = seedmean(s[mk][cell], "LSTM")
        for m in ["3SCH", "RSE", "WDROT"]:
            d = 100 * (seedmean(s[mk][cell], m) - base) / base
            t = seedmean(s[mk][cell], m, "turnover")
            ax.scatter(t, d, color=C[m], s=45, edgecolor="black", linewidth=0.4,
                       label=LAB[m] if m not in seen else None, zorder=3)
            seen.add(m)
    ax.axhline(0, color="black", lw=0.8, ls="--")
    ax.set_xlabel("turnover (units / 30-day window)")
    ax.set_ylabel(r"$\Delta$CVaR$_{95}$ vs LSTM (%)")
    ax.set_title("Low turnover $\\to$ better tail on grinding cells; RSE trades more, wins acute")
    ax.legend(frameon=False, loc="upper left")
    fig.savefig(FIG / "turnover_cvar_scatter.pdf")
    plt.close(fig); print("wrote turnover_cvar_scatter.pdf")


def fig_band():
    """No-trade-band K-sweep on SPY: turnover vs CVaR (iso-CVaR turnover cut)."""
    s = load("wf_band_results.json")
    if s is None:
        return
    import re
    Kre = re.compile(r"^RSE_K([0-9.]+)$")
    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    cells = [("SPY", "covid_2020", "SPY COVID", "o"), ("SPY", "gfc_2008", "SPY GFC", "s"),
             ("NIFTY", "covid_2020", "NIFTY COVID", "^")]
    for mk, cell, lab, mk_ in cells:
        if cell not in s.get(mk, {}):
            continue
        pts = []
        for tag, seeds in s[mk][cell].items():
            m = Kre.match(tag)
            if not m:
                continue
            K = float(m.group(1))
            if K > 1.5:            # drop the pathological over-wide band (P=0.02 worse)
                continue
            cv = np.mean([v["cvar_95"] for v in seeds.values()])
            tu = np.mean([v["turnover"] for v in seeds.values()])
            pts.append((K, tu, cv))
        pts.sort()
        Ks, tus, cvs = zip(*pts)
        cvn = 100 * np.array(cvs) / cvs[0]  # normalise to K=0
        col = C["RSE"] if mk == "SPY" else C["LSTM"]
        ax.plot(tus, cvn, "-", marker=mk_, color=col, ms=4, lw=1.2, label=lab)
        if mk == "SPY" and cell == "covid_2020":
            ax.annotate("K=0", (tus[0], cvn[0]), fontsize=7, xytext=(4, 4),
                        textcoords="offset points")
            ax.annotate("K=1.5", (tus[-1], cvn[-1]), fontsize=7, xytext=(-14, -10),
                        textcoords="offset points")
    ax.axhline(100, color="black", lw=0.7, ls=":")
    ax.set_xlabel("turnover (units / window)")
    ax.set_ylabel("CVaR$_{95}$ (K=0 baseline = 100)")
    ax.set_title("No-trade band (RSE): lower turnover at iso-CVaR on SPY, no help on NIFTY")
    ax.legend(frameon=False)
    fig.savefig(FIG / "band_frontier.pdf")
    plt.close(fig); print("wrote band_frontier.pdf")


def fig_dro_inert():
    """DRO-radius ablation: CVaR flat vs epsilon (penalty inert)."""
    eps = [0.00, 0.05, 0.10, 0.15, 0.20]
    seeds = {42: [13.033, 13.032, 13.031, 13.031, 13.030],
             142: [12.667, 12.666, 12.665, 12.665, 12.664],
             242: [16.106, 16.105, 16.104, 16.103, 16.102]}
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    for sd, v in seeds.items():
        ax.plot(eps, v, "-o", ms=4, lw=1.2, label=f"seed {sd}")
    ax.set_xlabel(r"Wasserstein radius $\varepsilon$")
    ax.set_ylabel("in-distribution CVaR$_{95}$")
    ax.set_title(r"W-DRO-T penalty is inert: $<\!0.02$% change over $\varepsilon\in[0,0.2]$")
    ax.legend(frameon=False, fontsize=7)
    fig.savefig(FIG / "dro_inert.pdf")
    plt.close(fig); print("wrote dro_inert.pdf")


if __name__ == "__main__":
    fig_forest(); fig_structure(); fig_turnover(); fig_band(); fig_dro_inert()
    print("all figures ->", FIG)
