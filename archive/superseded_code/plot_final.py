#!/usr/bin/env python3
"""Figures for the ICAIF submission.

Baseline is the LSTM deep hedger (Buehler/Kozyra); BS-delta appears only as a
classical control. Fig 1: training-regime coverage. Fig 2: paired bootstrap
vs the LSTM baseline. Fig 3: risk-cost frontier + no-trade band.
"""
from __future__ import annotations
import json, re
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
FIG = ROOT / "paper" / "figures"; FIG.mkdir(parents=True, exist_ok=True)

C = {"BS": "#23282B", "BS_band": "#8A9AA5", "LSTM": "#B9BEC2", "3SCH": "#5E7C94",
     "RSE": "#B5714C", "WDROT": "#5F8C7D",
     "calm": "#B9BEC2", "span": "#4E6E81"}
LAB = {"LSTM": "LSTM", "3SCH": "3SCH", "RSE": "RSE", "WDROT": "W-DRO-T",
       "BS": r"BS-$\Delta$ (control)", "BS_band": r"BS-$\Delta$+band"}

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "legend.fontsize": 7.2, "xtick.labelsize": 7.2, "ytick.labelsize": 7.2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#4A4A4A", "axes.linewidth": 0.6,
    "xtick.color": "#4A4A4A", "ytick.color": "#4A4A4A",
    "grid.color": "#DDDDDD", "grid.linewidth": 0.5,
    "figure.dpi": 300, "savefig.bbox": "tight", "axes.axisbelow": True})

S = json.load(open(ROOT / "wf_with_classical.json"))
R = json.load(open(ROOT / "wf_sim2real_results.json"))
BL = json.load(open(ROOT / "walk_forward_ci_bootstrap.json"))   # ref = LSTM
XM = json.load(open(ROOT / "wf_cross_market_bootstrap.json"))   # ref = LSTM
BAND = json.load(open(ROOT / "wf_band_results.json"))

CELLS = [("SPY", "covid_2020", "SPY COVID\nacute"),
         ("SPY", "post_covid_2021", "SPY 2021\ncalm"),
         ("SPY", "gfc_2008", "SPY GFC\ngrinding"),
         ("NIFTY", "covid_2020", "NIFTY COVID\nacute"),
         ("NIFTY", "gfc_2008", "NIFTY GFC\ngrinding")]


def sm(d, mk, c, m, k="cvar_95"):
    return float(np.mean([v[k] for v in d[mk][c][m].values()]))


def fig1():
    """Coverage: calm-only vs regime-spanning training, deployed on real crises.
    Everything normalised to the calm-trained LSTM baseline (=100)."""
    fig, ax = plt.subplots(figsize=(7.0, 2.5))
    ax.grid(axis="y", zorder=0)
    x = np.arange(len(CELLS)); w = 0.26
    calm, span, ctrl = [], [], []
    for mk, c, _ in CELLS:
        base = sm(S, mk, c, "LSTM")
        calm.append(100.0)
        span.append(100 * sm(R, f"{mk}_spanning", c, "LSTM_sim") / base)
        ctrl.append(100 * sm(S, mk, c, "BS") / base)
    ax.bar(x - w/2, calm, w, label="LSTM, calm-only training",
           color=C["calm"], edgecolor="#2F2F2F", linewidth=0.35, zorder=3)
    ax.bar(x + w/2, span, w, label="LSTM, regime-spanning training",
           color=C["span"], edgecolor="#2F2F2F", linewidth=0.35, zorder=3)
    for xi, v in enumerate(ctrl):
        ax.hlines(v, xi - 0.42, xi + 0.42, color=C["BS"], lw=1.1, zorder=5,
                  label=r"BS-$\Delta$ control" if xi == 0 else None)
    for xi, (a, b) in enumerate(zip(calm, span)):
        ax.annotate(f"{b-a:+.0f}%", (xi + w/2, b), xytext=(0, 3),
                    textcoords="offset points", ha="center", fontsize=6.8,
                    color="#2F4858")
    ax.axhline(100, color="#9A9A9A", lw=0.7, ls=":", zorder=2)
    ax.set_xticks(x); ax.set_xticklabels([c[2] for c in CELLS])
    ax.set_ylabel(r"CVaR$_{95}$ (calm-trained LSTM = 100)")
    ax.set_ylim(0, 130)
    ax.legend(frameon=False, ncol=3, loc="lower center", handlelength=1.5)
    fig.savefig(FIG / "fig1_coverage.pdf"); plt.close(fig)
    print("wrote fig1_coverage.pdf")


def fig2():
    """Paired bootstrap vs the LSTM baseline: in-market (circles) + transfer (squares)."""
    rows = []
    inm = [("SPY", "covid_2020", "RSE", "SPY COVID (acute)"),
           ("SPY", "gfc_2008", "RSE", "SPY GFC (grinding)"),
           ("SPY", "gfc_2008", "WDROT", "SPY GFC (grinding)"),
           ("NIFTY", "gfc_2008", "WDROT", "NIFTY GFC (grinding)"),
           ("SPY", "covid_2020", "WDROT", "SPY COVID (acute)")]
    for mk, c, m, lab in inm:
        e = BL[mk][c]["models"][m]; lo, hi = e["delta_pct_ci95"]
        rows.append((f"{lab}  ·  {LAB[m]}", e["delta_pct_point"], lo, hi,
                     e["p_improve"], m, "o"))
    xm = [("SPY__to__NIFTY", "covid_2020", "RSE", "SPY→NIFTY COVID"),
          ("NIFTY__to__SPY", "gfc_2008", "WDROT", "NIFTY→SPY GFC"),
          ("NIFTY__to__SPY", "gfc_2008", "RSE", "NIFTY→SPY GFC")]
    for k, c, m, lab in xm:
        e = XM[k][c]["models"][m]; lo, hi = e["delta_pct_ci95"]
        rows.append((f"{lab}  ·  {LAB[m]}", e["delta_pct_point"], lo, hi,
                     e["p_improve"], m, "s"))
    rows = rows[::-1]
    fig, ax = plt.subplots(figsize=(7.0, 2.8))
    ax.grid(axis="x", zorder=0)
    ax.axvspan(-50, 0, color="#F2F5F3", zorder=0)
    for i, (lab, d, lo, hi, P, m, mkr) in enumerate(rows):
        ax.plot([lo, hi], [i, i], color=C[m], lw=1.5, zorder=3,
                solid_capstyle="round")
        ax.plot(d, i, mkr, color=C[m], ms=5.2, mec="#2F2F2F", mew=0.4, zorder=4)
        ax.annotate(f"$P$={P:.2f}", (hi, i), xytext=(5, 0),
                    textcoords="offset points", va="center", fontsize=6.6,
                    color="#4A4A4A")
    ax.axvline(0, color="#23282B", lw=0.9, zorder=5)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlabel(r"$\Delta$CVaR$_{95}$ versus the LSTM deep-hedging baseline (%), "
                  "95% block-bootstrap CI")
    ax.set_title("← better than LSTM            worse than LSTM →",
                 fontsize=7.2, color="#4A4A4A", pad=4)
    ax.set_xlim(-50, 70)
    fig.savefig(FIG / "fig2_forest_vs_lstm.pdf"); plt.close(fig)
    print("wrote fig2_forest_vs_lstm.pdf")


def fig3():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.6))
    a1.grid(zorder=0); seen = set()
    for mk, c, _ in CELLS:
        base = sm(S, mk, c, "LSTM")
        for m in ["LSTM", "3SCH", "RSE", "WDROT", "BS"]:
            y = 100 * sm(S, mk, c, m) / base
            t = sm(S, mk, c, m, "turnover")
            mkr = "s" if m == "BS" else "o"
            a1.scatter(t, y, color=C[m], s=36, marker=mkr, edgecolor="#2F2F2F",
                       linewidth=0.35, label=LAB[m] if m not in seen else None,
                       zorder=3)
            seen.add(m)
    a1.axhline(100, color="#9A9A9A", lw=0.8, ls=":", zorder=4)
    a1.set_xlabel("turnover (units per 30-day window)")
    a1.set_ylabel(r"CVaR$_{95}$ (LSTM = 100)")
    a1.set_title("(a) Risk--cost frontier under deployment", loc="left")
    a1.legend(frameon=False, ncol=2, fontsize=6.6, handlelength=1.1)

    a2.grid(zorder=0)
    Kre = re.compile(r"^RSE_K([0-9.]+)$")
    for mk, cell, lab, col, mkr in [("SPY", "covid_2020", "SPY COVID", "#2F4858", "o"),
                                    ("SPY", "gfc_2008", "SPY GFC", "#6E8CA0", "s"),
                                    ("NIFTY", "gfc_2008", "NIFTY GFC", "#AFC3D0", "^")]:
        pts = []
        for tag, seeds in BAND.get(mk, {}).get(cell, {}).items():
            g = Kre.match(tag)
            if not g or float(g.group(1)) > 1.5:
                continue
            pts.append((float(g.group(1)),
                        np.mean([v["turnover"] for v in seeds.values()]),
                        np.mean([v["cvar_95"] for v in seeds.values()])))
        if not pts:
            continue
        pts.sort(); _, tu, cv = zip(*pts)
        a2.plot(tu, 100 * np.array(cv) / cv[0], "-", marker=mkr, color=col,
                ms=3.6, lw=1.1, label=lab, mec="#2F2F2F", mew=0.3, zorder=3)
    a2.axhline(100, color="#23282B", lw=0.8, ls=":", zorder=4)
    a2.set_xlabel("turnover (units per window)")
    a2.set_ylabel(r"CVaR$_{95}$ (no band = 100)")
    a2.set_title("(b) No-trade band applied to RSE", loc="left")
    a2.legend(frameon=False, fontsize=6.8, handlelength=1.4)
    fig.tight_layout(w_pad=2.0)
    fig.savefig(FIG / "fig3_frontier.pdf"); plt.close(fig)
    print("wrote fig3_frontier.pdf")


if __name__ == "__main__":
    fig1(); fig2(); fig3()
