#!/usr/bin/env python3
"""Figures for the ICAIF submission.

Three figures, each earning its page:
  fig1_frontier.pdf  risk--cost frontier under deployment (reference idiom)
  fig2_tails.pdf     hedged P&L distributions with the CVaR tail shaded
  fig3_forest.pdf    paired block-bootstrap CIs against the LSTM baseline

Palette matches the project's existing risk--cost frontier figure (tab10).
"""
from __future__ import annotations
import json, re
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]   # repository root
FIG = ROOT / "paper" / "figures"

# tab10, matching the project's existing frontier figure
C = {"LSTM": "#1F77B4",    # blue   - baseline
     "3SCH":  "#2CA02C",    # green
     "WDROT": "#D62728",    # red
     "RSE":   "#E1A81E",    # gold/yellow
     "BS":    "#111111"}    # black  - classical control
LAB = {"LSTM": "LSTM", "3SCH": "3SCH", "RSE": "RSE", "WDROT": "W-DRO-T",
       "BS": r"BS-$\Delta$ (control)"}
CALM, SPAN = "#d62728", "#2ca02c"     # problem / fix

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "font.size": 9, "axes.labelsize": 9.5, "axes.titlesize": 10,
    "legend.fontsize": 8.5, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "axes.edgecolor": "#444444", "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "grid.color": "#CCCCCC", "grid.linewidth": 0.6, "grid.alpha": 0.7,
    "legend.frameon": True, "legend.framealpha": 0.95,
    "legend.edgecolor": "#BBBBBB", "legend.borderpad": 0.5,
    "figure.dpi": 400, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "axes.axisbelow": True,
})

S = json.load(open(ROOT / "results" / "ood" / "wf_with_classical.json"))
R = json.load(open(ROOT / "results" / "coverage" / "wf_sim2real_results.json"))
BL = json.load(open(ROOT / "results" / "ood" / "walk_forward_ci_bootstrap.json"))
XM = json.load(open(ROOT / "results" / "transfer" / "wf_cross_market_bootstrap.json"))

CELLS = [("SPY", "covid_2020", "SPY COVID"),
         ("SPY", "post_covid_2021", "SPY 2021"),
         ("SPY", "gfc_2008", "SPY GFC"),
         ("NIFTY", "covid_2020", "NIFTY COVID"),
         ("NIFTY", "gfc_2008", "NIFTY GFC")]
NETS = ["LSTM", "3SCH", "RSE", "WDROT"]


def mean_of(d, mk, c, m, k):
    return float(np.mean([x[k] for x in d[mk][c][m].values()]))


def pooled_pnl(d, mk, c, m):
    """P&L pooled across seeds -- used only for the DENSITY (shape)."""
    return np.concatenate([np.asarray(x["pnl"], float) for x in d[mk][c][m].values()])


def protocol_stats(d, mk, c, m):
    """CVaR_95 and the 5% threshold computed exactly as the paper's protocol
    does: per seed, then averaged across seeds. Pooling seeds and recomputing
    would give a different number, because CVaR is a nonlinear tail functional."""
    cv, q5 = [], []
    for v in d[mk][c][m].values():
        x = np.asarray(v["pnl"], float)
        t = np.percentile(x, 5)
        q5.append(t)
        cv.append(-np.mean(x[x <= t]))
    return float(np.mean(cv)), float(np.mean(q5))


# ---------------------------------------------------------------- Figure 1
def fig_frontier():
    """Risk--cost frontier: one point per (model, cell, seed)."""
    fig, ax = plt.subplots(figsize=(5.6, 3.45))
    ax.grid(zorder=0)
    seen = set()
    for mk, c, _ in CELLS:
        base = mean_of(S, mk, c, "LSTM", "cvar_95")
        for m in NETS + ["BS"]:
            for v in S[mk][c][m].values():
                ax.scatter(v["turnover"], 100 * v["cvar_95"] / base,
                           s=44 if m == "BS" else 32, color=C[m],
                           marker="s" if m == "BS" else "o",
                           edgecolor="white", linewidth=0.45, alpha=0.72,
                           label=LAB[m] if m not in seen else None, zorder=3)
                seen.add(m)
    ax.axhline(100, color="#666666", lw=0.9, ls=(0, (5, 3)), zorder=2)
    ax.annotate("LSTM baseline", xy=(0.012, 100), xycoords=("axes fraction", "data"),
                xytext=(0, 4), textcoords="offset points", ha="left",
                fontsize=7.8, color="#666666")
    ax.set_xlabel(r"turnover   $\sum_k |\delta_k - \delta_{k-1}|$   per window")
    ax.set_ylabel(r"CVaR$_{95}$   (LSTM baseline $= 100$)")
    ax.set_title("Risk--cost frontier under deployment", loc="left",
                 color="#222222")
    ax.legend(loc="upper right", ncol=1, borderaxespad=0.6)
    ax.set_ylim(52, 148)
    fig.savefig(FIG / "fig1_frontier.pdf"); plt.close(fig)
    print("fig1_frontier.pdf")


# ---------------------------------------------------------------- Figure 2
def cvar_curve(d, mk, c, m, alphas):
    """CVaR_alpha per seed, then averaged across seeds -- the paper's protocol.
    Exact (no smoothing), so the curve passes through the Table 2 value at
    alpha = 0.95 by construction."""
    out = []
    for a in alphas:
        per = []
        for v in d[mk][c][m].values():
            x = np.asarray(v["pnl"], float)
            thr = np.percentile(x, 100 * (1 - a))
            per.append(-np.mean(x[x <= thr]))
        out.append(np.mean(per))
    return np.asarray(out)


def fig_tails():
    """Tail profile: CVaR_alpha across the confidence level, for the three
    proposed architectures against the LSTM baseline. Shows the result is not
    an artefact of fixing alpha = 0.95."""
    panels = [("SPY", "covid_2020", "(a)  SPY COVID 2020 — acute crash", "RSE"),
              ("SPY", "gfc_2008", "(b)  SPY GFC 2007–09 — grinding crisis", "WDROT")]
    order = ["LSTM", "3SCH", "WDROT", "RSE"]
    alphas = np.linspace(0.90, 0.99, 19)
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.9))
    for ax, (mk, c, title, winner) in zip(axes, panels):
        ax.grid(zorder=0)
        for m in order:
            y = cvar_curve(S, mk, c, m, alphas)
            focal = m in ("LSTM", winner)
            ax.plot(alphas, y, color=C[m], lw=2.2 if focal else 1.3,
                    ls="-" if focal else (0, (4, 2)), alpha=1.0 if focal else 0.75,
                    zorder=5 if focal else 3,
                    label=LAB[m] + (" (baseline)" if m == "LSTM" else ""))
            if focal:                              # mark the value reported in Table 2
                y95 = float(cvar_curve(S, mk, c, m, [0.95])[0])
                ax.plot(0.95, y95, "o", color=C[m], ms=6.5, mec="white", mew=1.0,
                        zorder=7)
                ax.annotate(f"{y95:.1f}", (0.95, y95), xytext=(8, 0),
                            textcoords="offset points", ha="left", va="center",
                            fontsize=8, color=C[m],
                            bbox=dict(boxstyle="round,pad=0.18", fc="white",
                                      ec="none", alpha=0.9), zorder=8)
        ax.axvline(0.95, color="#7A7A7A", lw=0.9, ls=(0, (3, 3)), zorder=2)
        ax.annotate(r"$\alpha=0.95$", xy=(0.9485, 0.97),
                    xycoords=("data", "axes fraction"), fontsize=8,
                    color="#555555", ha="right", va="top")
        ax.set_xlabel(r"confidence level $\alpha$")
        ax.set_title(title, fontsize=9.5, loc="left", color="#222222")
        ax.set_xlim(0.90, 0.99)
        ax.set_ylabel(r"CVaR$_{\alpha}$")
    axes[0].set_ylabel(r"CVaR$_{\alpha}$   (lower is better)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.5, -0.07), handletextpad=0.6, columnspacing=2.0)
    fig.tight_layout(w_pad=1.9)
    fig.savefig(FIG / "fig2_tails.pdf"); plt.close(fig)
    print("fig2_tails.pdf")


# ---------------------------------------------------------------- Figure 3
def fig_forest():
    """Paired bootstrap CIs against the LSTM baseline.
    Colour = architecture (as in Figs 1-2); marker = in-market vs transfer."""
    # Cell labels carry the architecture: two rows can share a cell and are
    # otherwise distinguishable only by colour.
    inm = [("SPY", "covid_2020", "RSE", "SPY COVID"),
           ("SPY", "gfc_2008", "WDROT", "SPY GFC"),
           ("SPY", "gfc_2008", "RSE", "SPY GFC"),
           ("NIFTY", "gfc_2008", "WDROT", "NIFTY GFC"),
           ("SPY", "covid_2020", "WDROT", "SPY COVID")]
    xfr = [("SPY__to__NIFTY", "covid_2020", "RSE", "SPY \u2192 NIFTY COVID"),
           ("NIFTY__to__SPY", "gfc_2008", "WDROT", "NIFTY \u2192 SPY GFC"),
           ("NIFTY__to__SPY", "gfc_2008", "RSE", "NIFTY \u2192 SPY GFC")]
    inm = [(a, b, m, f"{lab}  \u00b7 {LAB[m]}") for a, b, m, lab in inm]
    xfr = [(a, b, m, f"{lab}  \u00b7 {LAB[m]}") for a, b, m, lab in xfr]
    rows = []
    for mk, c, m, lab in inm:
        e = BL[mk][c]["models"][m]
        rows.append((lab, m, e["delta_pct_point"], *e["delta_pct_ci95"],
                     e["p_improve"], 0))
    for k, c, m, lab in xfr:
        e = XM[k][c]["models"][m]
        rows.append((lab, m, e["delta_pct_point"], *e["delta_pct_ci95"],
                     e["p_improve"], 1))
    rows = rows[::-1]

    fig, ax = plt.subplots(figsize=(7.1, 3.0))
    ax.grid(axis="x", zorder=0)
    for i, (cell, m, d, lo, hi, P, grp) in enumerate(rows):
        ax.plot([lo, hi], [i, i], color=C[m], lw=2.3, zorder=3,
                solid_capstyle="round", alpha=0.9)
        ax.plot(d, i, "o" if grp == 0 else "s", color=C[m], ms=7,
                mec="white", mew=1.0, zorder=4)
        ax.annotate(f"{P:.2f}", (1.005, i), xycoords=("axes fraction", "data"),
                    va="center", ha="left", fontsize=8.5, color="#333333",
                    annotation_clip=False)
    ax.axvline(0, color="#111111", lw=1.2, zorder=5)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows], fontsize=9, color="#222222")
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel(r"$\Delta$CVaR$_{95}$ against the LSTM baseline (%),"
                  "   95% block-bootstrap CI")
    ax.set_xlim(-52, 72)
    ax.set_ylim(-0.75, len(rows) - 0.15)

    n_tr = sum(1 for r in rows if r[6] == 1)
    ax.axhline(n_tr - 0.5, color="#C4C4C4", lw=0.9, zorder=2)
    ax.annotate(r"$P$(improve)", xy=(1.005, len(rows) - 0.35),
                xycoords=("axes fraction", "data"), fontsize=8.5,
                color="#333333", ha="left", annotation_clip=False)
    ax.annotate("better than baseline  \u2190", xy=(-4, len(rows) - 0.35),
                fontsize=8.5, color="#555555", ha="right")
    ax.annotate("\u2192  worse", xy=(4, len(rows) - 0.35), fontsize=8.5,
                color="#555555")

    arch = [plt.Line2D([], [], marker="o", ls="-", lw=2.3, ms=7, color=C[m],
                       mec="white", mew=1.0, label=LAB[m]) for m in ("RSE", "WDROT")]
    shp = [plt.Line2D([], [], marker=mk_, ls="", ms=7, color="#9A9A9A",
                      mec="white", mew=1.0, label=t)
           for mk_, t in [("o", "in-market"), ("s", "cross-market")]]
    l1 = ax.legend(handles=arch, loc="upper right", bbox_to_anchor=(1.0, 0.99),
                   title="architecture", fontsize=8.5, title_fontsize=8.5,
                   borderaxespad=0.4)
    l1.get_title().set_color("#333333")
    ax.add_artist(l1)
    l2 = ax.legend(handles=shp, loc="upper right", bbox_to_anchor=(0.735, 0.99),
                   title="evaluation", fontsize=8.5, title_fontsize=8.5,
                   borderaxespad=0.4)
    l2.get_title().set_color("#333333")
    fig.savefig(FIG / "fig3_forest.pdf"); plt.close(fig)
    print("fig3_forest.pdf")


if __name__ == "__main__":
    fig_frontier(); fig_tails(); fig_forest()
