#!/usr/bin/env python3
"""
Figures for the revised manuscript. Reads only results/processed/*.json,
results/statistical_analysis/*.json and raw gate traces; writes PDFs to
results/figures/ and copies them to manuscript/figures/.

Style: white surface, validated categorical palette (blue, orange, aqua,
yellow; checked with the dataviz validator), and a secondary encoding
(marker + line style) for every series so the figures survive grayscale
printing. One y-axis per panel; recessive grid; legends always present for
>= 2 series.
"""
from __future__ import annotations

import glob
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
REV = HERE.parents[1]
PROC = REV / "results" / "processed"
STAT = REV / "results" / "statistical_analysis"
FIG = REV / "results" / "figures"
MFIG = REV / "manuscript" / "figures"
FIG.mkdir(parents=True, exist_ok=True); MFIG.mkdir(parents=True, exist_ok=True)

C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
MK = ["o", "s", "^", "D", "v"]
LS = ["-", "--", "-.", ":", (0, (5, 1))]
INK, INK2, GRID = "#1f1f1e", "#5f5e58", "#e4e3de"
CELLS = ["SPY/covid_2020", "SPY/post_covid_2021", "SPY/gfc_2008", "NIFTY/covid_2020", "NIFTY/gfc_2008"]
LAB = {"SPY/covid_2020": "SPY COVID (1 episode)", "SPY/post_covid_2021": "SPY 2021",
       "SPY/gfc_2008": "SPY GFC", "NIFTY/covid_2020": "NIFTY COVID (1 episode)",
       "NIFTY/gfc_2008": "NIFTY GFC"}

plt.rcParams.update({
    "font.family": "serif", "font.size": 8.5, "axes.titlesize": 8.5, "axes.labelsize": 8.5,
    "legend.fontsize": 7.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 1.6, "lines.markersize": 4.5,
    "savefig.dpi": 600, "pdf.fonttype": 42,
})


def save(fig, name):
    p = FIG / f"{name}.pdf"
    fig.savefig(p, bbox_inches="tight")
    shutil.copy(p, MFIG / p.name)
    plt.close(fig)
    print("wrote", p.name)


def zero_line(ax):
    ax.axhline(0, color=INK, lw=0.8, zorder=1)


# --------------------------------------------------------------------------
def fig_episodes():
    """E8: worst-window loss per non-overlapping episode, calm-trained LSTM vs control."""
    d = json.loads((STAT / "e8_stat_robustness.json").read_text())["cells"]
    keys = ["SPY/gfc_2008", "NIFTY/gfc_2008", "SPY/post_covid_2021"]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.5))
    for ax, k in zip(axes, keys):
        eps = d[k]["episodes_LSTM_vs_BS"]
        x = np.arange(len(eps))
        a = [e["worst_loss_a"] for e in eps]; b = [e["worst_loss_b"] for e in eps]
        ax.plot(x, b, color=C[1], ls="--", marker="s", label="classical control")
        ax.plot(x, a, color=C[0], ls="-", marker="o", label="LSTM (calm real window)")
        ax.set_xticks(x[::3]); ax.set_xticklabels([eps[i]["start_date"][:7] for i in x[::3]], rotation=40, ha="right")
        st = d[k]["episode_sign_test_LSTM_worse_than_BS"]
        ax.set_title(f"{LAB[k]}\nLSTM worse in {st['k_pos']} of {st['n']} episodes")
        ax.set_ylabel("worst-window loss")
    axes[0].legend(frameon=False, loc="upper left")
    fig.tight_layout()
    save(fig, "fig_episodes")


def fig_pathcount():
    """E1: CVaR relative to control vs number of training paths, per support."""
    s = json.loads((PROC / "factorial_summary.json").read_text())["arms"]
    ns = [24, 96, 722, 3000, 40000]
    fig, axes = plt.subplots(1, 5, figsize=(7.2, 2.2), sharex=True)
    for ax, k in zip(axes, CELLS):
        for j, hi in enumerate(["0.20", "0.30", "1.10"]):
            m, e, xs = [], [], []
            for n in ns:
                v = s.get(f"H{hi}_n{n}", {}).get(k)
                if v:
                    xs.append(n); m.append(v["rel_mean"]); e.append(v["rel_sd"])
            if xs:
                ax.errorbar(xs, m, yerr=e, color=C[j], ls=LS[j], marker=MK[j], capsize=1.5,
                            elinewidth=0.7, label=fr"$\sigma_{{\max}}={hi}$")
        rr = s.get("R1norm_n722", {}).get(k)
        if rr:
            ax.errorbar([722], [rr["rel_mean"]], yerr=[rr["rel_sd"]], color=INK, marker="x",
                        ls="none", capsize=1.5, elinewidth=0.7, label="calm real windows")
        zero_line(ax); ax.set_xscale("log"); ax.set_title(LAB[k])
        ax.set_xticks([24, 722, 40000]); ax.set_xticklabels(["24", "722", "40k"])
        ax.set_xlabel("training paths $n$")
    axes[0].set_ylabel("CVaR$_{95}$ vs control (%)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(w_pad=0.6, rect=(0, 0.06, 1, 1))
    save(fig, "fig_pathcount")


def fig_measures():
    """E2: matched-optimisation comparison of training measures."""
    s = json.loads((PROC / "factorial_summary.json").read_text())["arms"]
    rows = [("R1raw_n722", "real stride 1, raw price units"),
            ("R1norm_n722", "real stride 1 ($n$=722)"),
            ("R30norm_n24", "real stride 30 ($n$=24)"),
            ("B10_n722", "block bootstrap $B$=10, $n$=722"),
            ("B1_n24", "i.i.d. bootstrap, $n$=24"),
            ("B1_n722", "i.i.d. bootstrap, $n$=722"),
            ("B1_n40000", "i.i.d. bootstrap, $n$=40k"),
            ("H0.30_n722", "Heston, vol. 0.15–0.30, $n$=722"),
            ("H0.30_n40000", "Heston, vol. 0.15–0.30, $n$=40k"),
            ("H1.10_n40000", "Heston, vol. 0.15–1.10, $n$=40k")]
    rows = [r for r in rows if r[0] in s]
    fig, axes = plt.subplots(1, 5, figsize=(7.2, 2.9), sharey=True)
    y = np.arange(len(rows))[::-1]
    for ax, k in zip(axes, CELLS):
        for yi, (arm, _) in zip(y, rows):
            v = s[arm].get(k)
            if not v:
                continue
            col = C[0] if arm.startswith("R") else (C[1] if arm.startswith("B") else C[2])
            mk = "o" if arm.startswith("R") else ("s" if arm.startswith("B") else "^")
            ax.errorbar(v["rel_mean"], yi, xerr=v["rel_sd"], color=col, marker=mk, capsize=1.5, elinewidth=0.7)
        ax.axvline(0, color=INK, lw=0.8); ax.set_title(LAB[k].replace(" (1 episode)", "*"))
        ax.set_xlabel("vs control (%)")
    axes[0].set_yticks(y); axes[0].set_yticklabels([r[1] for r in rows])
    fig.tight_layout(w_pad=0.5)
    save(fig, "fig_measures")


def fig_rse_gate():
    """E6: RSE gate weights over calendar time vs trailing realised volatility."""
    fs = sorted(glob.glob(str(REV / "results" / "raw" / "rse_decomposition" / "SPY__*.json")))
    if not fs:
        return
    import pandas as pd
    sys.path.insert(0, str(HERE)); import harness as H
    cells = [("covid_2020", "SPY COVID"), ("gfc_2008", "SPY GFC")]
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 3.6), sharex="col",
                             gridspec_kw={"height_ratios": [1.3, 1]})
    for j, (cell, lab) in enumerate(cells):
        s0, s1 = H.DEV_CELLS[cell]
        f = H.DATA_DIR / f"SPY_{s0}_{s1}.csv"
        H.cached_close("SPY", s0, s1)
        dates = pd.to_datetime(pd.read_csv(f, index_col=0).index)
        names = None
        for fi, fpath in enumerate(fs):
            d = json.loads(Path(fpath).read_text())
            names = d["expert_order"]
            W = np.array(d["gate"][cell]["weights_by_window_time"])  # [n, T, 3]
            n, T, M = W.shape
            acc = {}
            for i in range(n):
                for t in range(T):
                    acc.setdefault(i + t, []).append(W[i, t])
            idx = sorted(acc)
            wd = np.array([np.mean(acc[k], axis=0) for k in idx])
            for m in range(M):
                axes[0, j].plot(dates[idx], wd[:, m], color=C[m], ls=LS[m], lw=0.9, alpha=0.8,
                                label=(names[m] if fi == 0 else None))
            if fi == 0:
                RV = np.array(d["gate"][cell]["rv_feature_by_window_time"])
                acc2 = {}
                for i in range(n):
                    for t in range(T):
                        acc2.setdefault(i + t, []).append(RV[i, t])
                rv = np.array([np.mean(acc2[k]) for k in idx])
                axes[1, j].plot(dates[idx], rv, color=INK, lw=1.0)
        axes[0, j].set_title(f"{lab}: expert weights (5 seeds)")
        axes[0, j].set_ylim(0, 0.75); axes[0, j].set_ylabel("gate weight")
        axes[1, j].set_ylabel(r"trailing vol. $\hat\sigma_k$")
        import matplotlib.dates as mdates
        axes[1, j].xaxis.set_major_locator(mdates.AutoDateLocator(maxticks=5))
        axes[1, j].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    axes[0, 0].legend(frameon=False, ncol=3, loc="upper left")
    fig.tight_layout()
    save(fig, "fig_rse_gate")


def fig_heldout():
    """E5: held-out cells, relative CVaR of the three frozen comparators."""
    d = json.loads((PROC / "heldout_summary.json").read_text())
    arms, labs = d["arms"], ["calm real windows", "Heston vol. 0.15–0.30 (selected)", "Heston vol. 0.15–1.10"]
    order = d["cells_order"]
    fig, ax = plt.subplots(figsize=(7.0, 6.2))
    y = np.arange(len(order))[::-1]
    for j, a in enumerate(arms):
        m = [d["cells"][k]["rel"][a]["mean"] for k in order]
        s = [d["cells"][k]["rel"][a]["sd"] for k in order]
        ax.errorbar(np.clip(m, -80, 300), y + (j - 1) * 0.22, xerr=s, color=C[j], marker=MK[j], ls="none",
                    capsize=1.2, elinewidth=0.6, markersize=3.8, label=labs[j])
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([d["cells"][k]["label"].replace("post covid", "") + ("  (new market)" if d["cells"][k]["category"] != "new period" else "") for k in order], fontsize=6.8)
    ax.set_xlabel("CVaR$_{95}$ relative to the classical control (%; values above 300 clipped)")
    ax.set_xlim(-80, 310)
    ax.legend(frameon=False, loc="lower right", fontsize=7)
    fig.tight_layout()
    save(fig, "fig_heldout")


def fig_budget():
    """E2b: out-of-period CVaR vs optimisation budget U."""
    a = json.loads((PROC / "factorial_summary.json").read_text())["arms"]
    series = [("R1norm_n722", "calm real windows ($n$=722)"), ("H0.30_n722", "Heston 0.15–0.30, $n$=720"),
              ("H0.30_n40000", "Heston 0.15–0.30, $n$=40k")]
    Us = [600, 3000, 7800]
    keys = ["SPY/gfc_2008", "NIFTY/gfc_2008", "SPY/post_covid_2021"]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.3))
    for ax, k in zip(axes, keys):
        for j, (arm, lab) in enumerate(series):
            m, e = [], []
            for U in Us:
                v = a.get(arm if U == 3000 else f"{arm}_U{U}", {}).get(k)
                m.append(v["rel_mean"] if v else np.nan); e.append(v["rel_sd"] if v else np.nan)
            ax.errorbar(Us, m, yerr=e, color=C[j], ls=LS[j], marker=MK[j], capsize=1.5, elinewidth=0.7, label=lab)
        zero_line(ax); ax.set_xscale("log"); ax.set_xticks(Us); ax.set_xticklabels(["600", "3000", "7800"])
        ax.set_title(LAB[k]); ax.set_xlabel("gradient updates $U$")
    axes[0].set_ylabel("CVaR$_{95}$ vs control (%)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, "fig_budget")


FIGS = {"budget": fig_budget, "episodes": fig_episodes, "pathcount": fig_pathcount, "measures": fig_measures,
        "rse": fig_rse_gate, "heldout": fig_heldout}

if __name__ == "__main__":
    for w in (sys.argv[1:] or list(FIGS)):
        FIGS[w]()
