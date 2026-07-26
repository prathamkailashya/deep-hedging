#!/usr/bin/env python3
"""Coverage dose-response: is the *width* of the training volatility support
the controlling variable, or merely a correlate of switching to a simulator?

Table 3 of the manuscript compares a policy trained on a calm real window
against one trained on a regime-spanning simulator. Two things differ between
those arms -- the training measure is simulated rather than real, and its
volatility support is wide rather than narrow -- so that comparison alone
cannot attribute the improvement to coverage.

``experiments/coverage_dose_response.sh`` holds the simulator fixed and moves
only the support width, sigma ~ U[0.15, vol_hi], for a ladder of vol_hi. This
script reads the resulting JSON and reports, per cell:

  * deployment CVaR_95 against vol_hi (the dose-response curve);
  * the slope over the ladder, which is what a coverage explanation predicts to
    be negative on crisis cells and flat on the calm cell;
  * the gap between the narrowest simulated support and the calm real window,
    which is the part of Table 3's effect that coverage does NOT explain.

Usage:  python analysis/coverage_curve.py [--figure]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
SRC = R / "coverage" / "coverage_dose_response.json"
OUT = R / "coverage" / "coverage_curve.json"

NICE = {"covid_2020": "COVID (acute)", "post_covid_2021": "2021 (calm)",
        "gfc_2008": "GFC (grinding)"}


def load(p: Path):
    return json.loads(p.read_text())


def mean_sd(node):
    v = [node[s]["cvar_95"] for s in node]
    return float(np.mean(v)), float(np.std(v)), len(v)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--figure", action="store_true")
    args = ap.parse_args()
    if not SRC.exists():
        print(f"missing {SRC}; run experiments/coverage_dose_response.sh first",
              file=sys.stderr)
        return 1

    D = load(SRC)
    W = load(R / "ood" / "wf_with_classical.json")

    # market -> vol_hi -> cell -> (mean, sd, n)
    curves: dict[str, dict[float, dict[str, tuple]]] = {}
    for key, node in D.items():
        m = re.match(r"^(SPY|NIFTY)_hi([0-9.]+)$", key)
        if not m:
            continue
        mkt, hi = m.group(1), float(m.group(2))
        for cell, models in node.items():
            if "LSTM_sim" not in models:
                continue
            curves.setdefault(mkt, {}).setdefault(hi, {})[cell] = mean_sd(models["LSTM_sim"])

    out = {"meta": {"source": str(SRC.relative_to(ROOT)),
                    "policy": "LSTM trained on Heston, sigma ~ U[0.15, vol_hi], "
                              "deployed frozen on the real cells",
                    "reference_arms": "calm = real 2017-19 window (OOD battery); "
                                      "control = recalibrating BS-delta"},
           "markets": {}}

    for mkt in sorted(curves):
        his = sorted(curves[mkt])
        cells = sorted({c for h in his for c in curves[mkt][h]})
        print(f"\n=== {mkt} ===")
        hdr = "  cell                 " + "".join(f"  hi={h:<6.2f}" for h in his)
        print(hdr + "   calm(real)   control    slope")
        mk = out["markets"].setdefault(mkt, {})
        for c in cells:
            xs = [h for h in his if c in curves[mkt][h]]
            ys = [curves[mkt][h][c][0] for h in xs]
            calm = float(np.mean([W[mkt][c]["LSTM"][s]["cvar_95"] for s in W[mkt][c]["LSTM"]]))
            ctrl = float(np.mean([W[mkt][c]["BS"][s]["cvar_95"] for s in W[mkt][c]["BS"]]))
            slope = float(np.polyfit(xs, ys, 1)[0]) if len(xs) > 1 else float("nan")
            row = "  " + f"{NICE.get(c, c):<20s}"
            for h in his:
                row += f"  {curves[mkt][h][c][0]:>9.3f}" if c in curves[mkt][h] else "  " + " " * 9
            row += f"   {calm:>9.3f}  {ctrl:>8.3f}  {slope:>8.2f}"
            print(row)
            mk[c] = {
                "vol_hi": xs,
                "cvar_mean": ys,
                "cvar_sd": [curves[mkt][h][c][1] for h in xs],
                "n_seeds": [curves[mkt][h][c][2] for h in xs],
                "calm_real": calm, "control": ctrl,
                "slope_cvar_per_unit_volhi": slope,
                "range_over_ladder_pct": (100.0 * (max(ys) - min(ys)) / min(ys)) if ys else None,
                "narrowest_vs_calm_pct": (100.0 * (ys[0] - calm) / calm) if ys else None,
                "widest_vs_calm_pct": (100.0 * (ys[-1] - calm) / calm) if ys else None,
            }

    # headline decomposition: of the calm->spanning improvement in Table 3, how
    # much is attributable to widening the support, and how much to the switch
    # to a large simulated training measure?
    print("\n=== decomposition of the Table 3 effect ===")
    print("  cell                     calm->narrowest   narrowest->widest   (= simulator | coverage)")
    for mkt in sorted(out["markets"]):
        for c, d in out["markets"][mkt].items():
            if not d["cvar_mean"]:
                continue
            sim_part = d["narrowest_vs_calm_pct"]
            cov_part = 100.0 * (d["cvar_mean"][-1] - d["cvar_mean"][0]) / d["cvar_mean"][0]
            d["simulator_component_pct"] = sim_part
            d["coverage_component_pct"] = cov_part
            print(f"  {mkt+' '+NICE.get(c, c):<24s} {sim_part:+9.1f}%        {cov_part:+9.1f}%")

    OUT.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {OUT.relative_to(ROOT)}")
    if args.figure:
        make_figure(out)
    return 0


def make_figure(out: dict) -> None:
    """Coverage dose-response, styled for print.

    Palette is the Okabe-Ito colourblind-safe set; the three slots used here
    pass a lightness-band, chroma-floor, CVD-separation and contrast check
    (worst adjacent pair dE 17.0 under tritanopia). Marks are thin, the grid is
    recessive, and identity is carried by a legend plus distinct markers rather
    than by colour alone.

    The calm real-window baseline is NOT a point on the sigma axis, so it is
    drawn in a separate strip to the left of a divider and given its own tick.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "cm", "font.size": 8.5, "axes.labelsize": 9,
        "axes.titlesize": 9, "legend.fontsize": 7.5,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.edgecolor": "#8A8A8A", "axes.linewidth": 0.6,
        "xtick.color": "#8A8A8A", "ytick.color": "#8A8A8A",
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.labelcolor": "#222222", "text.color": "#222222",
        "grid.color": "#DDDDDD", "grid.linewidth": 0.5, "grid.alpha": 1.0,
        "figure.dpi": 400, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "axes.axisbelow": True,
    })
    # Okabe-Ito: vermillion / blue / bluish green. Marker shape is a second,
    # non-colour channel for identity.
    STY = {"covid_2020":      ("#D55E00", "o", "COVID (acute)"),
           "gfc_2008":        ("#0072B2", "s", "GFC (grinding)"),
           "post_covid_2021": ("#009E73", "^", "2021 (calm)")}
    ORDER = ["covid_2020", "gfc_2008", "post_covid_2021"]
    X_REAL, X_DIV = 0.055, 0.105          # strip for the real-window baseline

    mkts = [m for m in ("SPY", "NIFTY") if m in out["markets"]]
    fig, axes = plt.subplots(1, len(mkts), figsize=(7.0, 2.45), squeeze=False)
    for ax, mkt in zip(axes[0], mkts):
        ax.grid(True, axis="y")
        ax.axhline(0, color="#444444", lw=0.9, zorder=2)
        for c in ORDER:
            d = out["markets"][mkt].get(c)
            if not d:
                continue
            col, mk, _ = STY[c]
            x = np.array(d["vol_hi"]); y = np.array(d["cvar_mean"])
            sd = np.array(d["cvar_sd"]); base = d["control"]
            rel = lambda v: 100 * (v - base) / base
            ax.fill_between(x, rel(y - sd), rel(y + sd), color=col, alpha=0.10, lw=0)
            ax.plot(x, rel(y), "-", color=col, lw=1.0, zorder=4)
            ax.plot(x, rel(y), mk, color=col, ms=3.0, mew=0.5, mec="white", zorder=5)
            ax.plot([X_REAL], [rel(np.array([d["calm_real"]]))[0]], mk, color=col,
                    ms=3.6, mew=0.7, mec="white", alpha=0.95, zorder=5)
        ax.axvline(X_DIV, color="#BBBBBB", lw=0.6, ls=(0, (2, 2)), zorder=1)
        ax.set_xlim(0.02, 1.17)
        ticks = [X_REAL, 0.2, 0.4, 0.6, 0.8, 1.0]
        ax.set_xticks(ticks)
        ax.set_xticklabels(["real", "0.2", "0.4", "0.6", "0.8", "1.0"])
        ax.set_title(mkt, pad=4)
        ax.set_xlabel(r"training support width $\sigma_{\max}$")
    axes[0][0].set_ylabel(r"CVaR$_{95}$ vs.\ control (\%)")

    handles = [Line2D([], [], color=STY[c][0], marker=STY[c][1], ms=3.4,
                      lw=1.0, mew=0.5, mec="white", label=STY[c][2])
               for c in ORDER if c in out["markets"][mkts[0]]]
    handles.append(Line2D([], [], color="#444444", lw=0.9,
                          label="classical control"))
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, -0.13), handletextpad=0.5, columnspacing=1.6)
    fig.savefig(ROOT / "paper" / "figures" / "fig4_coverage_curve.pdf")
    plt.close(fig)
    print("fig4_coverage_curve.pdf")


if __name__ == "__main__":
    sys.exit(main())
