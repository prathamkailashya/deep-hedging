#!/usr/bin/env python3
"""
Generate every manuscript table (LaTeX, rQUF2e \\tbl syntax) from artefacts.
No number in a generated table is typed by hand.

Outputs: manuscript/tables/*.tex (and copies in results/tables/).
"""
from __future__ import annotations

import glob
import json
import shutil
import sys
from math import comb
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import harness as H  # noqa: E402

REV = H.REV
ORIGR = H.ORIG / "results"
PROC = REV / "results" / "processed"
RAW = REV / "results" / "raw"
TDIR = REV / "manuscript" / "tables"; TDIR.mkdir(parents=True, exist_ok=True)
RT = REV / "results" / "tables"; RT.mkdir(parents=True, exist_ok=True)
CELLS = ["SPY/covid_2020", "SPY/post_covid_2021", "SPY/gfc_2008", "NIFTY/covid_2020", "NIFTY/gfc_2008"]
HEAD = r"SPY COVID$^\dagger$ & SPY 2021 & SPY GFC & NIFTY COVID$^\dagger$ & NIFTY GFC"


def write(name, s):
    (TDIR / f"{name}.tex").write_text(s)
    shutil.copy(TDIR / f"{name}.tex", RT / f"{name}.tex")
    print("wrote", name)


def fmt(v, sd=None, prec=0):
    if v is None:
        return "--"
    body = f"{v:+.{prec}f}"
    if sd is not None:
        body += rf"\,\pm\,{sd:.{prec}f}"
    return f"${body}$"


def sign_p(k, n):
    if n == 0:
        return None
    return min(1.0, sum(comb(n, i) for i in range(n + 1) if abs(i - n / 2) >= abs(k - n / 2)) / 2 ** n)


# ---------------------------------------------------------------- original-protocol appendix
def tab_generality():
    g = json.loads((ORIGR / "generality" / "wf_generality.json").read_text())
    lab = {"SPY_otm": "SPY, 95\\% OTM put", "NIFTY_otm": "NIFTY, 95\\% OTM put",
           "DAX_base": "DAX, ATM call (5\\,bp)", "SPY_put60": "SPY, 60-day ATM put"}
    cl = {"covid_2020": "COVID", "post_covid_2021": "2021", "gfc_2008": "GFC"}
    rows = []
    for st, cells in g.items():
        for c, arms in cells.items():
            bs = np.mean([v["cvar_95"] for v in arms["BS"].values()])
            vals = []
            for a in ["real_stride1", "heston_narrow", "heston_jump", "boot_b10"]:
                v = [x["cvar_95"] for x in arms[a].values()] if a in arms else []
                vals.append(fmt(100 * (np.mean(v) / bs - 1)) if v else "--")
            rows.append(f"{lab[st]} & {cl[c]} & " + " & ".join(vals) + r" \\")
    s = (r"""\begin{table}
\tbl{Original-protocol generality runs (ICAIF artefacts, three seeds): CVaR$_{95}$ relative to the classical control (\%). These runs use the original training procedure and therefore carry the confounds of \S\ref{sec:controls} (batch size, update count and price units differ between the real-window arm and the others).}
{\begin{tabular}{llrrrr}\toprule
Setting & Cell & real stride 1 & narrow Heston & + jumps & block boot.\ $B$=10 \\ \midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular}}
\tabnote{Source: \texttt{deep\_hedging\_new/results/generality/wf\_generality.json}. Jump overlay: compound Poisson, intensity 0.5 per year, mean jump $-3\%$, jump volatility 5\%.}
\label{tab:generality}
\end{table}
""")
    write("tab_generality", s)


def tab_retrain():
    r = json.loads((ORIGR / "retraining" / "wf_rolling_retrain.json").read_text())["SPY"]
    lab = {"covid_2020": "COVID (Feb--Apr 2020)", "gfc_h1": "GFC, pre-Lehman half", "gfc_h2": "GFC, Lehman year"}
    rows = []
    for c in ["covid_2020", "gfc_h1", "gfc_h2"]:
        out = []
        for m in ["BS", "LSTM", "LSTM_refit"]:
            v = [x["cvar_95"] for x in r[c][m].values()]
            out.append(f"${np.mean(v):.2f}$" + ("" if m == "BS" else rf"\,$\pm$\,${np.std(v):.2f}$"))
        n = r[c]["LSTM"][list(r[c]["LSTM"])[0]]["n_windows"]
        rows.append(f"{lab[c]} & {n} & " + " & ".join(out) + r" \\")
    s = (r"""\begin{table}
\tbl{Original-protocol rolling-retrain probe (SPY, three seeds): CVaR$_{95}$ of the frozen calm-trained LSTM and of an LSTM refitted on the trailing three years before each cell.}
{\begin{tabular}{lrrrr}\toprule
Cell & $n$ & control & frozen LSTM & refitted LSTM \\ \midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular}}
\tabnote{Source: \texttt{deep\_hedging\_new/results/retraining/wf\_rolling\_retrain.json}; mean $\pm$ across-seed s.d.}
\label{tab:retrain}
\end{table}
""")
    write("tab_retrain", s)


# ---------------------------------------------------------------- revision tables
def _fs():
    return json.loads((PROC / "factorial_summary.json").read_text())


def tab_pathcount():
    s = _fs()["arms"]
    rows = []
    for hi in ["0.20", "0.30", "1.10"]:
        for n in [24, 96, 722, 3000, 40000]:
            arm = f"H{hi}_n{n}"
            if arm not in s:
                continue
            cells = [fmt(s[arm][c]["rel_mean"], s[arm][c]["rel_sd"]) if s[arm].get(c) else "--" for c in CELLS]
            rows.append(rf"$[0.15,{hi}]$ & {n:,} & " + " & ".join(cells) + r" \\")
        rows.append(r"\addlinespace")
    for arm, lab in [("R1norm_n722", "calm real windows, stride 1"), ("R1raw_n722", "\\quad same, raw price units")]:
        if arm in s:
            cells = [fmt(s[arm][c]["rel_mean"], s[arm][c]["rel_sd"]) if s[arm].get(c) else "--" for c in CELLS]
            rows.append(rf"\multicolumn{{2}}{{l}}{{{lab}}} & " + " & ".join(cells) + r" \\")
    t = (r"""\begin{table}
\tbl{Number of independent training paths at fixed volatility support (E1). Heston measures with $\sigma$ on an eight-point grid in $[0.15,\sigma_{\max}]$; matched optimisation (3{,}000 updates, batch 64, normalised units); five seeds. Entries: seed-mean CVaR$_{95}$ relative to the classical control (\%) $\pm$ across-seed s.d. $^\dagger$Single-episode cell.}
{\begin{tabular}{lr""" + "r" * 5 + r"""}\toprule
Support & $n$ & """ + HEAD + r""" \\ \midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular}}
\tabnote{Source: \texttt{results/processed/factorial\_summary.json}. Heston arms with $n=722$ use 720 paths (eight equal buckets).}
\label{tab:pathcount}
\end{table}
""")
    write("tab_pathcount", t)


def tab_measures():
    s = _fs()["arms"]
    spec = [("R1norm_n722", "real windows, stride 1", "722"), ("R30norm_n24", "real windows, stride 30", "24"),
            ("B1_n24", "i.i.d.\\ bootstrap", "24"), ("B1_n722", "i.i.d.\\ bootstrap", "722"),
            ("B1_n40000", "i.i.d.\\ bootstrap", "40,000"), ("B10_n722", "block bootstrap, $B$=10", "722"),
            ("B10_n40000", "block bootstrap, $B$=10", "40,000"),
            ("B1s0.225_n722", "i.i.d.\\ bootstrap, vol.\\ rescaled to 22.5\\%$^\\ddagger$", "722"),
            ("B1s0.225_n40000", "i.i.d.\\ bootstrap, vol.\\ rescaled to 22.5\\%$^\\ddagger$", "40,000"),
            ("H0.30_n24", "Heston $[0.15,0.30]$", "24"), ("H0.30_n722", "Heston $[0.15,0.30]$", "720"),
            ("H0.30_n40000", "Heston $[0.15,0.30]$", "40,000")]
    rows = []
    for arm, lab, n in spec:
        if arm in s:
            cells = [fmt(s[arm][c]["rel_mean"], s[arm][c]["rel_sd"]) if s[arm].get(c) else "--" for c in CELLS]
            rows.append(f"{lab} & {n} & " + " & ".join(cells) + r" \\")
    t = (r"""\begin{table}
\tbl{Source of the training measure at matched path count and matched optimisation (E2). Entries as in Table~\ref{tab:pathcount}. Real and resampled measures are built from the same 2017--2019 daily returns of each market.}
{\begin{tabular}{lr""" + "r" * 5 + r"""}\toprule
Training measure & $n$ & """ + HEAD + r""" \\ \midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular}}
\tabnote{Source: \texttt{results/processed/factorial\_summary.json}. $^\ddagger$Exploratory arm (E2c), registered after the other rows had been inspected.}
\label{tab:measures}
\end{table}
""")
    write("tab_measures", t)


def tab_comparisons(tags, name, caption, label):
    c = _fs()["comparisons"]
    rows = []
    for tag, lab in tags:
        if tag not in c:
            continue
        cells = []
        for k in CELLS:
            v = c[tag].get(k)
            if not v:
                cells.append("--"); continue
            s = f"${v['dcvar_seed_mean']:+.0f}$ ({v['seeds_A_better']})"
            if v.get("cbb_L30_Pstar") is not None:
                s += f" [{v['cbb_L30_Pstar']:.2f}]"
            cells.append(s)
        rows.append(f"{lab} & " + " & ".join(cells) + f" & {c[tag]['_cells_A_better']}" + r" \\")
    t = (r"""\begin{table}
\tbl{""" + caption + r""" Entries: seed-mean difference in CVaR$_{95}$, first minus second, in percentage points of the control's CVaR$_{95}$; in parentheses, seeds on which the first is better; in brackets, for cells with at least eight independent 30-day periods, the paired block-bootstrap probability $P^*$ ($L=30$) that the first is better. Last column: cells on which the first is better. $^\dagger$Single-episode cell.}
{\begin{tabular}{l""" + "r" * 6 + r"""}\toprule
Comparison & """ + HEAD + r""" & cells \\ \midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular}}
\label{""" + label + r"""}
\end{table}
""")
    write(name, t)


def tab_heldout():
    sel = json.loads((RAW / "heldout" / "selection.json").read_text())
    summ = json.loads((PROC / "heldout_summary.json").read_text())
    rows = []
    for cell in summ["cells_order"]:
        r = summ["cells"][cell]
        rows.append(f"{r['label']} & {r['n_windows']} & {r['rv_ann']:.0f} & " +
                    " & ".join(fmt(r['rel'][a]['mean'], r['rel'][a]['sd']) for a in summ["arms"]) + r" \\")
    t = (r"""\begin{table}
\tbl{Held-out validation (E5). The training measure $\sigma_{\max}^*=""" + f"{sel['sigma_max_star']:.2f}" + r"""$ was selected on the development cells and frozen before any held-out data were loaded. Entries: seed-mean CVaR$_{95}$ relative to the classical control (\%) $\pm$ across-seed s.d., five seeds. RV: annualised realised volatility of the cell (\%).}
{\begin{tabular}{lrr""" + "r" * len(summ["arms"]) + r"""}\toprule
Cell & $n$ & RV & """ + " & ".join(summ["arm_labels"]) + r""" \\ \midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular}}
\tabnote{Source: \texttt{results/processed/heldout\_summary.json}; selection: \texttt{results/raw/heldout/selection.json}.}
\label{tab:heldout}
\end{table}
""")
    write("tab_heldout", t)


def tab_rse():
    d = json.loads((PROC / "rse_decomposition_summary.json").read_text())["comparisons"]
    spec = [("RSE vs LSTM_orig", "RSE vs LSTM baseline"), ("RSE vs RSE_uniform", "RSE vs uniform mixture of its experts"),
            ("RSE vs RSE_constw", "RSE vs constant-weight mixture"), ("RSE_lstm vs RSE", "LSTM expert alone vs RSE"),
            ("LSTM_cvar50 vs LSTM_orig", "LSTM, CVaR only (50 epochs) vs baseline"),
            ("3SCH_50 vs LSTM_orig", "3SCH (50 epochs) vs baseline"), ("LSTM_orig vs BS", "LSTM baseline vs control")]
    rows = []
    for tag, lab in spec:
        cells = []
        for k in CELLS:
            v = d[tag][k]
            s = f"${v['dcvar_seed_mean']:+.1f}$ ({v['seeds_A_better']})"
            if v.get("cbb_L30_Pstar") is not None:
                s += f" [{v['cbb_L30_Pstar']:.2f}]"
            cells.append(s)
        rows.append(f"{lab} & " + " & ".join(cells) + r" \\")
    t = (r"""\begin{table}
\tbl{Decomposition of the regime-switching ensemble (original deployment schedule, five seeds per market). Entries: seed-mean difference in CVaR$_{95}$, first policy minus second, in percentage points of the control's CVaR$_{95}$; in parentheses, seeds (of five) on which the first policy is better; in brackets, for the large cells, the paired block-bootstrap probability $P^*$ ($L=30$) that the first is better. $^\dagger$Single-episode cell.}
{\begin{tabular}{l""" + "r" * 5 + r"""}\toprule
Comparison & """ + HEAD + r""" \\ \midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular}}
\tabnote{Source: \texttt{results/processed/rse\_decomposition\_summary.json}.}
\label{tab:rse}
\end{table}
""")
    write("tab_rse", t)


def tab_tail_composition():
    d = json.loads((PROC / "tail_composition.json").read_text())
    rows = []
    for sup, v in d.items():
        sh = v["bs_delta_hedge"]["tail_share_by_sigma"]
        lev = sorted(sh, key=float)
        top = lev[-1]
        low = sum(x for k, x in sh.items() if float(k) <= 0.60)
        rows.append(f"${sup}$ & {100*v['bs_delta_hedge']['share_from_top_two_buckets']:.0f} & {100*sh[top]:.0f} "
                    f"& {100*low:.0f} & {100*v['unhedged']['share_from_top_two_buckets']:.0f}" + r" \\")
    t = (r"""\begin{table}
\tbl{Composition of the CVaR$_{95}$ tail of Heston training measures (40{,}000 paths, eight volatility levels). Share (\%) of the worst 5\% of training paths that come from the two highest and from the highest volatility level, and from levels $\sigma_j\le0.60$, under the reference delta hedge; last column: the two highest levels for an unhedged short call.}
{\begin{tabular}{lrrrr}\toprule
Support & top two levels & top level & $\sigma_j\le 0.60$ & top two (unhedged) \\ \midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular}}
\tabnote{Source: \texttt{results/processed/tail\_composition.json} (\texttt{tail\_composition.py}).}
\label{tab:tailcomp}
\end{table}
""")
    write("tab_tailcomp", t)


def tab_dro():
    d = json.loads((PROC / "dro_corrected_summary.json").read_text())
    rows = []
    for a, lab in [("eps0", "$\\varepsilon=0$"), ("eps0.02", "$\\varepsilon=0.02$"), ("eps0.1", "$\\varepsilon=0.1$")]:
        cells = [fmt(d["arms"][a][c]["rel_mean"], d["arms"][a][c]["rel_sd"]) for c in CELLS]
        rows.append(f"{lab} & {100*d['penalty_share'][a]:.0f} & " + " & ".join(cells) + r" \\")
    for tag, lab in [("eps0.02 vs eps0", "$\\Delta$, $\\varepsilon=0.02$"), ("eps0.1 vs eps0", "$\\Delta$, $\\varepsilon=0.1$")]:
        v = d["comparisons"][tag]
        cells = []
        for c in CELLS:
            x = v[c]; t = f"${x['dcvar_seed_mean']:+.0f}$ ({x['seeds_A_better']})"
            if x.get("cbb_L30_Pstar") is not None:
                t += f" [{x['cbb_L30_Pstar']:.2f}]"
            cells.append(t)
        rows.append(f"{lab} & & " + " & ".join(cells) + r" \\")
    t = (r"""\begin{table}
\tbl{A correctly scaled first-order Wasserstein penalty (E9b): LSTM baseline trained on the calm real window (matched procedure, three seeds). Upper rows: CVaR$_{95}$ relative to the control (\%), seed mean $\pm$ s.d.; second column: mean penalty as a share of the risk term during training (\%). Lower rows: paired difference to $\varepsilon=0$ in points of the control's CVaR; seeds better in parentheses; $P^*$ ($L=30$) in brackets. $^\dagger$Single-episode cell.}
{\begin{tabular}{lr""" + "r" * 5 + r"""}\toprule
Radius & share & """ + HEAD + r""" \\ \midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular}}
\tabnote{Source: \texttt{results/processed/dro\_corrected\_summary.json}.}
\label{tab:dro}
\end{table}
""")
    write("tab_dro", t)


def tab_generality_matched():
    d = json.loads((PROC / "generality_matched_summary.json").read_text())
    spec = [("B1_n722 vs R1norm_n722", "i.i.d.\\ bootstrap vs real windows ($n$=722)"),
            ("H0.30_n722 vs R1norm_n722", "Heston $[.15,.30]$ ($n$=720) vs real windows"),
            ("H0.30_n722 vs H0.30_n24", "Heston $[.15,.30]$: $n$=720 vs $n$=24"),
            ("H0.30_n40000 vs H1.10_n40000", "$[.15,.30]$ vs $[.15,1.1]$ ($n$=40k)")]
    rows = []
    for e, lab in [("E10", "Feedforward hedger, ATM call"), ("E11", "LSTM, 95\\% OTM put")]:
        rows.append(rf"\multicolumn{{7}}{{l}}{{\emph{{{lab}}}}} \\")
        for tag, tl in spec:
            v = d[e]["comparisons"][tag]
            cells = [f"${v[c]['dcvar_seed_mean']:+.0f}$ ({v[c]['seeds_A_better']})" for c in CELLS]
            rows.append(f"\\quad {tl} & " + " & ".join(cells) + f" & {v['_cells_A_better']}" + r" \\")
    t = (r"""\begin{table}
\tbl{Second architecture (E10) and second payoff (E11) under the matched procedure (three seeds). Entries: seed-mean difference in CVaR$_{95}$, first minus second, in points of the control's CVaR$_{95}$ for the same payoff; seeds better in parentheses; last column: cells on which the first is better. $^\dagger$Single-episode cell.}
{\begin{tabular}{l""" + "r" * 6 + r"""}\toprule
Comparison & """ + HEAD + r""" & cells \\ \midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular}}
\tabnote{Source: \texttt{results/processed/generality\_matched\_summary.json}.}
\label{tab:gen_matched}
\end{table}
""")
    write("tab_gen_matched", t)


def tab_option_implied():
    d = json.loads((PROC / "option_implied_summary.json").read_text())
    d8 = json.loads((PROC / "option_implied_summary_ivscale0.8.json").read_text())
    cells = ["SPY/covid_2020", "SPY/post_covid_2021", "SPY/gfc_2008", "NIFTY/covid_2020", "NIFTY/gfc_2008"]
    rows = []
    for arm, lab in [("ICAIF:LSTM", "calm real window, original runs"), ("matched:R1norm_n722", "calm real window, matched"),
                     ("matched:H0.30_n40000", "Heston $[.15,.30]$, $n$=40k"), ("matched:H1.10_n40000", "Heston $[.15,1.1]$, $n$=40k")]:
        for key, kl in [("zero_premium_vs_RV", "zero premium, RV control"), ("premium_vs_IV", "IV premium, IV control")]:
            vals = []
            for c in cells:
                v = d["cells"].get(c, {}).get(arm, {}).get(key)
                vals.append(fmt(v["rel_mean"]) if v else "--")
            rows.append(f"{lab} & {kl} & " + " & ".join(vals) + r" \\")
        rows.append(r"\addlinespace")
    ctl = [fmt(100 * (d["controls"][c]["iv_control_cvar_with_premium"] / d["controls"][c]["rv_control_cvar_with_premium"] - 1)) for c in cells]
    rows.append(r"IV control vs RV control & IV premium & " + " & ".join(ctl) + r" \\")
    order = []
    for k, lab in [("dev: Heston[.15,.30] n40k vs [.15,1.10] n40k", "$[.15,.30]$ beats $[.15,1.1]$"),
                   ("dev: Heston n722 vs n24", "$n$=720 beats $n$=24"),
                   ("dev: iid bootstrap vs real windows (n722)", "i.i.d.\\ bootstrap beats real windows"),
                   ("dev: Heston n40k vs real windows", "Heston beats real windows"),
                   ("heldout SPY/NIFTY: star vs calm real", "held-out: selected beats calm real"),
                   ("heldout SPY/NIFTY: star vs wide", "held-out: selected beats wide")]:
        order.append(f"{lab}: {d['orderings'][k]['cells_A_better']} ({d8['orderings'][k]['cells_A_better']})")
    n_g = d["controls"]["NIFTY/gfc_2008"]["n_windows_with_iv"]
    t = (r"""\begin{table}
\tbl{Option-implied pricing (E12). Each written call is priced at market-implied volatility (VIX/VIX3M interpolated to the window's maturity for SPY; India VIX for NIFTY-50) and the control hedges with implied volatility. Entries: seed-mean CVaR$_{95}$ relative to the stated control (\%); last row: implied-volatility control relative to the realised-volatility control, both premium-inclusive. $^\dagger$Single-episode cell; NIFTY GFC restricted to the """ + str(n_g) + r""" windows with India VIX available (from 3 March 2008).}
{\begin{tabular}{ll""" + "r" * 5 + r"""}\toprule
Policy & P\&L and control & """ + HEAD + r""" \\ \midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular}}
\tabnote{Orderings under implied-vol premium and implied-vol control (cells on which the first is better; in parentheses with implied volatility scaled by 0.8): """ + "; ".join(order) + r""". Source: \texttt{results/processed/option\_implied\_summary*.json}.}
\label{tab:optimplied}
\end{table}
""")
    write("tab_optimplied", t)


def tab_put_support():
    d = json.loads((PROC / "generality_matched_summary.json").read_text())
    rows = []
    for exp, arm, lab in [("E11", "H0.30_n40000", "0.30"), ("E15", "H0.45_n40000", "0.45"), ("E15", "H0.60_n40000", "0.60"),
                          ("E15", "H0.80_n40000", "0.80"), ("E11", "H1.10_n40000", "1.10")]:
        a = d[exp]["arms"][arm]
        rows.append(f"$[0.15,{lab}]$ & " + " & ".join(fmt(a[c]["rel_mean"], a[c]["rel_sd"]) for c in CELLS) + r" \\")
    t = (r"""\begin{table}
\tbl{Volatility support for a 30-day 95\% out-of-the-money put (E11 and the exploratory E15; LSTM, matched procedure, $n=40{,}000$, three seeds). Entries: CVaR$_{95}$ relative to the put's classical control (\%), seed mean $\pm$ s.d. $^\dagger$Single-episode cell.}
{\begin{tabular}{l""" + "r" * 5 + r"""}\toprule
Support & """ + HEAD + r""" \\ \midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular}}
\tabnote{E15 was registered after E11 had been seen and has no held-out test. Source: \texttt{results/processed/generality\_matched\_summary.json}.}
\label{tab:putsupport}
\end{table}
""")
    write("tab_putsupport", t)


if __name__ == "__main__":
    tab_generality(); tab_retrain()
    if (PROC / "option_implied_summary_ivscale0.8.json").exists():
        tab_option_implied()
    if (PROC / "generality_matched_summary.json").exists():
        tab_generality_matched(); tab_put_support()
    if (PROC / "dro_corrected_summary.json").exists():
        tab_dro()
    if (PROC / "tail_composition.json").exists():
        tab_tail_composition()
    if (PROC / "rse_decomposition_summary.json").exists():
        tab_rse()
    if (PROC / "factorial_summary.json").exists():
        tab_pathcount(); tab_measures()
        tab_comparisons([
            ("E1 n722 vs n24 (sigma_max=0.20)", "$n$=722 vs $n$=24, $\\sigma_{\\max}$=0.20"),
            ("E1 n722 vs n24 (sigma_max=0.30)", "$n$=722 vs $n$=24, $\\sigma_{\\max}$=0.30"),
            ("E1 n40000 vs n722 (sigma_max=0.20)", "$n$=40k vs $n$=722, $\\sigma_{\\max}$=0.20"),
            ("E1 n40000 vs n722 (sigma_max=0.30)", "$n$=40k vs $n$=722, $\\sigma_{\\max}$=0.30"),
            ("E1 n40000 vs n722 (sigma_max=1.10)", "$n$=40k vs $n$=722, $\\sigma_{\\max}$=1.10"),
            ("E1 narrow(0.30) vs wide(1.10) at n=722", "$[.15,.30]$ vs $[.15,1.1]$, $n$=722"),
            ("E1 narrow(0.30) vs wide(1.10) at n=40000", "$[.15,.30]$ vs $[.15,1.1]$, $n$=40k"),
        ], "tab_cmp_e1", "Paired comparisons for path count and support (E1).", "tab:cmp_e1")
        tab_comparisons([
            ("E2 real normalised vs real raw units", "real: normalised vs raw units"),
            ("E2 iid-bootstrap vs real stride-1, n=722", "i.i.d.\\ bootstrap vs real windows ($n$=722)"),
            ("E2 Heston(0.30) vs real stride-1, n=722", "Heston $[.15,.30]$ vs real windows ($n$=722)"),
            ("E2 iid vs block(10) bootstrap, n=722", "i.i.d.\\ vs block bootstrap ($n$=722)"),
            ("E2 iid vs block(10) bootstrap, n=40000", "i.i.d.\\ vs block bootstrap ($n$=40k)"),
            ("E2 iid bootstrap vs real stride-30, n=24", "i.i.d.\\ bootstrap vs stride 30 ($n$=24)"),
            ("E2 real stride-1 vs stride-30", "real stride 1 vs stride 30"),
            ("E2 Heston(0.30) n40000 vs real stride-1", "Heston $[.15,.30]$ ($n$=40k) vs real windows"),
        ], "tab_cmp_e2", "Paired comparisons of training-measure sources (E2).", "tab:cmp_e2")
        tab_comparisons([
            (f"E2b Heston(0.30) n722 vs real, U={U}", f"Heston ($n$=720) vs real, $U$={U}") for U in ["600", "7800"]] + [
            (f"E2b Heston(0.30) n40000 vs real, U={U}", f"Heston ($n$=40k) vs real, $U$={U}") for U in ["600", "7800"]] + [
            (f"E2b Heston(0.30) n40000 vs n722, U={U}", f"Heston $n$=40k vs 720, $U$={U}") for U in ["600", "7800"]],
            "tab_cmp_e2b", "Optimisation-budget sensitivity (E2b; three seeds).", "tab:cmp_e2b")
        tab_comparisons([(f"E4 narrow vs wide, {ps}", lab) for ps, lab in [
            ("xi0.8", "$\\xi=0.8$"), ("xi0.1", "$\\xi=0.1$"), ("rho-0.3", "$\\rho=-0.3$"),
            ("kappa5", "$\\kappa=5$"), ("thetafix", "$\\theta=0.04$ fixed")]],
            "tab_cmp_e4", "Heston parameter sensitivity (E4; three seeds): support $[0.15,0.30]$ against $[0.15,1.10]$ under alternative parameter sets ($n$=40{,}000). The base set is in Table~\\ref{tab:cmp_e1}.",
            "tab:cmp_e4")
    if (PROC / "heldout_summary.json").exists():
        tab_heldout()
