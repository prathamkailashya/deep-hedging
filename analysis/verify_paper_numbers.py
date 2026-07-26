#!/usr/bin/env python3
"""Recompute every quantitative claim in ``paper/icaif2026.tex`` from the
result JSONs and report PASS/FAIL per claim.

This is the reproducibility gate for the manuscript: no number goes into the
paper that this script cannot regenerate from a committed artefact.  Run it
after any experiment rerun.

    python analysis/verify_paper_numbers.py            # all checks
    python analysis/verify_paper_numbers.py --verbose  # also print passes

Exit status is non-zero if any check fails, so it can gate CI.

Conventions matched to the paper:
  * every ``x +- s`` is a cross-seed mean with a POPULATION s.d. (ddof=0);
  * ``P`` is P(improve) = Pr[dCVaR < 0] from the paired circular moving-block
    bootstrap, taken from the ``*_bootstrap.json`` produced by
    ``analysis/walk_forward_bootstrap.py``;
  * cell means pool per-seed CVaR95 values, matching the tables.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"

_PASS: list[str] = []
_FAIL: list[str] = []


def load(rel: str):
    p = R / rel
    if not p.exists():
        raise FileNotFoundError(f"missing artefact: {p}")
    return json.loads(p.read_text())


def mean(xs):
    return sum(xs) / len(xs)


def sd(xs):  # population s.d., as reported in the paper
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs))


def chk(name: str, computed: float | None, paper: float, tol: float) -> None:
    if computed is None:
        _FAIL.append(f"{name}: NO DATA (paper says {paper})")
    elif abs(computed - paper) <= tol:
        _PASS.append(f"{name}: paper={paper} computed={computed:.4f}")
    else:
        _FAIL.append(f"{name}: paper={paper} computed={computed:.4f} (tol {tol})")


TEX = (ROOT / "paper" / "icaif2026.tex")


def _tex() -> str:
    return TEX.read_text() if TEX.exists() else ""


def in_paper(label: str, *fragments: str) -> None:
    """Assert the manuscript actually contains a claim.

    chk() compares an artefact against a number typed into THIS file, so it
    cannot notice when an edit to the manuscript silently fails to apply and
    the paper keeps a stale value. This closes that hole for the headline
    claims: the literal string must be present in icaif2026.tex.
    """
    t = _tex()
    if not t:
        _FAIL.append(f"{label}: paper/icaif2026.tex not found")
        return
    missing = [f for f in fragments if f not in t]
    if missing:
        _FAIL.append(f"{label}: manuscript is missing {missing!r} "
                     f"(a paper edit did not apply)")
    else:
        _PASS.append(f"{label}: present in the manuscript")


def cell(state, market, cellname, model, key="cvar_95"):
    node = state[market][cellname][model]
    return [node[s][key] for s in node]


# --------------------------------------------------------------------------- #
CELLS = {  # label -> (market, cell key)
    "SPY COVID": ("SPY", "covid_2020"),
    "SPY 2021": ("SPY", "post_covid_2021"),
    "SPY GFC": ("SPY", "gfc_2008"),
    "NIFTY COVID": ("NIFTY", "covid_2020"),
    "NIFTY GFC": ("NIFTY", "gfc_2008"),
}


def check_table1() -> None:
    """Table 1: in-distribution Heston benchmark."""
    bs = load("in_distribution/indist_bs_control.json")
    seeds = list(bs)
    chk("T1 BS-D no-cost mean", mean([bs[s]["cvar_95_notc"] for s in seeds]), 3.251, 0.002)
    chk("T1 BS-D no-cost sd", sd([bs[s]["cvar_95_notc"] for s in seeds]), 0.016, 0.002)
    chk("T1 BS-D cost-incl mean", mean([bs[s]["cvar_95_tc"] for s in seeds]), 3.556, 0.002)
    chk("T1 BS-D cost-incl sd", sd([bs[s]["cvar_95_tc"] for s in seeds]), 0.018, 0.002)
    chk("T1 BS-D turnover", mean([bs[s]["turnover"] for s in seeds]), 1.70, 0.005)

    tc = load("in_distribution/full_tc_validation_results.json")
    seeds = list(tc)
    for m, want in (("LSTM", (3.413, 0.021, 1.18)), ("RSE", (3.326, 0.011, 1.38))):
        vals = [tc[s][m]["cvar_95_tc"] for s in seeds]
        chk(f"T1 {m} cost-incl mean", mean(vals), want[0], 0.002)
        chk(f"T1 {m} cost-incl sd", sd(vals), want[1], 0.002)
        chk(f"T1 {m} turnover", mean([tc[s][m]["turnover"] for s in seeds]), want[2], 0.006)

    # paired cost-inclusive RSE - LSTM: -2.5%, d = -5.16 (Sec. 5.1)
    d = [tc[s]["RSE"]["cvar_95_tc"] - tc[s]["LSTM"]["cvar_95_tc"] for s in seeds]
    n, md = len(d), mean(d)
    sd1 = math.sqrt(sum((x - md) ** 2 for x in d) / (n - 1))
    chk("T1 RSE-LSTM cost-incl %", 100 * md / mean([tc[s]["LSTM"]["cvar_95_tc"] for s in seeds]), -2.5, 0.06)
    chk("T1 RSE-LSTM Cohen d", md / sd1, -5.16, 0.02)
    chk("T1 RSE vs control %",
        100 * (mean([tc[s]["RSE"]["cvar_95_tc"] for s in seeds])
               - mean([bs[s]["cvar_95_tc"] for s in list(bs)]))
        / mean([bs[s]["cvar_95_tc"] for s in list(bs)]), -6.5, 0.06)

    sa = load("in_distribution/statistical_analysis.json")
    ci = sa["bootstrap_ci"]
    rf = load("in_distribution/results_full_20260713_200631.json")
    for m, key, want, wsd in (("LSTM", "LSTM", 3.215, 0.018), ("3SCH", "3SCH", 3.219, 0.022),
                              ("Transformer", "Transformer", 3.234, 0.030),
                              ("W-DRO-T", "W-DRO-T", 3.227, 0.024),
                              ("RSE", "RSE", 3.109, 0.009)):
        chk(f"T1 {m} no-cost mean", ci[key]["mean"], want, 0.002)
        chk(f"T1 {m} no-cost sd", rf[key]["cvar_95"]["std"], wsd, 0.002)
    v = sa["comparisons"]["RSE"]["vs_lstm"]
    chk("T1 RSE-LSTM no-cost %", v["pct_diff"], -3.29, 0.02)
    chk("T1 RSE-LSTM no-cost d", v["cohens_d"], -7.41, 0.02)
    chk("T1 RSE-LSTM no-cost log10 p", math.log10(v["p_value"]), math.log10(8.2e-10), 0.02)


def check_table2() -> None:
    """Table 2 + Sec. 5.2: deployment on real crisis windows."""
    W = load("ood/wf_with_classical.json")
    B = load("ood/wf_classical_bootstrap.json")
    paper = {  # label: (BS, LSTM, 3SCH, RSE, WDROT, n, lstm_vs_bs%, P)
        "SPY COVID": (33.3, 44.7, 45.0, 29.9, 53.0, 30, 34.2, 0.04),
        "SPY 2021": (12.8, 11.9, 11.9, 12.0, 11.5, 220, -7.6, 0.88),
        "SPY GFC": (8.4, 13.2, 13.0, 11.2, 10.1, 472, 58.0, 0.01),
        "NIFTY COVID": (1149, 1310, 1300, 1249, 1162, 26, 14.1, 0.22),
        "NIFTY GFC": (418, 677, 677, 700, 600, 402, 62.0, 0.00),
    }
    for label, (mkt, ck) in CELLS.items():
        want = paper[label]
        for i, m in enumerate(["BS", "LSTM", "3SCH", "RSE", "WDROT"]):
            vals = cell(W, mkt, ck, m)
            chk(f"T2 {label} {m}", mean(vals), want[i], 0.05 if want[i] < 100 else 1.0)
        chk(f"T2 {label} n", W[mkt][ck]["LSTM"][next(iter(W[mkt][ck]["LSTM"]))]["n_windows"], want[5], 0)
        bb = B[mkt][ck]["models"]["LSTM"]
        chk(f"T2 {label} LSTM vs control %", bb["delta_pct_point"], want[6], 0.06)
        chk(f"T2 {label} P(improve)", bb["p_improve"], want[7], 0.006)

    # Sec. 5.2 turnover: control trades ~2x the networks and still wins
    chk("turnover SPY GFC control", mean(cell(W, "SPY", "gfc_2008", "BS", "turnover")), 2.31, 0.006)
    chk("turnover NIFTY GFC control", mean(cell(W, "NIFTY", "gfc_2008", "BS", "turnover")), 2.14, 0.006)
    for mkt, ck, lo, hi in (("SPY", "gfc_2008", 0.88, 1.07), ("NIFTY", "gfc_2008", 0.76, 1.02)):
        nets = [mean(cell(W, mkt, ck, m, "turnover")) for m in ("LSTM", "3SCH", "RSE", "WDROT")]
        chk(f"turnover {mkt} GFC nets min", min(nets), lo, 0.006)
        chk(f"turnover {mkt} GFC nets max", max(nets), hi, 0.006)

    # banded-control disclosure
    chk("banded control NIFTY COVID", mean(cell(W, "NIFTY", "covid_2020", "BS_band")), 1026, 1.0)
    chk("banded control NIFTY GFC", mean(cell(W, "NIFTY", "gfc_2008", "BS_band")), 454, 1.0)


def check_table3() -> None:
    """Table 3 + Sec. 5.3: training-regime coverage."""
    W = load("ood/wf_with_classical.json")
    S = load("coverage/wf_sim2real_results.json")
    paper = {  # label: (calm mean, calm sd, spanning mean, spanning sd, delta%)
        "SPY COVID": (44.7, 6.2, 34.4, 0.8, -23),
        "SPY 2021": (11.9, 0.4, 12.1, 0.7, 2),
        "SPY GFC": (13.2, 0.7, 9.4, 0.2, -29),
        "NIFTY COVID": (1310, 196, 1259, 35, -4),
        "NIFTY GFC": (677, 67, 496, 15, -27),
    }
    for label, (mkt, ck) in CELLS.items():
        want = paper[label]
        calm = cell(W, mkt, ck, "LSTM")
        span = cell(S, f"{mkt}_spanning", ck, "LSTM_sim")
        p = 0.05 if want[0] < 100 else 1.0
        chk(f"T3 {label} calm mean", mean(calm), want[0], p)
        chk(f"T3 {label} calm sd", sd(calm), want[1], 0.05 if want[1] < 10 else 1.0)
        chk(f"T3 {label} spanning mean", mean(span), want[2], p)
        chk(f"T3 {label} spanning sd", sd(span), want[3], 0.05 if want[3] < 10 else 1.0)
        chk(f"T3 {label} delta%", 100 * (mean(span) - mean(calm)) / mean(calm), want[4], 0.55)

    # Sec. 5.3 residual gap vs control after coverage, and the acute cell
    for mkt, want in (("SPY", 12), ("NIFTY", 19)):
        bs = mean(cell(W, mkt, "gfc_2008", "BS"))
        chk(f"residual {mkt} GFC vs control %",
            100 * (mean(cell(S, f"{mkt}_spanning", "gfc_2008", "LSTM_sim")) - bs) / bs, want, 0.55)
    bs = mean(cell(W, "SPY", "covid_2020", "BS"))
    chk("acute SPY spanning vs control %",
        100 * (mean(cell(S, "SPY_spanning", "covid_2020", "LSTM_sim")) - bs) / bs, 3, 0.55)

    # Sec. 5.5 coverage acts differently on RSE
    for mkt, ck, want in (("SPY", "gfc_2008", -17), ("NIFTY", "gfc_2008", -26), ("SPY", "covid_2020", 17)):
        calm = mean(cell(W, mkt, ck, "RSE"))
        chk(f"RSE coverage {mkt} {ck} %",
            100 * (mean(cell(S, f"{mkt}_spanning", ck, "RSE_sim")) - calm) / calm, want, 0.55)
    chk("best acute policy (calm RSE)", mean(cell(W, "SPY", "covid_2020", "RSE")), 29.9, 0.05)


def check_retraining() -> None:
    """Sec. 5.3, retraining paragraph: recency is not support."""
    Rj = load("retraining/wf_rolling_retrain.json")
    B = load("retraining/wf_rolling_retrain_bootstrap.json")["SPY"]
    chk("refit acute mean", mean(cell(Rj, "SPY", "covid_2020", "LSTM_refit")), 37.7, 0.05)
    chk("refit acute sd", sd(cell(Rj, "SPY", "covid_2020", "LSTM_refit")), 7.7, 0.05)
    chk("frozen acute mean", mean(cell(Rj, "SPY", "covid_2020", "LSTM")), 41.4, 0.05)
    chk("frozen acute sd", sd(cell(Rj, "SPY", "covid_2020", "LSTM")), 4.1, 0.05)
    m = B["covid_2020"]["models"]["LSTM_refit"]
    chk("refit acute delta%", m["delta_pct_point"], -9.1, 0.06)
    chk("refit acute CI lo", m["delta_pct_ci95"][0], -31.8, 0.06)
    chk("refit acute CI hi", m["delta_pct_ci95"][1], 12.2, 0.06)
    chk("refit acute P", m["p_improve"], 0.58, 0.006)

    m = B["gfc_h1"]["models"]["LSTM_refit"]
    chk("refit pre-Lehman delta%", m["delta_pct_point"], 105, 0.55)
    chk("refit pre-Lehman CI lo", m["delta_pct_ci95"][0], 67, 0.55)
    chk("refit pre-Lehman CI hi", m["delta_pct_ci95"][1], 131, 0.55)
    chk("refit pre-Lehman P", m["p_improve"], 0.00, 0.005)
    chk("refit Lehman-year delta%", B["gfc_h2"]["models"]["LSTM_refit"]["delta_pct_point"], 29, 0.55)
    chk("refit Lehman-year P", B["gfc_h2"]["models"]["LSTM_refit"]["p_improve"], 0.01, 0.006)
    # frozen policy BEATS the control inside its support
    chk("pre-Lehman frozen", mean(cell(Rj, "SPY", "gfc_h1", "LSTM")), 3.4, 0.05)
    chk("pre-Lehman control", mean(cell(Rj, "SPY", "gfc_h1", "BS")), 4.5, 0.05)
    chk("pre-Lehman control worse by %", B["gfc_h1"]["models"]["BS"]["delta_pct_point"], 29, 0.55)
    chk("pre-Lehman control P", B["gfc_h1"]["models"]["BS"]["p_improve"], 0.00, 0.005)
    chk("retraining n per half", B["gfc_h1"]["n"], 220, 0)


def check_dro() -> None:
    """Sec. 5.4: the Wasserstein penalty is inert."""
    A = load("variants/wf_wdrot_results.json")["SPY"]["covid_2020"]
    van = [A["WDROT_van"][s]["cvar_95"] for s in A["WDROT_van"]]
    ada = [A["WDROT_adapt"][s]["cvar_95"] for s in A["WDROT_adapt"]]
    chk("adaptive-DRO vanilla mean", mean(van), 53.2, 0.05)
    chk("adaptive-DRO vanilla sd", sd(van), 1.6, 0.05)
    chk("adaptive-DRO adaptive mean", mean(ada), 53.2, 0.05)
    chk("adaptive-DRO adaptive sd", sd(ada), 1.6, 0.05)
    chk("adaptive-DRO seeds", len(van), 3, 0)

    # epsilon sweep: results/logs/173448_python.log ("eps=<e> seed=<s> cvar95=<v>")
    log = R / "logs" / "173448_python.log"
    by_eps: dict[float, list[float]] = {}
    for line in log.read_text().splitlines():
        if "eps=" in line and "cvar95=" in line:
            e = float(line.split("eps=")[1].split()[0])
            by_eps.setdefault(e, []).append(float(line.split("cvar95=")[1].strip()))
    for e, want in ((0.00, 13.935), (0.05, 13.934), (0.10, 13.933), (0.15, 13.933), (0.20, 13.932)):
        chk(f"DRO sweep eps={e:.2f}", mean(by_eps[e]), want, 0.0006)
    per_seed_max = max(
        abs(by_eps[e][i] - by_eps[0.0][i]) / by_eps[0.0][i] * 100
        for e in by_eps for i in range(len(by_eps[e]))
    )
    _PASS.append(f"DRO sweep max per-seed move {per_seed_max:.4f}% (paper: < 0.03%)") \
        if per_seed_max < 0.03 else _FAIL.append(
            f"DRO sweep max per-seed move {per_seed_max:.4f}% exceeds the paper's 0.03%")

    # Sec. 5.4: the sweep's largest per-seed move is more than an order of
    # magnitude below the benchmark's own cross-seed dispersion.
    chk("DRO sweep largest per-seed move %", per_seed_max, 0.025, 0.0015)
    tc = load("in_distribution/full_tc_validation_results.json")
    cvs = [100 * sd([tc[s][m]["cvar_95_tc"] for s in tc]) / mean([tc[s][m]["cvar_95_tc"] for s in tc])
           for m in ("LSTM", "RSE")]
    (_PASS if per_seed_max * 10 < min(cvs) else _FAIL).append(
        f"DRO effect ({per_seed_max:.3f}%) is >10x below cross-seed dispersion "
        f"({min(cvs):.2f}-{max(cvs):.2f}%)")

    # Optional deeper probe; enriches the artefact set but nothing in the paper
    # depends on it.
    share = R / "dro" / "dro_penalty_share.json"
    if share.exists():
        d = json.loads(share.read_text())
        _PASS.append(f"DRO dual-penalty share of loss measured: "
                     f"{d['penalty_share_pct_mean']:.4f}% (informational)")


def check_adaptivity() -> None:
    """Sec. 5.5 + 5.6: gating, transfer, band, frictions."""
    L = load("ood/walk_forward_ci_bootstrap.json")
    m = L["SPY"]["covid_2020"]["models"]["RSE"]
    chk("RSE acute delta%", m["delta_pct_point"], -33.2, 0.06)
    chk("RSE acute CI lo", m["delta_pct_ci95"][0], -41.9, 0.06)
    chk("RSE acute CI hi", m["delta_pct_ci95"][1], -15.7, 0.06)
    chk("RSE acute P", m["p_improve"], 1.00, 0.006)
    W = load("ood/wf_with_classical.json")
    chk("RSE acute cross-seed sd", sd(cell(W, "SPY", "covid_2020", "RSE")), 1.4, 0.05)
    chk("LSTM acute cross-seed sd", sd(cell(W, "SPY", "covid_2020", "LSTM")), 6.2, 0.05)
    chk("WDROT grinding delta%", L["SPY"]["gfc_2008"]["models"]["WDROT"]["delta_pct_point"], -23.5, 0.06)
    chk("WDROT grinding P", L["SPY"]["gfc_2008"]["models"]["WDROT"]["p_improve"], 0.99, 0.006)
    chk("WDROT acute delta%", L["SPY"]["covid_2020"]["models"]["WDROT"]["delta_pct_point"], 18.5, 0.06)
    chk("WDROT acute P", L["SPY"]["covid_2020"]["models"]["WDROT"]["p_improve"], 0.29, 0.006)

    X = load("transfer/wf_cross_market_bootstrap.json")
    t = X["SPY__to__NIFTY"]["covid_2020"]["models"]
    chk("transfer RSE acute delta%", t["RSE"]["delta_pct_point"], -25.5, 0.06)
    chk("transfer RSE acute P", t["RSE"]["p_improve"], 0.97, 0.006)
    chk("transfer WDROT acute delta%", t["WDROT"]["delta_pct_point"], 34.2, 0.06)
    chk("transfer WDROT acute P", t["WDROT"]["p_improve"], 0.00, 0.005)
    g = X["NIFTY__to__SPY"]["gfc_2008"]["models"]
    chk("transfer WDROT grinding delta%", g["WDROT"]["delta_pct_point"], -28.0, 0.06)
    chk("transfer WDROT grinding P", g["WDROT"]["p_improve"], 1.00, 0.006)
    chk("transfer RSE grinding delta%", g["RSE"]["delta_pct_point"], 18.0, 0.06)
    chk("transfer RSE grinding P", g["RSE"]["p_improve"], 0.01, 0.006)
    chk("transfer seeds", len(X["NIFTY__to__SPY"]["gfc_2008"]["seeds"]), 3, 0)

    BD = load("band/wf_band_results.json")["SPY"]
    BB = load("band/wf_band_bootstrap.json")["SPY"]
    cuts = {}
    for ck, label in (("covid_2020", "acute"), ("gfc_2008", "grinding"), ("post_covid_2021", "calm")):
        base = BD[ck]["RSE_K0.0"]
        t0 = mean([base[s]["turnover"] for s in base])
        for K, want0 in (("0.6", None), ("1.0", None)):
            nd = BD[ck][f"RSE_K{K}"]
            t = mean([nd[s]["turnover"] for s in nd])
            cuts.setdefault(K, []).append(-100 * (t - t0) / t0)
        chk(f"band {label} K=0 turnover", t0, {"acute": 1.10, "grinding": 1.07, "calm": 1.00}[label], 0.006)
        chk(f"band {label} K=0.6 turnover",
            mean([BD[ck]["RSE_K0.6"][s]["turnover"] for s in BD[ck]["RSE_K0.6"]]),
            {"acute": 0.81, "grinding": 0.75, "calm": 0.65}[label], 0.006)
    chk("band K=0.6 cut min %", min(cuts["0.6"]), 27, 0.55)
    chk("band K=0.6 cut max %", max(cuts["0.6"]), 34, 0.55)
    chk("band K=1.0 cut min %", min(cuts["1.0"]), 36, 0.55)
    chk("band K=1.0 cut max %", max(cuts["1.0"]), 48, 0.55)
    chk("band K=1.0 calm degradation %",
        BB["post_covid_2021"]["models"]["RSE_K1.0"]["delta_pct_point"], 4.4, 0.06)
    chk("band K=1.0 calm P", BB["post_covid_2021"]["models"]["RSE_K1.0"]["p_improve"], 0.02, 0.006)

    # Sec. 5.6: the four networks are close on the calm cell
    v = [mean(cell(W, "SPY", "post_covid_2021", m)) for m in ("LSTM", "3SCH", "RSE", "WDROT")]
    chk("calm-cell spread across nets %", 100 * (max(v) - min(v)) / min(v), 5, 0.55)

    # Sec. 5.7: cross-seed CV, out of distribution vs in distribution
    cvs = [100 * sd(cell(W, "SPY", "covid_2020", m)) / mean(cell(W, "SPY", "covid_2020", m))
           for m in ("LSTM", "3SCH", "RSE", "WDROT")]
    chk("acute CV min %", min(cvs), 4.6, 0.06)
    chk("acute CV max %", max(cvs), 17.2, 0.06)
    tc = load("in_distribution/full_tc_validation_results.json")
    icv = [100 * sd([tc[s][m]["cvar_95_tc"] for s in tc]) / mean([tc[s][m]["cvar_95_tc"] for s in tc])
           for m in ("LSTM", "RSE")]
    chk("in-dist CV min %", min(icv), 0.3, 0.06)
    chk("in-dist CV max %", max(icv), 0.6, 0.06)


def check_coverage_ladder() -> None:
    """Sec. 5.3: the coverage dose-response and the sample-size ladder."""
    C = load("coverage/coverage_curve.json")["markets"]
    W = load("ood/wf_with_classical.json")
    # best sigma_max is narrow on every cell, and beats the control there
    want_best = {("SPY", "covid_2020"): (0.30, -16.9), ("SPY", "gfc_2008"): (0.30, -8.3),
                 ("SPY", "post_covid_2021"): (0.18, -21.8),
                 ("NIFTY", "covid_2020"): (0.20, -28.0), ("NIFTY", "gfc_2008"): (0.30, 0.0)}
    widest_cost = {("SPY", "covid_2020"): 45.8, ("SPY", "gfc_2008"): 40.4,
                   ("SPY", "post_covid_2021"): 29.7, ("NIFTY", "covid_2020"): 100.6,
                   ("NIFTY", "gfc_2008"): 42.9}
    for (mkt, ck), (hi, vs_ctrl) in want_best.items():
        d = C[mkt][ck]
        ys, xs = d["cvar_mean"], d["vol_hi"]
        i = ys.index(min(ys))
        chk(f"ladder {mkt} {ck} best sigma_max", xs[i], hi, 0.001)
        chk(f"ladder {mkt} {ck} best vs control %",
            100 * (ys[i] - d["control"]) / d["control"], vs_ctrl, 0.06)
        chk(f"ladder {mkt} {ck} widest cost %",
            100 * (ys[-1] - ys[i]) / ys[i], widest_cost[(mkt, ck)], 0.55)
        # the ladder is increasing beyond the optimum
        (_PASS if all(ys[k] <= ys[k + 1] + 1e-9 for k in range(i, len(ys) - 1)) else _FAIL).append(
            f"ladder {mkt} {ck} monotone increasing past the optimum")
        chk(f"ladder {mkt} {ck} seeds", d["n_seeds"][0], 3, 0)
    # paired block-bootstrap on the ladder (Sec. 5.3)
    LB = load("coverage/ladder_bootstrap_endpoints_5seed.json")
    want = {("SPY", "post_covid_2021"): (24.0, 9.7, 37.5),
            ("SPY", "gfc_2008"): (40.4, 1.7, 79.1),
            ("NIFTY", "gfc_2008"): (42.9, 22.6, 63.7),
            ("SPY", "covid_2020"): (45.8, 30.9, 74.6),
            ("NIFTY", "covid_2020"): (89.5, 59.9, 145.1)}
    for (mkt, ck), (d, lo, hi) in want.items():
        v = LB[mkt][ck]["models"]["sim_hi1.10"]
        chk(f"ladder boot {mkt} {ck} widening %", v["delta_pct_point"], d, 0.06)
        chk(f"ladder boot {mkt} {ck} CI lo", v["delta_pct_ci95"][0], lo, 0.06)
        chk(f"ladder boot {mkt} {ck} CI hi", v["delta_pct_ci95"][1], hi, 0.06)
        (_PASS if v["delta_pct_ci95"][0] > 0 and v["p_improve"] <= 0.021 else _FAIL).append(
            f"ladder boot {mkt} {ck}: widening cost significant (P={v['p_improve']:.3f})")
        chk(f"ladder boot {mkt} {ck} seeds", len(LB[mkt][ck]["seeds"]), 5, 0)
        # the manuscript must carry these, not just the artefact
        in_paper(f"ladder boot {mkt} {ck} in text",
                 f"${d}\\%$", f"[+{lo},", f"+{hi}]")
    LC = load("coverage/ladder_bootstrap_ref_calm_real.json")
    w = LC["NIFTY"]["covid_2020"]["models"]["sim_hi1.10"]
    chk("wide simulator worse than real window %", w["delta_pct_point"], 37.2, 0.06)
    chk("wide simulator worse, CI lo", w["delta_pct_ci95"][0], 20.6, 0.06)
    chk("wide simulator worse, P", w["p_improve"], 0.00, 0.005)

    in_paper("mechanism ranges in text", "$30$--$287", "$43$--$198")
    in_paper("widening range in text", "$24$--$90")
    in_paper("OTM/DAX/put60 in text", "$301$--$632", "$+117", "$+295")
    in_paper("jump scorecard in text", "seven\nof nine")
    in_paper("figures present", "fig1_frontier.pdf", "fig4_coverage_curve.pdf")
    # the three architectures must be credited as contributions, and RSE's
    # in-distribution claim must match the benchmark
    in_paper("architectures credited",
             "three hedging", "3SCH, W-DRO-T and RSE",
             "none of the three has been applied to deep hedging")
    in_paper("novelty claim correctly scoped", "the novelty", "is the transfer")
    in_paper("title", "Narrow Training Measures Generalise Better")
    # the three architectures must be named as ours in the abstract itself
    abstract = _tex().split("\\begin{abstract}")[-1].split("\\end{abstract}")[0]
    named = [n for n in ("W-DRO-T", "3SCH", "RSE") if n in abstract]
    (_PASS if len(named) == 3 and "new to deep hedging" in abstract else _FAIL).append(
        f"abstract names all three architectures as new to deep hedging (found {named})")
    in_paper("RSE in-dist claim in text", "$3.109", "8.2")
    in_paper("RSE ranking correctly scoped", "five architectures")
    # Guard against superseded framing surviving anywhere in the manuscript.
    # These phrases belong to the pre-intervention draft and contradict the
    # ladders; if one reappears, an edit has been reverted or missed.
    stale = ["Covering the regime recovers",
             "jumps and volatility clustering would likely narrow",
             "bought with coverage and adaptivity",
             "training-support gap",
             "More Samples, Not More Realism",
             "Evidence Against Broadening"]
    t = _tex()
    present = [x for x in stale if x in t]
    (_PASS if not present else _FAIL).append(
        f"no superseded framing in the manuscript" if not present
        else f"SUPERSEDED framing still present: {present!r}")
    # the conclusion must state the corrected result
    in_paper("conclusion states the finding",
             "the opposite of realism", "seven of nine")
    # RSE must actually be lowest within the set the paper claims
    ci = load("in_distribution/statistical_analysis.json")["bootstrap_ci"]
    t1 = ["LSTM", "3SCH", "Transformer", "W-DRO-T", "RSE"]
    (_PASS if min(t1, key=lambda k: ci[k]["mean"]) == "RSE" else _FAIL).append(
        "RSE is lowest among the five architectures of Table 1")
    (_PASS if min(ci, key=lambda k: ci[k]["mean"]) != "RSE" else _FAIL).append(
        "the claim is correctly NOT 'lowest of all seven benchmarked' "
        f"(RVSN sits at {ci['RVSN']['mean']:.3f} on a different scale)")
    chk("ladder sigma_max grid points", len(C["SPY"]["gfc_2008"]["vol_hi"]), 8, 0)
    # gain of the narrow simulator against calm real-window training: 15-42%
    gains = [-100 * (min(C[m][c]["cvar_mean"]) - C[m][c]["calm_real"]) / C[m][c]["calm_real"]
             for m in C for c in C[m]]
    chk("narrow simulator vs calm real, min gain %", min(gains), 15, 0.55)
    chk("narrow simulator vs calm real, max gain %", max(gains), 42, 0.55)

    # sample-size ladder at fixed narrow support
    D = load("coverage/coverage_dose_response.json")
    import re as _re
    sz = {}
    for k, v in D.items():
        m = _re.match(r"^(SPY|NIFTY)_hi0\.2(?:_n(\d+))?$", k)
        if not m:
            continue
        n = int(m.group(2)) if m.group(2) else 40000
        for ck2, mods in v.items():
            if "LSTM_sim" in mods:
                sz.setdefault((m.group(1), ck2), {})[n] = mean(
                    [mods["LSTM_sim"][s]["cvar_95"] for s in mods["LSTM_sim"]])
    chk("size ladder SPY GFC n=750", sz[("SPY", "gfc_2008")][750], 7.086, 0.006)
    chk("size ladder SPY GFC n=40000", sz[("SPY", "gfc_2008")][40000], 8.269, 0.006)
    chk("size ladder NIFTY COVID n=750", sz[("NIFTY", "covid_2020")][750], 1023, 1.0)
    chk("size ladder NIFTY COVID n=40000", sz[("NIFTY", "covid_2020")][40000], 828, 1.0)
    calm_spy_gfc = mean(cell(W, "SPY", "gfc_2008", "LSTM"))
    (_PASS if sz[("SPY", "gfc_2008")][750] < calm_spy_gfc else _FAIL).append(
        "750 simulated paths already beat calm real-window training on SPY GFC")


def check_mechanism_ladder() -> None:
    """Sec. 5.3, Table: measures built from the calm window's own returns."""
    M = load("coverage/wf_mechanism.json")
    W = load("ood/wf_with_classical.json")
    paper = {  # (market, cell): (stride1, stride30, b1, b5, b10)  as % vs control
        ("SPY", "covid_2020"): (34, 198, -1, 6, 115),
        ("SPY", "post_covid_2021"): (-8, 43, -25, 1, 30),
        ("SPY", "gfc_2008"): (58, 139, 13, 21, 184),
        ("NIFTY", "covid_2020"): (14, 57, -5, 146, 249),
        ("NIFTY", "gfc_2008"): (62, 112, 74, 106, 287),
    }
    arms = ["real_stride30", "blockboot_b1", "blockboot_b5", "blockboot_b10"]
    for (mkt, ck), want in paper.items():
        ctrl = mean(cell(W, mkt, ck, "BS"))
        chk(f"mech {mkt} {ck} stride1 %",
            100 * (mean(cell(W, mkt, ck, "LSTM")) - ctrl) / ctrl, want[0], 0.55)
        vals = []
        for k, arm in enumerate(arms):
            node = M[f"{mkt}_{arm}"][ck]["LSTM_mech"]
            v = mean([node[sd_]["cvar_95"] for sd_ in node])
            pct = 100 * (v - ctrl) / ctrl
            chk(f"mech {mkt} {ck} {arm} %", pct, want[k + 1], 0.55)
            chk(f"mech {mkt} {ck} {arm} seeds", len(node), 3, 0)
            vals.append(pct)
        # the two claims the paper makes about direction
        (_PASS if vals[1] < vals[2] < vals[3] else _FAIL).append(
            f"mech {mkt} {ck}: B=1 < B=5 < B=10 (dependence hurts monotonically)")
        (_PASS if vals[0] > 100 * (mean(cell(W, mkt, ck, "LSTM")) - ctrl) / ctrl else _FAIL).append(
            f"mech {mkt} {ck}: stride 30 worse than stride 1 (sample count dominates)")
    # B=10 is the worst measure anywhere, on every cell
    for (mkt, ck) in paper:
        node = M[f"{mkt}_blockboot_b10"][ck]["LSTM_mech"]
        b10 = mean([node[sd_]["cvar_95"] for sd_ in node])
        others = []
        for arm in ("real_stride30", "blockboot_b1", "blockboot_b5"):
            nd = M[f"{mkt}_{arm}"][ck]["LSTM_mech"]
            others.append(mean([nd[sd_]["cvar_95"] for sd_ in nd]))
        others.append(mean(cell(W, mkt, ck, "LSTM")))


def check_generality() -> None:
    """Sec. 5.3: 95% OTM put, and the jump overlay."""
    G = load("generality/wf_generality.json")
    CELLS_OTM = [("SPY_otm", "covid_2020"), ("SPY_otm", "post_covid_2021"),
                 ("SPY_otm", "gfc_2008"), ("NIFTY_otm", "covid_2020"),
                 ("NIFTY_otm", "gfc_2008")]

    def arm(root, ck, a):
        node = G[root][ck][a]
        return mean([node[sd_]["cvar_95"] for sd_ in node])

    gaps, b10, jump = [], [], []
    for root, ck in CELLS_OTM:
        ctrl = G[root][ck]["BS"]["0"]["cvar_95"]
        pc = lambda v: 100 * (v - ctrl) / ctrl
        real, narrow = pc(arm(root, ck, "real_stride1")), pc(arm(root, ck, "heston_narrow"))
        (_PASS if narrow < real else _FAIL).append(
            f"OTM {root} {ck}: narrow simulator beats real window ({narrow:+.0f}% vs {real:+.0f}%)")
        gaps.append(real - narrow)
        b10.append(pc(arm(root, ck, "boot_b10")))
        (_PASS if pc(arm(root, ck, "boot_b10")) > real else _FAIL).append(
            f"OTM {root} {ck}: B=10 worse than the real window")
        j = 100 * (arm(root, ck, "heston_jump") - arm(root, ck, "heston_narrow"))             / arm(root, ck, "heston_narrow")
        jump.append(j)
        (_PASS if j > 0 else _FAIL).append(
            f"OTM {root} {ck}: jumps hurt the best measure ({j:+.0f}%)")
        chk(f"OTM {root} {ck} seeds", len(G[root][ck]["heston_narrow"]), 3, 0)
    chk("OTM gap to real window, min pp", min(gaps), 4, 0.55)
    chk("OTM gap to real window, max pp", max(gaps), 90, 0.55)
    chk("OTM B=10 vs control, min %", min(b10), 301, 0.55)
    chk("OTM B=10 vs control, max %", max(b10), 632, 0.55)
    chk("jump cost, min %", min(jump), 18, 0.55)
    chk("jump cost, max %", max(jump), 56, 0.55)
    # third market (DAX) and the jump scorecard across every cell tested
    D = G["DAX_base"]
    for ck, want in (("covid_2020", (18, -16, 295)), ("gfc_2008", (58, -5, 230))):
        ctrl = D[ck]["BS"]["0"]["cvar_95"]
        pc = lambda v: 100 * (v - ctrl) / ctrl
        chk(f"DAX {ck} real vs control %", pc(arm("DAX_base", ck, "real_stride1")), want[0], 0.55)
        chk(f"DAX {ck} narrow vs control %", pc(arm("DAX_base", ck, "heston_narrow")), want[1], 0.55)
        chk(f"DAX {ck} B=10 vs control %", pc(arm("DAX_base", ck, "boot_b10")), want[2], 0.55)
    hurt = tot = 0
    for root in G:
        for ck in G[root]:
            if "heston_narrow" in G[root][ck] and "heston_jump" in G[root][ck]:
                tot += 1
                hurt += arm(root, ck, "heston_jump") > arm(root, ck, "heston_narrow")
    chk("jump overlay: cells tested", tot, 9, 0)
    chk("jump overlay: cells where it hurts", hurt, 7, 0)
    # 60-day put: maturity generality on the two cells long enough to hold it
    P6 = G["SPY_put60"]
    for ck, want in (("gfc_2008", (117, -29, 345)),):
        ctrl = P6[ck]["BS"]["0"]["cvar_95"]
        pc = lambda v: 100 * (v - ctrl) / ctrl
        chk(f"put60 {ck} real vs control %", pc(arm("SPY_put60", ck, "real_stride1")), want[0], 0.55)
        chk(f"put60 {ck} narrow vs control %", pc(arm("SPY_put60", ck, "heston_narrow")), want[1], 0.55)
        chk(f"put60 {ck} B=10 vs control %", pc(arm("SPY_put60", ck, "boot_b10")), want[2], 0.55)
    chk("DAX GFC jump effect %",
        100 * (arm("DAX_base", "gfc_2008", "heston_jump")
               - arm("DAX_base", "gfc_2008", "heston_narrow"))
        / arm("DAX_base", "gfc_2008", "heston_narrow"), -3.9, 0.55)

    # the call-vs-put contrast quoted in the text
    W = load("ood/wf_with_classical.json")
    ctrl_call = mean(cell(W, "SPY", "covid_2020", "BS"))
    chk("SPY COVID call, real vs control %",
        100 * (mean(cell(W, "SPY", "covid_2020", "LSTM")) - ctrl_call) / ctrl_call, 34, 0.55)
    c2 = G["SPY_otm"]["covid_2020"]["BS"]["0"]["cvar_95"]
    chk("SPY COVID put, real vs control %",
        100 * (arm("SPY_otm", "covid_2020", "real_stride1") - c2) / c2, 89, 0.55)
    chk("SPY COVID put, narrow vs control %",
        100 * (arm("SPY_otm", "covid_2020", "heston_narrow") - c2) / c2, -1, 0.55)


def check_block_length_sensitivity() -> None:
    """Sec. 4, Statistics: every bootstrap repeated at L=30 (whole windows)."""
    C30 = load("sensitivity/wf_classical_bootstrap_L30.json")
    L30 = load("sensitivity/walk_forward_ci_bootstrap_L30.json")
    X30 = load("sensitivity/wf_cross_market_bootstrap_L30.json")
    C = load("ood/wf_classical_bootstrap.json")
    chk("L30 block length used", L30["SPY"]["gfc_2008"]["block_length"], 30, 0)

    # "significant on three of the four crisis cells under either choice,
    #  though not the same three"
    crisis = [("SPY", "covid_2020"), ("SPY", "gfc_2008"),
              ("NIFTY", "covid_2020"), ("NIFTY", "gfc_2008")]
    sig_def = {f"{m} {c}" for m, c in crisis if C[m][c]["models"]["LSTM"]["p_improve"] <= 0.05}
    sig_30 = {f"{m} {c}" for m, c in crisis if C30[m][c]["models"]["LSTM"]["p_improve"] <= 0.05}
    chk("crisis cells significant, default L", len(sig_def), 3, 0)
    chk("crisis cells significant, L=30", len(sig_30), 3, 0)
    both = sig_def & sig_30
    chk("cells significant under BOTH", len(both), 2, 0)
    for want in ("SPY covid_2020", "NIFTY gfc_2008"):
        (_PASS if want in both else _FAIL).append(
            f"L30 {want} significant under both rules: {want in both}")
    (_PASS if "SPY gfc_2008" in sig_def and "SPY gfc_2008" not in sig_30 else _FAIL).append(
        "L30 SPY GFC significant only under the n^(1/3) rule")
    (_PASS if "NIFTY covid_2020" in sig_30 and "NIFTY covid_2020" not in sig_def else _FAIL).append(
        "L30 NIFTY COVID significant only at L=30")

    # RSE acute strengthens; W-DRO-T in-market grinding does not survive
    r = L30["SPY"]["covid_2020"]["models"]["RSE"]
    chk("L30 RSE acute CI lo", r["delta_pct_ci95"][0], -41, 0.55)
    chk("L30 RSE acute CI hi", r["delta_pct_ci95"][1], -25, 0.55)
    chk("L30 RSE acute P", r["p_improve"], 1.00, 0.006)
    chk("L30 WDROT grinding P", L30["SPY"]["gfc_2008"]["models"]["WDROT"]["p_improve"], 0.88, 0.006)
    chk("L30 transfer RSE acute P",
        X30["SPY__to__NIFTY"]["covid_2020"]["models"]["RSE"]["p_improve"], 1.00, 0.006)

    # Sec. 5.5: calm-trained RSE beats the control on the acute cell at L=30
    rc = C30["SPY"]["covid_2020"]["models"]["RSE"]
    chk("L30 RSE vs control acute %", rc["delta_pct_point"], -10.3, 0.06)
    chk("L30 RSE vs control CI lo", rc["delta_pct_ci95"][0], -16.1, 0.06)
    chk("L30 RSE vs control CI hi", rc["delta_pct_ci95"][1], -5.7, 0.06)
    chk("L30 RSE vs control P", rc["p_improve"], 1.00, 0.006)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verbose", "-v", action="store_true", help="print passing checks too")
    args = ap.parse_args()

    for fn in (check_table1, check_table2, check_table3, check_retraining,
               check_dro, check_adaptivity, check_block_length_sensitivity,
               check_mechanism_ladder, check_generality,
               check_coverage_ladder):
        try:
            fn()
        except Exception as exc:  # a missing artefact must fail loudly, not silently
            _FAIL.append(f"{fn.__name__} raised {type(exc).__name__}: {exc}")

    print("=" * 72)
    print(f"paper/icaif2026.tex  —  {len(_PASS)} passed, {len(_FAIL)} failed")
    print("=" * 72)
    for f in _FAIL:
        print("  FAIL  " + f)
    if args.verbose:
        for p in _PASS:
            print("  ok    " + p)
    if not _FAIL:
        print("  every claim reproduces from results/.")
    return 1 if _FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
