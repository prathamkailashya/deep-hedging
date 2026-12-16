#!/usr/bin/env python3
"""
E12 -- option-implied pricing and an implied-volatility control (registered before running).

Public historical traded-option information: exchange implied-volatility indices
computed from traded option prices (Cboe VIX and VIX3M for the S&P 500 / SPY,
from 2007; NSE India VIX for NIFTY-50, from 3 March 2008). yfinance serves only
currently listed option chains, so historical chains are not available.

(a) Premium at market-implied volatility. For each window i (start date d_i,
    expiry date e_i = date of the window's last close), the written ATM call is
    priced at IV_i: Black-Scholes with r = 0 (as in the features), K = S0_i,
    tau_i = (e_i - d_i)/365 calendar years, IV_i = VIX/VIX3M interpolated in total
    variance to tau_i (SPY) or India VIX (NIFTY). Premium-inclusive P&L =
    stored per-window P&L + premium_i, for every stored run; the premium is the
    same for every policy within a window.
(b) Implied-volatility control: delta_k = Phi(d1(IV_k)) using the daily implied
    vol (VIX/VIX3M interpolated to the remaining calendar maturity; India VIX
    flat) and the same tau grid as the features, evaluated with the original P&L
    formula and costs.
(c) Proxy check: today's SPY at-the-money implied vol from the listed chain
    (yfinance snapshot, nearest expiry to 42 calendar days) vs the VIX/VIX3M
    interpolation on the latest available date.

Output: results/processed/option_implied_summary.json
"""
from __future__ import annotations

import glob
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "shared_utilities"))
import harness as H  # noqa: E402

REV = H.REV
RAW = REV / "results" / "raw"
import os
IV_SCALE = float(os.environ.get("IV_SCALE", "1.0"))   # sensitivity: VIX overstates ATM implied vol (skew)
OUT = REV / "results" / "processed" / ("option_implied_summary.json" if IV_SCALE == 1.0
                                       else f"option_implied_summary_ivscale{IV_SCALE:g}.json")
IVSPAN = ("2007-01-01", "2026-12-01")
INDIA_VIX_START = "2008-03-03"


def iv_series(ticker):
    H.cached_close(ticker, *IVSPAN)
    f = H.DATA_DIR / f"{ticker.replace('^', 'IDX_')}_{IVSPAN[0]}_{IVSPAN[1]}.csv"
    s = pd.read_csv(f, index_col=0)["close"]
    s.index = pd.to_datetime(s.index)
    return s / 100.0


VIX, VIX3M, INVIX = iv_series("^VIX"), iv_series("^VIX3M"), iv_series("^INDIAVIX")


def iv_at(market, date, tau):
    v = _iv_at(market, date, tau)
    return v * IV_SCALE if np.isfinite(v) else v


def _iv_at(market, date, tau):
    """Implied vol for maturity tau (years) known at `date` (last value on or before date)."""
    if market == "SPY":
        v1 = VIX.loc[:date]; v2 = VIX3M.loc[:date]
        if v1.empty or v2.empty:
            return np.nan
        s1, s2 = v1.iloc[-1], v2.iloc[-1]
        t1, t2 = 30 / 365, 93 / 365
        w = s1 ** 2 * t1 + (s2 ** 2 * t2 - s1 ** 2 * t1) * (tau - t1) / (t2 - t1)
        return float(math.sqrt(max(w, 1e-8) / max(tau, 1e-8)))
    if market == "NIFTY":
        v = INVIX.loc[:date]
        if v.empty or pd.Timestamp(date) < pd.Timestamp(INDIA_VIX_START):
            return np.nan
        return float(v.iloc[-1])
    return np.nan


def bs_call(S, K, tau, sig):
    if not np.isfinite(sig) or tau <= 0:
        return np.nan
    sd = sig * math.sqrt(tau)
    d1 = (math.log(S / K) + 0.5 * sd * sd) / sd
    return S * norm.cdf(d1) - K * norm.cdf(d1 - sd)


def cell_windows(market, start, end):
    closes = H.cached_close(H.MARKETS[market]["ticker"], start, end)
    f = H.DATA_DIR / f"{H.MARKETS[market]['ticker'].replace('^', 'IDX_')}_{start}_{end}.csv"
    dates = pd.to_datetime(pd.read_csv(f, index_col=0).index)
    N = H.N_STEPS
    starts = list(range(0, len(closes) - N - 1))
    prem, ok, ivctl_pnl = [], [], []
    c = H.MARKETS[market]["c_tc"]
    for i in starts:
        d0, de = dates[i], dates[i + N]
        tau0 = (de - d0).days / 365
        iv0 = iv_at(market, d0, tau0)
        S = closes[i:i + N + 1]; K = S[0]
        prem.append(bs_call(S[0], K, tau0, iv0))
        # implied-vol control on the same window (same tau grid as the features)
        taus = np.linspace(N / 252.0, 0, N)
        deltas = []
        good = np.isfinite(iv0)
        for k in range(N):
            ivk = iv_at(market, dates[i + k], max((de - dates[i + k]).days / 365, 1 / 365))
            if not np.isfinite(ivk):
                good = False; ivk = 0.2
            ivk = min(max(ivk, 0.05), 1.5)
            t = max(taus[k], 1e-8)
            d1 = (math.log(S[k] / K) + 0.5 * ivk ** 2 * t) / (ivk * math.sqrt(t))
            deltas.append(norm.cdf(d1))
        deltas = np.array(deltas)
        gains = (deltas * np.diff(S)).sum()
        dch = np.abs(np.diff(np.concatenate([[0.0], deltas])))
        cost = c * (dch * S[:-1]).sum()
        ivctl_pnl.append(-max(S[-1] - K, 0.0) + gains - cost)
        ok.append(bool(good))
    return np.array(prem), np.array(ok), np.array(ivctl_pnl)


def cvar(x):
    x = np.asarray(x, float)
    return float(-x[x <= np.percentile(x, 5)].mean())


def main():
    cells = {"SPY": {**H.DEV_CELLS, "euro_2011": ("2011-07-01", "2011-12-31"), "china_2015": ("2015-08-01", "2016-02-29"),
                     "bear_2022": ("2022-01-01", "2022-10-31"), "tariff_2025": ("2025-03-01", "2025-05-31")},
             "NIFTY": {"covid_2020": H.DEV_CELLS["covid_2020"], "gfc_2008": H.DEV_CELLS["gfc_2008"],
                       "euro_2011": ("2011-07-01", "2011-12-31"), "china_2015": ("2015-08-01", "2016-02-29"),
                       "bear_2022": ("2022-01-01", "2022-10-31"), "tariff_2025": ("2025-03-01", "2025-05-31")}}
    W = {}
    for mk, cs in cells.items():
        for c, (s, e) in cs.items():
            prem, ok, ivp = cell_windows(mk, s, e)
            W[(mk, c)] = {"prem": prem, "ok": ok, "ivctl": ivp}
    # gather stored runs: (source, arm) -> (mk, cell) -> seed -> pnl
    runs = {}
    orig = json.loads((H.ORIG / "results" / "ood" / "wf_with_classical.json").read_text())
    for mk, cs in orig.items():
        for c, ms in cs.items():
            for m, sd in ms.items():
                for s, v in sd.items():
                    runs.setdefault(("ICAIF", m), {}).setdefault((mk, c), {})[s] = np.array(v["pnl"])
    for f in glob.glob(str(RAW / "measure_factorial" / "*.json")):
        d = json.loads(Path(f).read_text())
        for c, v in d["cells"].items():
            runs.setdefault(("matched", d["arm"]), {}).setdefault((d["market"], c), {})[str(d["seed"])] = np.array(v["pnl"])
    for f in glob.glob(str(RAW / "heldout" / "*__*__*.json")):
        d = json.loads(Path(f).read_text())
        if d["market"] not in ("SPY", "NIFTY"):
            continue
        for c, v in d["cells"].items():
            runs.setdefault(("heldout", d["arm"]), {}).setdefault((d["market"], c), {})[str(d["seed"])] = np.array(v["pnl"])
    rv_ctl = {}
    for (mk, c) in W:
        s, e = cells[mk][c]
        rv_ctl[(mk, c)] = np.array(H.evaluate(H.BSDelta(), mk, s, e)["pnl"])

    def rel(arm_runs, key, premium, control):
        w = W[key]; m = w["ok"]
        if m.sum() < 26:
            return None
        ctl = control[m] + (w["prem"][m] if premium else 0)
        vals = []
        for sd, p in arm_runs.items():
            if len(p) != len(m):
                return None
            vals.append(cvar(p[m] + (w["prem"][m] if premium else 0)))
        return {"rel_mean": float(100 * (np.mean(vals) / cvar(ctl) - 1)),
                "per_seed": {sd: float(100 * (v / cvar(ctl) - 1)) for sd, v in zip(arm_runs, vals)},
                "n_windows": int(m.sum())}

    out = {"note": "premium at implied vol (VIX/VIX3M interpolated; India VIX); NIFTY GFC restricted to windows from 2008-03-03",
           "cells": {}, "controls": {}, "orderings": {}}
    for key in W:
        k = f"{key[0]}/{key[1]}"
        w = W[key]; m = w["ok"]
        out["controls"][k] = {"n_windows_with_iv": int(m.sum()), "n_windows": int(len(m)),
                              "mean_premium": float(np.nanmean(w["prem"][m])) if m.sum() else None,
                              "rv_control_cvar_zero_premium": cvar(rv_ctl[key][m]) if m.sum() else None,
                              "rv_control_cvar_with_premium": cvar(rv_ctl[key][m] + w["prem"][m]) if m.sum() else None,
                              "iv_control_cvar_with_premium": cvar(w["ivctl"][m] + w["prem"][m]) if m.sum() else None}
    arms = [("ICAIF", "LSTM"), ("ICAIF", "RSE"), ("matched", "R1norm_n722"), ("matched", "H0.30_n40000"),
            ("matched", "H1.10_n40000"), ("matched", "H0.30_n722"), ("matched", "H0.30_n24"), ("matched", "B1_n722"),
            ("heldout", "calm_real"), ("heldout", "sim_star_0.30"), ("heldout", "sim_wide_1.10")]
    for src, arm in arms:
        for key in W:
            if (src, arm) in runs and key in runs[(src, arm)]:
                k = f"{key[0]}/{key[1]}"
                out["cells"].setdefault(k, {})[f"{src}:{arm}"] = {
                    "zero_premium_vs_RV": rel(runs[(src, arm)][key], key, False, rv_ctl[key]),
                    "premium_vs_RV": rel(runs[(src, arm)][key], key, True, rv_ctl[key]),
                    "premium_vs_IV": rel(runs[(src, arm)][key], key, True, W[key]["ivctl"])}

    def ordering(a, b, keys):
        res = {}
        for k in keys:
            ca, cb = out["cells"].get(k, {}).get(a), out["cells"].get(k, {}).get(b)
            if not ca or not cb or not ca["premium_vs_IV"] or not cb["premium_vs_IV"]:
                continue
            pa, pb = ca["premium_vs_IV"]["per_seed"], cb["premium_vs_IV"]["per_seed"]
            sd = sorted(set(pa) & set(pb), key=int)
            res[k] = {"diff_pp": float(np.mean([pa[s] - pb[s] for s in sd])), "seeds_A_better": sum(pa[s] < pb[s] for s in sd), "seeds": len(sd)}
        w = sum(v["diff_pp"] < 0 for v in res.values())
        return {"cells": res, "cells_A_better": f"{w}/{len(res)}"}
    dev = [f"SPY/{c}" for c in H.DEV_CELLS] + ["NIFTY/covid_2020", "NIFTY/gfc_2008"]
    ho = [f"{m}/{c}" for m in ["SPY", "NIFTY"] for c in ["euro_2011", "china_2015", "bear_2022", "tariff_2025"]]
    out["orderings"] = {
        "dev: Heston[.15,.30] n40k vs [.15,1.10] n40k": ordering("matched:H0.30_n40000", "matched:H1.10_n40000", dev),
        "dev: Heston n722 vs n24": ordering("matched:H0.30_n722", "matched:H0.30_n24", dev),
        "dev: iid bootstrap vs real windows (n722)": ordering("matched:B1_n722", "matched:R1norm_n722", dev),
        "dev: Heston n40k vs real windows": ordering("matched:H0.30_n40000", "matched:R1norm_n722", dev),
        "heldout SPY/NIFTY: star vs calm real": ordering("heldout:sim_star_0.30", "heldout:calm_real", ho),
        "heldout SPY/NIFTY: star vs wide": ordering("heldout:sim_star_0.30", "heldout:sim_wide_1.10", ho)}
    # (c) proxy check on today's listed SPY chain
    if IV_SCALE != 1.0:
        OUT.write_text(json.dumps(out, indent=1))
        print(json.dumps({k: v["cells_A_better"] for k, v in out["orderings"].items()}, indent=1)); return
    try:
        import yfinance as yf
        t = yf.Ticker("SPY")
        spot = float(t.history(period="1mo")["Close"].dropna().iloc[-1])
        if not np.isfinite(spot):
            raise RuntimeError("no valid SPY spot")
        today = pd.Timestamp.today().normalize()
        exps = [pd.Timestamp(x) for x in t.options]
        tgt = min(exps, key=lambda x: abs((x - today).days - 42))
        ch = t.option_chain(tgt.strftime("%Y-%m-%d"))
        def atm_iv(df):
            df = df[(df["bid"] > 0) & (df["ask"] > 0)]
            return float(df.iloc[(df["strike"] - spot).abs().argsort()[:2]]["impliedVolatility"].mean())
        chain_iv = 0.5 * (atm_iv(ch.calls) + atm_iv(ch.puts))
        vx = yf.download("^VIX", period="1mo", progress=False, auto_adjust=True)["Close"].dropna().iloc[-1]
        vx3 = yf.download("^VIX3M", period="1mo", progress=False, auto_adjust=True)["Close"].dropna().iloc[-1]
        vx, vx3 = float(np.asarray(vx).ravel()[0]) / 100, float(np.asarray(vx3).ravel()[0]) / 100
        tau = (tgt - today).days / 365
        w = vx ** 2 * 30 / 365 + (vx3 ** 2 * 93 / 365 - vx ** 2 * 30 / 365) * (tau - 30 / 365) / (63 / 365)
        snap = REV / "data" / "raw" / f"SPY_chain_snapshot_{today.date()}_{tgt.date()}.csv"
        pd.concat([ch.calls.assign(type="call"), ch.puts.assign(type="put")]).to_csv(snap, index=False)
        out["proxy_check"] = {"date": str(today.date()), "expiry": str(tgt.date()), "days": int((tgt - today).days),
                              "spy_spot": spot, "chain_atm_iv": chain_iv, "vix": vx, "vix3m": vx3,
                              "vix_interp_iv": float(math.sqrt(max(w, 1e-8) / tau)), "snapshot_file": snap.name,
                              "note": "VIX is a variance-swap (model-free) rate and includes the skew premium; ATM implied vol is typically below it"}
    except Exception as ex:
        out["proxy_check"] = {"error": f"{type(ex).__name__}: {ex}"}
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps({"controls": out["controls"], "orderings": {k: v["cells_A_better"] for k, v in out["orderings"].items()},
                      "proxy": out["proxy_check"]}, indent=1))


if __name__ == "__main__":
    main()
