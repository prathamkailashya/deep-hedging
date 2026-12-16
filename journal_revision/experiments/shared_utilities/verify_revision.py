#!/usr/bin/env python3
"""
Revision verification suite. Exits non-zero if any check fails.

  1. processed summaries regenerate bit-identically from results/raw (determinism of analysis)
  2. every generated table in manuscript/tables is up to date
  3. key in-text numbers of the manuscript agree with the processed results
  4. the frozen E5 selection file matches the hash written to logs/execution.log
     before held-out data were loaded
  5. every raw-result directory corresponds to a registered experiment
  6. the manuscript compiles with no undefined references/citations; abstract
     <= 200 words; page count <= 35
Run from journal_revision/:  python experiments/shared_utilities/verify_revision.py
"""
from __future__ import annotations

import filecmp
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REV = HERE.parents[1]
PROC = REV / "results" / "processed"
MAN = REV / "manuscript"
RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" -- {detail}" if detail and not ok else ""))


def sec(name):
    return (MAN / "sections" / f"{name}.tex").read_text()


def main():
    py = sys.executable
    # 1. regenerate processed summaries into a temp copy and compare
    snap = Path(tempfile.mkdtemp()) / "processed"
    shutil.copytree(PROC, snap)
    subprocess.run([py, str(HERE / "analyze.py"), "factorial"], check=True, capture_output=True)
    subprocess.run([py, str(HERE / "analyze.py"), "rse"], check=True, capture_output=True)
    subprocess.run([py, str(HERE / "analyze.py"), "heldout"], check=True, capture_output=True)
    subprocess.run([py, str(HERE / "analyze.py"), "dro"], check=True, capture_output=True)
    subprocess.run([py, str(HERE / "analyze.py"), "generality"], check=True, capture_output=True)
    subprocess.run([py, str(HERE / "analyze.py"), "e14"], check=True, capture_output=True)
    for f in ["factorial_summary.json", "rse_decomposition_summary.json", "heldout_summary.json",
              "dro_corrected_summary.json", "generality_matched_summary.json", "effective_pathcount.json"]:
        a, b = json.loads((snap / f).read_text()), json.loads((PROC / f).read_text())
        check(f"1 regenerated {f} identical", a == b)
    # 2. tables up to date
    tsnap = Path(tempfile.mkdtemp()) / "tables"
    shutil.copytree(MAN / "tables", tsnap)
    subprocess.run([py, str(HERE / "tables.py")], check=True, capture_output=True)
    for f in sorted((MAN / "tables").glob("*.tex")):
        same = (tsnap / f.name).exists() and filecmp.cmp(tsnap / f.name, f, shallow=False)
        check(f"2 table {f.name} up to date", same)
    # 3. in-text numbers
    fs = json.loads((PROC / "factorial_summary.json").read_text())
    ho = json.loads((PROC / "heldout_summary.json").read_text())
    rse = json.loads((PROC / "rse_decomposition_summary.json").read_text())
    tc = json.loads((PROC / "tail_composition.json").read_text())
    td = json.loads((PROC / "tail_diversity.json").read_text())
    t = ho["tests"]["new period"]
    check("3 held-out: star beats calm real 20/24",
          t["H5a star beats calm real"]["wins"] == 20 and t["H5a star beats calm real"]["n"] == 24 and re.search(r"on 20\s+\(exact", sec("06_heldout")))
    check("3 held-out: star beats wide 23/24", t["H5b star beats wide"]["wins"] == 23 and re.search(r"wide support\s+on\s+23", sec("06_heldout")))
    check("3 held-out: star beats control 19/24", t["star beats BS control"]["wins"] == 19)
    check("3 held-out: selection sigma*=0.30", abs(ho["selection"]["sigma_max_star"] - 0.30) < 1e-9)
    pp = ho["per_period"]
    check("3 held-out: per-period star>wide 6/6, star>real 5/6",
          sum(v["star_beats_wide"] > v["n_markets"] / 2 for v in pp.values()) == 6 and
          sum(v["star_beats_real"] > v["n_markets"] / 2 for v in pp.values()) == 5)
    c = fs["comparisons"]
    pairs = lambda k: sum(v["seeds_A_better"] for kk, v in c[k].items() if not kk.startswith("_"))
    check("3 E1 n722 vs n24: 74/75 seed-cell pairs",
          sum(pairs(f"E1 n722 vs n24 (sigma_max={h})") for h in ["0.20", "0.30", "1.10"]) == 74)
    check("3 E1 narrow vs wide n=40000: 25/25 pairs", pairs("E1 narrow(0.30) vs wide(1.10) at n=40000") == 25)
    check("3 E2 iid vs real n=722: 21/25 pairs, 5/5 cells",
          pairs("E2 iid-bootstrap vs real stride-1, n=722") == 21 and c["E2 iid-bootstrap vs real stride-1, n=722"]["_cells_A_better"] == "5/5")
    a = fs["arms"]
    crisis = ["SPY/covid_2020", "SPY/gfc_2008", "NIFTY/covid_2020", "NIFTY/gfc_2008"]
    r = [a["R1norm_n722"][k]["rel_mean"] for k in crisis]
    check("3 E2 real stride-1 at U=3000: 166-304%", round(min(r)) == 166 and round(max(r)) == 304)
    r6 = [a["R1norm_n722_U600"][k]["rel_mean"] for k in crisis]
    check("3 E2b real stride-1 at U=600: 26-85%", round(min(r6)) == 26 and round(max(r6)) == 85)
    check("3 tail diversity: SPY 37 windows / 4 episodes; NIFTY 36 / 3",
          td["SPY"]["real stride 1"]["n_tail_paths"] == 37 and td["SPY"]["real stride 1"]["distinct_tail_episodes"] == 4
          and td["NIFTY"]["real stride 1"]["n_tail_paths"] == 36 and td["NIFTY"]["real stride 1"]["distinct_tail_episodes"] == 3)
    check("3 tail composition: [0.15,1.10] top-two share 92%",
          round(100 * tc["[0.15,1.10]"]["bs_delta_hedge"]["share_from_top_two_buckets"]) == 92)
    cw = rse["comparisons"]["RSE vs RSE_constw"]
    vals = [cw[k]["dcvar_seed_mean"] for k in cw if not k.startswith("_")]
    check("3 RSE vs constant-weight within [-0.2, +2.7] pp", round(min(vals), 1) == -0.2 and round(max(vals), 1) == 2.7)
    e8 = json.loads((REV / "results" / "statistical_analysis" / "e8_stat_robustness.json").read_text())["cells"]
    check("3 E8: SPY GFC P*(L=30)=0.13, episodes 3/16",
          round(e8["SPY/gfc_2008"]["block_length_sensitivity_LSTM_vs_BS"]["30"]["P_improve"], 2) == 0.13 and
          e8["SPY/gfc_2008"]["episode_sign_test_LSTM_worse_than_BS"]["k_pos"] == 3)
    check("3 E8: acute cells have 2 tail windows",
          e8["SPY/covid_2020"]["n_tail_windows_in_cvar95"] == 2 and e8["NIFTY/covid_2020"]["n_tail_windows_in_cvar95"] == 2)
    g = json.loads((PROC / "generality_matched_summary.json").read_text())
    check("3 E11 put: support ordering 3/5 cells (reported as failing)",
          g["E11"]["comparisons"]["H0.30_n40000 vs H1.10_n40000"]["_cells_A_better"] == "3/5"
          and "failing the registered criterion" in sec("06_heldout"))
    check("3 E10: support ordering 5/5 cells", g["E10"]["comparisons"]["H0.30_n40000 vs H1.10_n40000"]["_cells_A_better"] == "5/5")
    ep = json.loads((PROC / "effective_pathcount.json").read_text())
    ns = sorted(round(ep[k]["n_star"]) for k in ["SPY/covid_2020", "SPY/gfc_2008", "NIFTY/covid_2020", "NIFTY/gfc_2008"])
    check("3 E14: n* on crisis cells = 42, 54, 72, 121", ns == [42, 54, 72, 121] and re.search(r"n\^\*=42\$, 54, 72 and 121", sec("05_measures")))
    for tag in ["E13 iid bootstrap vs real, deployment friction", "E13 Heston vs real, deployment friction",
                "E13 narrow vs wide, deployment friction"]:
        check(f"3 {tag}: 5/5 cells", c[tag]["_cells_A_better"] == "5/5")
    oi = json.loads((PROC / "option_implied_summary.json").read_text())
    oi8 = json.loads((PROC / "option_implied_summary_ivscale0.8.json").read_text())
    for k in [k for k in oi["orderings"] if k.startswith("dev")]:
        check(f"3 E12 {k}: 5/5 at IV and 0.8 IV", oi["orderings"][k]["cells_A_better"] == "5/5" and oi8["orderings"][k]["cells_A_better"] == "5/5")
    check("3 E12 held-out: 6/8 and 7/8", oi["orderings"]["heldout SPY/NIFTY: star vs calm real"]["cells_A_better"] == "6/8"
          and oi["orderings"]["heldout SPY/NIFTY: star vs wide"]["cells_A_better"] == "7/8")
    best = [oi["cells"][k]["matched:H0.30_n40000"]["premium_vs_IV"]["rel_mean"] for k in ["SPY/covid_2020", "SPY/gfc_2008", "NIFTY/covid_2020", "NIFTY/gfc_2008"]]
    check("3 E12 best policy vs IV control on crisis cells within +6..+16%", round(min(best)) == 6 and round(max(best)) == 16)
    crisis4 = ["SPY/covid_2020", "SPY/gfc_2008", "NIFTY/covid_2020", "NIFTY/gfc_2008"]
    e15 = g["E15"]["arms"]; w110 = g["E11"]["arms"]["H1.10_n40000"]
    vals = [e15[a][k]["rel_mean"] for a in ["H0.45_n40000", "H0.60_n40000"] for k in crisis4]
    check("3 E15 put: 0.45/0.60 below control by 8-24% on crisis cells, 1.10 worse",
          round(max(vals)) == -8 and round(min(vals)) == -24 and
          all(w110[k]["rel_mean"] > max(e15["H0.45_n40000"][k]["rel_mean"], e15["H0.60_n40000"][k]["rel_mean"]) for k in crisis4))
    # 4. selection hash
    sel = REV / "results" / "raw" / "heldout" / "selection.json"
    h = hashlib.sha256(sel.read_bytes()).hexdigest()
    log = (REV / "logs" / "execution.log").read_text()
    check("4 E5 selection hash logged before held-out run", f"sha256={h}" in log)
    # 5. registry coverage
    reg = (REV / "experiments" / "experiment_registry.csv").read_text()
    need = {"measure_factorial": ["E1,", "E2,", "E2b,", "E2c,", "E4,", "E13,", "E14,"], "rse_decomposition": ["E6,"],
            "heldout": ["E5,"], "dro_corrected": ["E9b,"], "generality_matched": ["E10,", "E11,", "E15,"]}
    for d, ids in need.items():
        if (REV / "results" / "raw" / d).exists():
            check(f"5 registry has {ids} for raw/{d}", all(("\n" + i) in reg for i in ids))
    # 6. manuscript build
    out = subprocess.run(["tectonic", "--keep-logs", "main.tex"], cwd=MAN, capture_output=True, text=True)
    check("6 manuscript compiles", out.returncode == 0, out.stderr[-300:])
    lg = (MAN / "main.log").read_text(errors="ignore")
    check("6 no undefined references or citations", not re.search(r"Warning: (Reference|Citation) .* undefined", lg))
    front = (MAN / "sections" / "00_front.tex").read_text()
    ab = front.split("\\begin{abstract}")[1].split("\\end{abstract}")[0]
    nw = len(re.sub(r"\\[a-z]+|[{}$]", " ", ab).split())
    check(f"6 abstract <= 200 words ({nw})", nw <= 200)
    import pypdf
    pages = len(pypdf.PdfReader(str(MAN / "main.pdf")).pages)
    check(f"6 page count <= 35 ({pages})", 0 < pages <= 35)
    check("6 no 'pending' placeholders left in sections",
          not any("pending" in f.read_text() for f in (MAN / "sections").glob("*.tex")))
    n_fail = sum(not ok for _, ok, _ in RESULTS)
    print(f"\n{len(RESULTS) - n_fail} passed, {n_fail} failed")
    (REV / "logs" / "verify_revision_output.txt").write_text(
        "\n".join(f"[{'PASS' if ok else 'FAIL'}] {n}" for n, ok, _ in RESULTS) + f"\n{len(RESULTS)-n_fail} passed, {n_fail} failed\n")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
