#!/usr/bin/env python
"""Calibration-resampling flip rate of one cell's verdict (H-S4). Runs the FINAL script study1/audit_20261208/tau_mc_uncertainty.py (4000 within-kind resamples of the 50 calibration draws, seed 0)
and converts its printed P(tau_a* < a_fe) into the flip rate = share of resamples in which tau_a falls on the other side of a_fe than the point estimate does.
  python -I flip_rate.py ANALYSIS_DIR R2/late OUT.json        (ANALYSIS_DIR holds results.json and calib5_R2_late.jsonl of analyze.py)"""
import json, os, re, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "..", "study1", "audit_20261208", "tau_mc_uncertainty.py")
def flip(d, cell):
    out = subprocess.run([sys.executable, "-I", SCRIPT, d, cell], capture_output=True, text=True, check=True).stdout
    m = re.search(r"ratio ([\d.eE+-]+);.*P\(tau_a\* < a_fe\) = ([\d.]+)", out)
    if not m: raise SystemExit("cannot parse tau_mc_uncertainty.py output:\n" + out)
    ratio, p = float(m.group(1)), float(m.group(2))             # ratio = a_fe / tau_a
    return dict(cell=cell, a_fe_over_tau_a=ratio, P_tau_below_a_fe=p, flip_rate=(1 - p) if ratio > 1 else p, B=4000, seed=0)
if __name__ == "__main__":
    r = flip(sys.argv[1], sys.argv[2]); json.dump(r, open(sys.argv[3], "w"), indent=1); print(r)
