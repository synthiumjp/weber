"""Anchors for the a_fe / a_ref ratio (descriptive): synthetic codes on G999 and on M555 (Pythia grid), d = 768, snr 1, 30 contexts, realistic noise, point a_fe (frozen statistic, no bootstrap, no calibration)
divided by the median a_fe of the registered reference code (log + 50% identity, mix_curved_f0.5) on the SAME grid (that is what a_ref measures). usage: anchors.py OUT.json [REPS=5]  (Studio, numcode on path)"""
import os, sys, json, time
os.environ.setdefault("OMP_NUM_THREADS", "2")
HOME = os.environ.get("CONSOLIDATED_ROOT") or os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))   # repo root (override: CONSOLIDATED_ROOT); sys.path.insert(0, HOME + "/numcode"); sys.path.insert(0, HOME + "/study1")
import numpy as np
from numcode import CVDist, codes5, h1rule
outp = sys.argv[1]; REPS = int(sys.argv[2]) if len(sys.argv) > 2 else 5
G557 = np.array([n for n in range(1, 558) if n not in (531, 541)]); G999 = np.arange(1, 1000)
CODES = ["mix_curved_f0.5", "log_curved", "pow0.3_line", "pow0.5_line", "mix_lin_f0.5", "lin_line", "id_p0.1"]
res = {}
for gname, G in (("M555", G557), ("G999", G999)):
    for lab in CODES:
        v = []
        for rep in range(REPS):
            H, Z, info = codes5.make_dataset(lab, rep, 3, 1.0, c=30, d=768, nums=G); cv = CVDist(H, dtype=np.float32); st = h1rule.h1_stats(cv, G, B=0, modes=("raw", "fe")); v.append(float(st["point"]["a_fe"])); del H, cv
        res[f"{gname}|{lab}"] = v; print(gname, lab, np.round(v, 4), flush=True); json.dump(res, open(outp, "w"), indent=1)
