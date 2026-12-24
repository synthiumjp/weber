"""Nested-grid profile (descriptive; run on the Studio, read-only on stored states). For one model at R2/early: band D (per-layer normalised, context bootstrap B), then for several item grids:
a_fe point + 95% context-bootstrap CI (h1rule.stats_from_D, the frozen statistic), share_mag point + CI (decomp.decompose, nonparam=False for the bootstrap), and the point a_fe / a_ref with a_ref
fixed at the measured value 0.0185 (a_ref is nearly grid-constant, 0.0180 on 999 and 0.0185 on 555 items; no calibration is run here, so the ratio is APPROXIMATE).
usage: grid_profile.py ROOT OUT.json [B=40] [band=early] [readout=R2]"""
import os, sys, json, time
ROOT = os.environ.get("CONSOLIDATED_ROOT") or os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))   # repo root (override: CONSOLIDATED_ROOT)
sys.path.insert(0, os.path.join(ROOT, "study1")); sys.path.insert(0, os.path.join(ROOT, "numcode"))
import numpy as np
import analyze
from analyze import s1io, ampctl, CVDist
from numcode import h1rule, decomp
root, outp = sys.argv[1], sys.argv[2]; B = int(sys.argv[3]) if len(sys.argv) > 3 else 40; band = sys.argv[4] if len(sys.argv) > 4 else "early"; ro = sys.argv[5] if len(sys.argv) > 5 else "R2"
meta = s1io.load_meta(root); items = np.load(os.path.join(root, "items.npy")); carrier = np.load(os.path.join(root, "carrier_ids.npy")); n = len(items); c = meta["n_ctx"]
ms, _ = analyze.draw_boot(c, n, B, 20261210)
acc = ampctl.BandAccumulator(n, B)
for l in meta["bands"][band]:
    mm = s1io.open_layer(root, ro, l); Hh = np.array(mm[np.arange(n)], dtype=np.float32); Hh = analyze.remove_carrier_mean(Hh, carrier[np.arange(n)]); cv = CVDist(Hh, dtype=np.float32); del Hh
    D = cv.D(); Dmb = np.empty((B, n, n), np.float32)
    for b in range(B): Dmb[b] = cv.D(ms[b])
    acc.add(D, Dmb, layer=l, readout=ro); del cv, Dmb
Db, Dm, scales = acc.result(); Db = np.asarray(Db, float)
GR = {"1..278": lambda x: x <= 278, "1..557 (M555)": lambda x: (x <= 557) & (x != 531) & (x != 541), "1..999 (G999)": lambda x: x >= 1, "100..557": lambda x: (x >= 100) & (x <= 557) & (x != 531) & (x != 541)}
AREF = 0.0185; res = dict(root=root, B=B, a_ref_assumed=AREF, grids={})
for name, f in GR.items():
    keep = np.flatnonzero(f(items)); nums = items[keep]; t0 = time.time()
    def st(Dx):
        Dk = Dx[np.ix_(keep, keep)]; p = h1rule.stats_from_D(Dk, nums)
        try: sm = decomp.decompose(Dk, nums, nonparam=False)["share_mag"]
        except Exception as e: sm = float("nan")
        return float(p["a_fe"]), float(sm)
    a0, s0 = st(Db); bs = np.array([st(np.asarray(Dm[b], float)) for b in range(B)])
    res["grids"][name] = dict(n_items=int(len(keep)), a_fe=a0, a_fe_ci=[float(np.nanpercentile(bs[:, 0], 2.5)), float(np.nanpercentile(bs[:, 0], 97.5))], ratio_approx=a0 / AREF,
                              ratio_ci=[float(np.nanpercentile(bs[:, 0], 2.5)) / AREF, float(np.nanpercentile(bs[:, 0], 97.5)) / AREF], share_mag=s0, share_mag_ci=[float(np.nanpercentile(bs[:, 1], 2.5)), float(np.nanpercentile(bs[:, 1], 97.5))], secs=round(time.time() - t0))
    print(name, {k: v for k, v in res["grids"][name].items()}, flush=True); json.dump(res, open(outp, "w"), indent=1)
