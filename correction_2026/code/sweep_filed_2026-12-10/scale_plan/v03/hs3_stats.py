#!/usr/bin/env python
"""H-S3 statistics (v0.2), computed from STORED hidden states (no model run). Run on the machine that holds the extraction root.
  hs3_stats.py --root ROOT --readouts R2,R1 --grid 999|557 --B 200 --out OUT.json [--study1 DIR]
Definitions (frozen in the registration; see SCALE_STUDY_PLAN_v0.2 section 4, H-S3):
  D        = per-layer-normalised band-mean cross-validated squared distance (analyze.band_distances route: carrier-mean removal, CVDist,
             ampctl.BandAccumulator), computed on the item grid (999: all items; 557: 1..557 minus 531, 541), bootstrap = B context draws.
  R_w(r)   = mean_cross d2 / mean_within d2, lag 3, window w = 8:  cross  = d2(a, a+3) for a = r-3, r-2, r-1               (3 pairs)
                                                                  within = d2(a, a+3) for a = r-8..r-4 and a = r..r+4      (10 pairs)
             (16 items r-8..r+7; for r = 100 the same left/right asymmetry in ln-step cancels to < 0.5%)
  ratio_ii = the frozen six-item statistic of boundary_step.py (reproduced here as a check; unchanged definition)
  S_round  = ln R_w(100) - mean_{r in H} ln R_w(r),   H = round hundreds 200..900 (grid 557: 200..500)
  S_gen    = ln R_w(100) - mean_{r in N} ln R_w(r),   N = non-multiples of 10 in 108..(max-8) (arbitrary locations, same geometry)
  p_N      = (1 + #{r in N: R_w(r) >= R_w(100)}) / (1 + |N|)   (empirical, the run's own null)
Output: point values, bootstrap percentile 95% CIs, the full ln R_w(r) vector (point). DESCRIPTIVE definitions, version v02-2026-12-09."""
from __future__ import annotations
import argparse, json, os, sys, time
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True); ap.add_argument("--readouts", default="R2,R1"); ap.add_argument("--grid", default="999")
ap.add_argument("--B", type=int, default=200); ap.add_argument("--out", required=True); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--study1", default=os.path.join(os.environ.get("CONSOLIDATED_ROOT") or os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")), "study1"))
ap.add_argument("--bands", default="early,late")
a = ap.parse_args()
sys.path.insert(0, a.study1)
import analyze
from analyze import s1io, ampctl, CVDist

W = 8


def log(*x): print(time.strftime("%H:%M:%S"), *x, flush=True)


def build_ix(nums):
    ix = -np.ones(int(nums.max()) + 20, int)
    for i, n in enumerate(nums.tolist()): ix[n] = i
    return ix


def r_values(nums):
    ix = build_ix(nums); mx = int(nums.max())
    rs = []
    for r in range(100, mx - W + 2):
        need = list(range(r - W, r + W))
        if r - W >= 1 and all(ix[v] >= 0 for v in need): rs.append(r)
    return np.array(rs), ix


def lnR(D, rs, ix):
    """vectorised ln R_w(r) for the r in rs"""
    cross_a = np.stack([rs - 3, rs - 2, rs - 1], 1)
    left_a = np.stack([rs - 8 + k for k in range(5)], 1); right_a = np.stack([rs + k for k in range(5)], 1)
    def mean_pairs(A):
        i = ix[A]; j = ix[A + 3]
        return D[i, j].mean(1)
    within = (mean_pairs(left_a) * 5 + mean_pairs(right_a) * 5) / 10
    return np.log(mean_pairs(cross_a) / within)


def ratio_ii(D, ix, r):
    d = lambda p, q: D[ix[p], ix[q]]
    try:
        return 0.5 * (d(r - 2, r + 1) + d(r - 1, r + 2)) / (0.5 * (d(r - 5, r - 2) + d(r + 2, r + 5)))
    except Exception:
        return float("nan")


def summarize(D, rs, ix, H_refs, N_mask):
    L = lnR(D, rs, ix)
    k100 = int(np.flatnonzero(rs == 100)[0])
    hm = np.mean([L[int(np.flatnonzero(rs == h)[0])] for h in H_refs])
    nv = L[N_mask]
    out = dict(lnR100=float(L[k100]), mean_lnR_H=float(hm), S_round=float(L[k100] - hm), mean_lnR_N=float(nv.mean()), sd_lnR_N=float(nv.std(ddof=1)),
               S_gen=float(L[k100] - nv.mean()), z_N=float((L[k100] - nv.mean()) / nv.std(ddof=1)), p_N=float((1 + (nv >= L[k100]).sum()) / (1 + len(nv))),
               rank_100_among_H=int(1 + sum(L[int(np.flatnonzero(rs == h)[0])] > L[k100] for h in H_refs)),
               max_lnR_N=float(nv.max()), q99_lnR_N=float(np.quantile(nv, 0.99)), median_lnR_H=float(np.median([L[int(np.flatnonzero(rs == h)[0])] for h in H_refs])),
               ratio_ii_100=float(ratio_ii(D, ix, 100)))
    return out, L


root = a.root
meta = s1io.load_meta(root)
items = np.load(os.path.join(root, "items.npy")); carrier = np.load(os.path.join(root, "carrier_ids.npy"))
if a.grid == "557":
    keep = np.array([i for i, n in enumerate(items.tolist()) if n <= 557 and n not in (531, 541)])
else:
    keep = np.arange(len(items))
nums = items[keep]; n = len(nums); c = meta["n_ctx"]
rs, ix = r_values(nums)
H_refs = [h for h in range(200, 1000, 100) if h in set(rs.tolist())]
N_mask_old = np.array([(r % 10 != 0) and r >= 108 for r in rs.tolist()])
# v0.3: arbitrary-location set cleaned of every position whose 16-item window (r-8 .. r+7) contains a multiple of 100: r mod 100 in 9..92
N_mask = np.array([(r % 10 != 0) and r >= 108 and 9 <= (r % 100) <= 92 for r in rs.tolist()])
ms, _ = analyze.draw_boot(c, n, a.B, a.seed)
res = dict(definitions="v03-2026-12-10; clean arbitrary set (r mod 100 in 9..92, not a multiple of 10, r >= 108); see header", root=os.path.abspath(root), model_id=meta.get("model_id"), model_sha=meta.get("model_sha"), grid=a.grid, n_items=int(n),
           n_ctx=int(c), B=a.B, seed=a.seed, H_refs=H_refs, n_N=int(N_mask.sum()), n_N_old=int(N_mask_old.sum()), cells={})
for ro in a.readouts.split(","):
    for band in a.bands.split(","):
        layers = meta["bands"][band]
        if not layers: continue
        t0 = time.time()
        acc = ampctl.BandAccumulator(n, a.B)
        for l in layers:
            mm = s1io.open_layer(root, ro, l)
            Hh = np.array(mm[keep], dtype=np.float32)
            Hh = analyze.remove_carrier_mean(Hh, carrier[keep])
            cv = CVDist(Hh, dtype=np.float32); del Hh
            D = cv.D()
            Dmb = np.empty((a.B, n, n), np.float32)
            for b in range(a.B): Dmb[b] = cv.D(ms[b])
            acc.add(D, Dmb, layer=l, readout=ro)
            ampctl.check_scale(acc.scales[-1], layer=l, readout=ro)
            del cv, Dmb
        Db, Dm, scales = acc.result()
        pt, L = summarize(np.asarray(Db, float), rs, ix, H_refs, N_mask)
        boots = [summarize(np.asarray(Dm[b], float), rs, ix, H_refs, N_mask)[0] for b in range(a.B)]
        cis = {k: [float(np.percentile([x[k] for x in boots], 2.5)), float(np.percentile([x[k] for x in boots], 97.5))] for k in ("lnR100", "S_round", "S_gen", "z_N", "p_N", "ratio_ii_100")}
        p_rank_h = float(np.mean([x["rank_100_among_H"] == 1 for x in boots]))
        res["cells"][f"{ro}/{band}"] = dict(layers=layers, layer_scales=[float(s) for s in scales], point=pt, ci=cis, boot_frac_100_top_among_H=p_rank_h,
                                           boot_sd=dict(S_round=float(np.std([x["S_round"] for x in boots])), S_gen=float(np.std([x["S_gen"] for x in boots]))),
                                           r=[int(x) for x in rs], lnR=[float(x) for x in L], secs=round(time.time() - t0, 1))
        log(ro, band, {k: round(v, 3) for k, v in pt.items()}, "ci S_round", [round(x, 3) for x in cis["S_round"]])
        json.dump(res, open(a.out, "w"))
json.dump(res, open(a.out, "w"))
log("done", a.out)
