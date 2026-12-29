#!/usr/bin/env python
"""Paired context-bootstrap replicates for H-S5 (base vs instruct, shared carriers). analyze.py (FINAL) stores only the percentile CIs, not the replicates, so the paired
difference cannot be read from results.json. This script recomputes the replicates from the two stored roots with the frozen functions (analyze.band_distances,
analyze.draw_boot, ampctl.eps_a_ctrl, the hs3_stats R_w definition) and writes aligned replicate vectors (same context weights for both models: draw_boot(c, n, B, seed) depends
only on c, n, B and the seed, and both runs use the same 30 carriers).
  python -I pair_reps.py --base ROOT --inst ROOT --res-base RESULTS.json --res-inst RESULTS.json --out pair_reps.json [--B 200] [--seed 101] [--s3-seed 0] [--study1 DIR] [--check-ci]
Statistics (R2, band early, the registered cell): a_fe / a_ref with a_ref the constant of each model's own results.json cell (as verdict.ctx.a_over_a_ref), and S_round (hs3_stats definition,
H = round hundreds 200..900 on G999, 200..500 on M555). Run it ONCE PER GRID (two stored roots of the M555 grid -> pair_reps_m555.json; two roots of G999 -> pair_reps_g999.json): a_fe/a_ref is taken from the M555 file, S_round from the G999 file (H-S5). Output keys: grid, ratio_base, ratio_inst, ratio_delta, S_round_base, S_round_inst, S_round_delta (instruct minus base), B, seeds.
--check-ci prints the percentile CI of a_fe replicates next to the CI stored in each results.json (equal when --B 24 --seed 101: the registered analysis draws)."""
import argparse, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))

def reps(root, res_path, B, seed, s3_seed, study1):
    sys.path.insert(0, study1)
    import analyze
    from analyze import s1io, ampctl
    meta = s1io.load_meta(root); items = np.load(os.path.join(root, "items.npy")); carrier = np.load(os.path.join(root, "carrier_ids.npy")); n, c = len(items), meta["n_ctx"]
    layers = meta["bands"]["early"]; res = json.load(open(res_path)); x = res["cells"]["R2/early"]["verdict"]["ctx"]; a_ref = x["a_ref"]
    if list(res["cells"]["R2/early"]["layers"]) != list(layers): raise SystemExit(f"ABORT: results layers {res['cells']['R2/early']['layers']} != root early layers {layers}")
    ms, ws = analyze.draw_boot(c, n, B, seed=seed)
    D, Dm, Dl, Hcal, kcal, Dl_norm, scales, msq = analyze.band_distances(root, meta, "R2", layers, carrier, ms, 2048, want_surrogate=False)
    Mp = analyze.get_design(items, 100, "pair")
    a_fe = np.array([ampctl.eps_a_ctrl(Dm[b].astype(np.float64), Mp, mode="fe")["eps"] for b in range(B)])
    # S_round: hs3_stats definitions on band distances (same normalisation: BandAccumulator is what band_distances uses)
    nums = items; ix = -np.ones(int(nums.max()) + 20, int)
    for i, v in enumerate(nums.tolist()): ix[v] = i
    rs = np.array([r for r in range(100, int(nums.max()) - 8 + 2) if r - 8 >= 1 and all(ix[v] >= 0 for v in range(r - 8, r + 8))])
    def lnR(Dx):
        mp = lambda A: Dx[ix[A], ix[A + 3]].mean(1)
        cross = np.stack([rs - 3, rs - 2, rs - 1], 1); left = np.stack([rs - 8 + k for k in range(5)], 1); right = np.stack([rs + k for k in range(5)], 1)
        return np.log(mp(cross) / ((mp(left) * 5 + mp(right) * 5) / 10))
    Hrefs = [h for h in range(200, 1000, 100) if h in set(rs.tolist())]
    def s_round(Dx):
        L = lnR(Dx.astype(np.float64)); k100 = int(np.flatnonzero(rs == 100)[0]); return float(L[k100] - np.mean([L[int(np.flatnonzero(rs == h)[0])] for h in Hrefs]))
    ms3, _ = analyze.draw_boot(c, n, B, seed=s3_seed)
    D3, Dm3, *_ = analyze.band_distances(root, meta, "R2", layers, carrier, ms3, 2048, want_surrogate=False)
    sr = np.array([s_round(Dm3[b]) for b in range(B)])
    return dict(ratio=(a_fe / a_ref).tolist(), a_fe=a_fe.tolist(), a_ref=a_ref, S_round=sr.tolist(), S_round_point=s_round(D3), stored_ci=x["a_fe_ci"], n=int(n), n_ctx=int(c), H=Hrefs)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True); ap.add_argument("--inst", required=True); ap.add_argument("--res-base", required=True); ap.add_argument("--res-inst", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--B", type=int, default=200); ap.add_argument("--seed", type=int, default=101); ap.add_argument("--s3-seed", type=int, default=0)
    ap.add_argument("--study1", default=os.path.join(HERE, "..", "study1")); ap.add_argument("--check-ci", action="store_true")
    a = ap.parse_args()
    rb = reps(a.base, a.res_base, a.B, a.seed, a.s3_seed, a.study1); ri = reps(a.inst, a.res_inst, a.B, a.seed, a.s3_seed, a.study1)
    if rb["n"] != ri["n"] or rb["n_ctx"] != ri["n_ctx"]: raise SystemExit("ABORT: the two roots differ in item or context count; the replicates would not be paired")
    out = dict(ratio_base=rb["ratio"], ratio_inst=ri["ratio"], ratio_delta=(np.array(ri["ratio"]) - np.array(rb["ratio"])).tolist(), S_round_base=rb["S_round"], S_round_inst=ri["S_round"],
               S_round_delta=(np.array(ri["S_round"]) - np.array(rb["S_round"])).tolist(), B=a.B, seed=a.seed, s3_seed=a.s3_seed, H=rb["H"], a_ref=dict(base=rb["a_ref"], inst=ri["a_ref"]),
               grid={555: "M555", 999: "G999"}.get(rb["n"], f"n={rb['n']}"))       # the summary uses ratio_delta only from an M555 file and S_round_delta only from a G999 file
    json.dump(out, open(a.out, "w"))
    if a.check_ci:
        for nm, r in (("base", rb), ("inst", ri)):
            print(nm, "replicate CI of a_fe", [float(np.percentile(r["a_fe"], 2.5)), float(np.percentile(r["a_fe"], 97.5))], "stored", r["stored_ci"], "| S_round point", r["S_round_point"])
    print("wrote", a.out)
