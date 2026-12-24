"""Applies the frozen decision rule (numcode/numcode/h1rule.py, unchanged) to simulated datasets. Settings are those registered for the 17 models:
numbers 1 to 557 without 531 and 541, 30 sentences, K = 50 null draws for each of 17 kinds, B = 24 resamples, 50 reference draws. Dimension 768,
noise profile 'realistic' at snr 1, as in the earlier checks of the rule on this range (scale_plan/v03/run_p557.py).
usage: run_rule.py OUT.jsonl REP0:REP1 cell[,cell...]     cell = kind@share, or control:label for a code of numcode.codes5"""
import os, sys, json, time
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ[v] = "1"
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.environ.get("CONSOLIDATED_ROOT") or os.path.normpath(os.path.join(HERE, "..", ".."))
for p in (HERE, os.path.join(ROOT, "numcode"), os.path.join(ROOT, "numcode", "validation"), os.path.join(ROOT, "study1")): sys.path.insert(0, p)
import numpy as np
from numcode import CVDist, codes5, h1rule, synth, ampctl as ac
from numcode.grids import realistic_counts
import interaction_codes as ic
NUMS = np.array([n for n in range(1, 558) if n not in (531, 541)]); D, SNR, C, K, B = 768, 1.0, 30, 50, 24
MASTER = 20261224


def dataset(cell, rep):
    if cell.startswith("control:"):
        H, Z, info = codes5.make_dataset(cell[8:], rep, 1, SNR, d=D, nums=NUMS); return H, info["seeds"][0] % 100003
    kind, share = cell.split("@")
    ss = np.random.SeedSequence([MASTER, list(ic.KINDS).index(kind), int(round(100 * float(share))), rep])
    s_sig, s_noise, s_cnt = [int(x.generate_state(1)[0]) for x in ss.spawn(3)]
    Z = ic.signal(kind, NUMS, D, s_sig, float(share))
    E = synth.extra_noise(np.random.default_rng(s_noise), Z, C, SNR, codes5.REAL, realistic_counts(NUMS, np.random.default_rng(s_cnt)))
    return (E + Z[:, None, :]).astype(np.float32), s_sig % 100003


def apply_rule(H, sd, rep):
    st = None; cv = CVDist(H, dtype=np.float32)
    st = h1rule.h1_stats(cv, NUMS, B=B, seed=rep + 5, modes=("raw", "fe"))
    dl, _ = ac.eps_c_diffs(ac.D_from_C(ac.cv_gram(cv)), NUMS); p_flip = float(ac.signflip_p(dl, 4000, seed=rep)); del cv
    fit, nulls = h1rule.calibrate_v6(H, NUMS, K=K, seed=sd, workers=1)
    thr = h1rule.thresholds_v5(nulls, "fe", "z3")
    pw = h1rule.power_v6(fit, NUMS, thr, 0.5, K=K, B=B, seed=sd, workers=1)
    ref = h1rule.power_summary(pw, thr); a_ref = ref["a_ref"]
    v, flags, place = h1rule.verdict_v5(st["point"], st["ci"], thr, a_ref, p_flip=p_flip)
    key = "tau_a_place" if place else "tau_a"
    return dict(verdict=v, place=bool(place), flags=flags, compressive=v in ("compressive", "mixture"), estimate=float(st["point"]["a_fe"] / a_ref),
                point={k: float(x) for k, x in st["point"].items()}, ci={k: [float(y) for y in x] for k, x in st["ci"].items()}, p_flip=p_flip,
                thr={k: float(x) for k, x in thr.items()}, a_ref=float(a_ref), power=float(h1rule.power_summary(pw, thr, key=key)["power_floor"]))


if __name__ == "__main__":
    out = sys.argv[1]; r0, r1 = map(int, sys.argv[2].split(":")); cells = sys.argv[3].split(",")
    done = {(r["cell"], r["rep"]) for r in map(json.loads, open(out))} if os.path.exists(out) else set()
    for rep in range(r0, r1):
        for cell in cells:
            if (cell, rep) in done: continue
            t = time.time(); H, sd = dataset(cell, rep); r = apply_rule(H, sd, rep)
            with open(out, "a") as f: f.write(json.dumps(dict(cell=cell, rep=rep, secs=round(time.time() - t, 1), **r)) + "\n")
            print(cell, rep, round(time.time() - t, 1), flush=True)
