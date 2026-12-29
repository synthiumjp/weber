"""Applies the frozen rule to the ordered digit codes. Rule, settings, noise and seeds scheme are those of ../digit_interaction/run_rule.py (imported, unchanged).
usage: run_ordered.py OUT.jsonl REP0:REP1 cell[,cell...]     cell = kind@share, or control:label"""
import os, sys, json, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "digit_interaction"))
import run_rule as R, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ordered_codes as oc
from numcode import codes5, synth
MASTER = 20261225


def dataset(cell, rep):
    if cell.startswith("control:"): return R.dataset(cell, rep)
    kind, share = cell.split("@")
    ss = np.random.SeedSequence([MASTER, list(oc.KINDS).index(kind), int(round(100 * float(share))), rep])
    s_sig, s_noise, s_cnt = [int(x.generate_state(1)[0]) for x in ss.spawn(3)]
    Z = oc.signal(kind, R.NUMS, R.D, s_sig, float(share))
    E = synth.extra_noise(np.random.default_rng(s_noise), Z, R.C, R.SNR, codes5.REAL, R.realistic_counts(R.NUMS, np.random.default_rng(s_cnt)))
    return (E + Z[:, None, :]).astype(np.float32), s_sig % 100003


if __name__ == "__main__":
    out = sys.argv[1]; r0, r1 = map(int, sys.argv[2].split(":")); cells = sys.argv[3].split(",")
    done = {(r["cell"], r["rep"]) for r in map(json.loads, open(out))} if os.path.exists(out) else set()
    for rep in range(r0, r1):
        for cell in cells:
            if (cell, rep) in done: continue
            t = time.time(); H, sd = dataset(cell, rep); r = R.apply_rule(H, sd, rep)
            with open(out, "a") as f: f.write(json.dumps(dict(cell=cell, rep=rep, secs=round(time.time() - t, 1), **r)) + "\n")
            print(cell, rep, round(time.time() - t, 1), flush=True)
