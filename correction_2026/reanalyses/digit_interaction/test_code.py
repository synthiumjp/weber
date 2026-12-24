"""Checks run before filing. They do NOT apply the rule to any interaction code.
1. The pipeline gives the stored values of an earlier run of the frozen rule (code id_p0.1, d = 768, K = 50).
2. The digit codes have the structure they are described as having (exact distances of the signal, no rule, no noise)."""
import json, os, sys
import run_rule as R, numpy as np, interaction_codes as ic
row = next(r for r in map(json.loads, open(sys.argv[1])) if r["label"] == "id_p0.1" and r["K"] == 50)
R_ = row["rep"]; from numcode import codes5
assert row["snr"] == 1.0 and row["d"] == 768
H, _, info = codes5.make_dataset("id_p0.1", R_, row["split"], 1.0, d=768, nums=R.NUMS); r = R.apply_rule(H, info["seeds"][0] % 100003, R_)
d = max(abs(r["point"][k] - row["point"][k]) for k in row["point"]); dt = max(abs(r["thr"][k] - row["thr"]["z3"][k]) for k in r["thr"])
print("1. stored run reproduced: largest difference in statistics %.1e, in thresholds %.1e, verdict %s" % (d, dt, r["verdict"])); assert d < 1e-5
print('   thresholds here / stored:', {k: (round(r['thr'][k], 5), round(row['thr']['z3'][k], 5)) for k in r['thr']}, '(null draws depend on the sign of eigenvectors, which differs between machines)')
assert all(abs(r['thr'][k] / row['thr']['z3'][k] - 1) < 0.25 for k in r['thr'])
N = {n: i for i, n in enumerate(R.NUMS)}
for kind in ic.KINDS:
    q = []
    for s in range(12):
        Z = ic.signal(kind, R.NUMS, 768, s, 0.0); d2 = lambda a, b: float(((Z[N[a]] - Z[N[b]]) ** 2).sum())
        lo = np.mean([d2(100 + 10 * t + u, 110 + 10 * t + u) for t in range(9) for u in range(10)]); hi = np.mean([d2(400 + 10 * t + u, 410 + 10 * t + u) for t in range(9) for u in range(10)])
        q.append(lo / hi)
    print("2. %-12s mean tens-step distance in the 100s / in the 400s: %.2f (range %.2f to %.2f over 12 draws)" % (kind, np.mean(q), min(q), max(q)))
    if kind.startswith("fall_"): assert abs(np.mean(q) / 4 ** (2 * float(kind[5:])) - 1) < 0.02
    elif kind != "lead_random": assert abs(np.mean(q) - 1) < 0.1
print("OK")
