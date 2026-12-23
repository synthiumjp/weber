"""Monte-Carlo uncertainty of tau_a (z3 over the 10 tau_a kinds x K=50 nulls) for a cell: resample the 50 draws within each kind (B=4000),
report sd of tau_a and P(tau_a* < a_fe). Also leave-one-kind-out and per-kind contributions."""
import json, sys, numpy as np
from collections import defaultdict
TAU_A = ["lin_line","place_ordinal","place_log","digits","digits_periodic","equidistant","mix_lin_f0.5","id_own","id_n-0.07","dig_own"]
d, cell = sys.argv[1], sys.argv[2]
ro, band = cell.split("/")
rows = defaultdict(dict)
for line in open(f"{d}/calib5_{ro}_{band}.jsonl"):
    r = json.loads(line); rows[r["label"]][r["k"]] = r["stats"]["a_fe"]
V = {l: np.array([rows[l][k] for k in range(50)], float) for l in TAU_A}
a_fe = json.load(open(f"{d}/results.json"))["cells"][cell]["stats"]["a_fe"]
z3 = lambda v: v.mean() + 3 * v.std(ddof=1)
tau = z3(np.concatenate(list(V.values())))
rng = np.random.default_rng(0)
bs = np.array([z3(np.concatenate([v[rng.integers(0, 50, 50)] for v in V.values()])) for _ in range(4000)])
print(f"{d} {cell}: a_fe {a_fe:.6f} tau_a {tau:.6f} ratio {a_fe/tau:.4f}; MC sd(tau_a) {bs.std():.6f} (rel {bs.std()/tau:.3f}); P(tau_a* < a_fe) = {(bs < a_fe).mean():.3f}")
print("  per-kind mean/sd:", {l: (round(v.mean(), 5), round(v.std(ddof=1), 5)) for l, v in V.items()})
print("  leave-one-kind-out tau_a:", {l: round(z3(np.concatenate([V[m] for m in TAU_A if m != l])), 5) for l in TAU_A})
