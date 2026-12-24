"""H-S2 power (v0.2). Outcome y_m = a_fe/a_ref at R2/early (verdict.ctx.a_over_a_ref in analyze.py results.json).
Model: y_m = family FE + generation terms + b*log10(params) + e_m,  e_m ~ N(0, tau^2 + se_m^2).
se_m comes from the stored context-bootstrap CIs: half-width/1.96 (Llama 0.123, Olmo-3 0.083, Qwen 0.041 -- see hs2_inputs.json).
df and the sign-agreement conjunction are simulated, not assumed. Run: python -I hs2_power.py   (seed fixed)"""
import json, math, os, numpy as np
from scipy import stats
rng = np.random.default_rng(20261209)
S1 = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'hs2_inputs.json')))
SE_MEAN = float(np.mean([v['se'] for v in S1['models'].values()]))
# model sets: (family, generation-term-group, params in B)
LLAMA = [('Llama', 'L3.2', 1.236), ('Llama', 'L3.2', 3.213), ('Llama', 'L3.1', 8.03), ('Llama', 'L3.1', 70.55)]
LLAMA_SEEN = [('Llama', 'L3.0', 8.03)]
OLMO = [('Olmo', 'O2', 1.485), ('Olmo', 'O2', 7.30), ('Olmo', 'O2', 13.72), ('Olmo', 'O3', 32.23)]
OLMO_SEEN = [('Olmo', 'O3', 7.30)]
PYTH = [('Pythia', 'P', p) for p in (0.213, 0.506, 1.079, 2.909, 6.99, 12.0)]
def fam3(name, g, sizes): return [(name, g, s) for s in sizes]
GRANITE = fam3('Granite', 'G', (3.4, 8.4, 28.9))     # Granite 4.1 base 3B / 8B / 30B (net_families.md); Phi-4 (2 sizes, different tokenizers, instruct-only) is NOT in the slope
SETS = {
 'S0 new models only (14, no seen)': LLAMA + OLMO + PYTH,
 'S1 v0.2 core: 14 new + Llama-3-8B + Olmo-3-7B (seen)': LLAMA + LLAMA_SEEN + OLMO + OLMO_SEEN + PYTH,
 'S2 core without Llama-70B': [m for m in LLAMA + LLAMA_SEEN + OLMO + OLMO_SEEN + PYTH if m[2] != 70.55],
 'S3 core + Granite 4.1 (3 sizes)': LLAMA + LLAMA_SEEN + OLMO + OLMO_SEEN + PYTH + GRANITE,
 'S3b S3 without Llama-70B': [m for m in LLAMA + LLAMA_SEEN + OLMO + OLMO_SEEN + PYTH + GRANITE if m[2] != 70.55],
 'S3c S3 new models only (no Llama-3-8B, Olmo-3-7B)': LLAMA + OLMO + PYTH + GRANITE,
 'S4 Pythia only (what H-S2 is if the others fail)': PYTH,
}
def design(ms):
    fam = sorted({m[0] for m in ms}); gen = sorted({m[1] for m in ms})
    x = np.log10(np.array([m[2] for m in ms]) * 1e9)
    cols = [np.array([m[0] == f for m in ms], float) for f in fam]
    # generation indicators: one per generation group beyond the first within each family (identifiable only if the family has >=2 groups)
    for f in fam:
        gs = sorted({m[1] for m in ms if m[0] == f})
        for g in gs[1:]: cols.append(np.array([(m[0] == f and m[1] == g) for m in ms], float))
    X0 = np.column_stack(cols)
    X = np.column_stack([X0, x - x.mean()])
    return X, fam
def power(ms, b, sd_tau, sims=3000, conj=True, ci=0.95):
    X, fam = design(ms); n, p = X.shape; df = n - p
    xc = X[:, -1]
    XtXi = np.linalg.inv(X.T @ X); se_b_unit = math.sqrt(XtXi[-1, -1])
    tcrit = stats.t.ppf(1 - (1 - ci) / 2, df)
    famidx = [np.array([m[0] == f for m in ms]) for f in fam]
    ok_fams = [fi for fi in famidx if fi.sum() >= 3]            # families that can carry a sign
    rej = rej_conj = 0
    for _ in range(sims):
        se_m = rng.uniform(0.03, 0.10, n)                       # within-model SE as a FRACTION of the model's own ratio (stored CIs: 0.04 on the matched grid, 0.04-0.11 on G999)
        y = b * xc + rng.normal(0, np.sqrt(sd_tau ** 2 + se_m ** 2))
        beta = XtXi @ X.T @ y; res = y - X @ beta; s2 = (res @ res) / df
        bhat = beta[-1]; se = math.sqrt(s2) * se_b_unit
        sig = abs(bhat / se) > tcrit
        rej += sig
        if sig:
            sg = np.sign(bhat); good = True
            for fi in ok_fams:
                xx = xc[fi] - xc[fi].mean(); yy = y[fi] - y[fi].mean()   # within-family slope (the family's own data)
                good &= (np.sign((xx @ yy) / (xx @ xx)) == sg)
            rej_conj += good
    return rej / sims, rej_conj / sims, df, math.sqrt(1 / (X.shape[0] and 1)) * se_b_unit
out = {}
lines = []
for name, ms in SETS.items():
    X, fam = design(ms)
    lines.append(f"\n### {name}: N = {len(ms)}, families {fam}, rank {np.linalg.matrix_rank(X)}, df = {len(ms)-X.shape[1]}, SE(b) = sigma * {math.sqrt(np.linalg.inv(X.T@X)[-1,-1]):.3f}")
    lines.append("| b (fraction of the cross-model mean ratio, per decade of params) | tau=0 | tau=0.05 | tau=0.10 | tau=0.20 | tau=0.30 |   (tau = between-model SD as a fraction of the mean; cells: power CI excludes 0 / power with same-sign conjunction)")
    lines.append("|---|---|---|---|---|---|")
    for b in (0.0, 0.025, 0.05, 0.10, 0.15, 0.20):
        row = []
        for tau in (0.0, 0.05, 0.10, 0.20, 0.30):
            pw, pc, df, _ = power(ms, b, tau)
            row.append(f"{pw:.2f} / {pc:.2f}")
            out[f"{name}|b={b}|tau={tau}"] = dict(power=pw, power_conj=pc, df=df)
        lines.append(f"| {b:.2f} | " + " | ".join(row) + " |")
print("outcome scaled to mean 1; se_m ~ U(0.03, 0.10) (fraction); tau = between-model SD (fraction of mean)")
print("\n".join(lines))
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'hs2_power.json'), 'w'), indent=1)
