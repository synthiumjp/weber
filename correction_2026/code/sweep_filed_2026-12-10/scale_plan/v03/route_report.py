"""Summary of the synthetic 4-layer projected route validation (rows from the Studio: out/route/row_*.json -> route_rows/). python -I route_report.py -> route_report.md / .json"""
import os, glob, json, collections, numpy as np
from scipy import stats
D = os.path.dirname(os.path.abspath(__file__)); rows = [json.load(open(f)) for f in sorted(glob.glob(f"{D}/route_rows/row_*.json"))]
def cp(k, n): return (0.0 if k == 0 else float(stats.beta.ppf(0.025, k, n - k + 1)), 1.0 if k >= n else float(stats.beta.ppf(0.975, k + 1, n - k)))
G = collections.defaultdict(list)
for r in rows: G[r["label"]].append(r)
L = ["| code | truth | datasets | compressive claims | place claims | verdicts | median a_fe / a_ref | median tau_a | median a_ref | surrogate |", "|---|---|---|---|---|---|---|---|---|---|"]; out = {}
for lab, rr in G.items():
    n = len(rr); V = lambda r: r["verdict"].split(" (")[0]; comp = sum(V(r).startswith(("compressive", "mixture")) for r in rr); pl = sum(V(r).startswith(("place", "mixture")) for r in rr)
    vc = collections.Counter(r["verdict"].split(" (")[0] for r in rr); lo, hi = cp(comp, n); lo2, hi2 = cp(pl, n)
    out[lab] = dict(n=n, comp=comp, place=pl, truth=rr[0]["truth"], verdicts=dict(vc), ratio=float(np.median([r["ratio"] for r in rr])), tau_a=float(np.median([r["tau_a"] for r in rr])), a_ref=float(np.median([r["a_ref"] for r in rr])))
    L.append(f"| {lab} | {rr[0]['truth']} | {n} | {comp}/{n} [{lo:.2f},{hi:.2f}] | {pl}/{n} [{lo2:.2f},{hi2:.2f}] | " + "; ".join(f"{k}: {v}" for k, v in vc.items()) + f" | {out[lab]['ratio']:.2f} | {out[lab]['tau_a']:.4f} | {out[lab]['a_ref']:.4f} | 4 x 512 |")
open(f"{D}/route_report.md", "w").write("\n".join(L) + "\n"); json.dump(out, open(f"{D}/route_report.json", "w"), indent=1); print("\n".join(L))
