"""Recounts the ordered-digit numbers in the Discussion ("Scale") and Appendix B (table of ordered digits), and the models' values they are compared with.
Standard library only: python3 -I recount.py"""
import glob, json, os, statistics as st
from collections import defaultdict
here = os.path.dirname(os.path.abspath(__file__))
c = defaultdict(list)
for l in open(os.path.join(here, "results", "all_datasets.jsonl")):
    r = json.loads(l); c[r["cell"]].append(r)
def ordinary(r): return r["point"]["a_fe"] > r["thr"]["tau_a"] and r["ci"]["a_fe"][0] > 0 and r["estimate"] >= .25
print("%-24s %4s %6s %9s %6s %8s %8s %8s" % ("code", "n", "full", "ordinary", "place", "median", "min", "max"))
for k in sorted(c):
    v = c[k]; e = [r["estimate"] for r in v]
    print("%-24s %4d %6d %9d %6d %8.2f %8.2f %8.2f" % (k, len(v), sum(r["compressive"] for r in v), sum(map(ordinary, v)), sum(r["place"] for r in v), st.median(e), min(e), max(e)))
s = [r for k, v in c.items() if not k.startswith("control") for r in v]; q = [r["point"]["c"] for r in s]
print("interacting codes: n %d, full rule %d, ordinary threshold %d" % (len(s), sum(r["compressive"] for r in s), sum(map(ordinary, s))))
print("  per unit of the estimate, smallest value in datasets that pass the ordinary threshold: %.2f" % min(r["point"]["c"] / r["estimate"] for r in s if ordinary(r)))
print("extra distance where the tens digit rolls over (statistic c): %.2f to %.2f" % (min(q), max(q)))
m = []
for f in sorted(glob.glob(os.path.join(here, "..", "..", "results", "sweep", "per_model", "*_m555.json"))):
    x = json.load(open(f))["cells"]["R2/early"]
    if x["verdict"]["ctx"]["raw"] == "compressive": m.append((x["stats"]["c"], x["stats"]["c"] / x["verdict"]["ctx"]["a_over_a_ref"], os.path.basename(f)[:-10]))
print("the same in the %d models that met the criterion: %.2f to %.2f" % (len(m), min(m)[0], max(m)[0]))
for q, u, name in sorted(m, key=lambda z: -z[1])[:3]: print("  per unit of the estimate, %s: %.3f" % (name, u))
