"""Recounts the numbers in Appendix B, "Digits that interact". Standard library only: python3 -I recount.py"""
import json, os, statistics as st
from collections import defaultdict
c = defaultdict(list)
for l in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "all_datasets.jsonl")):
    r = json.loads(l); c[r["cell"]].append(r)
def ordinary(r, floor):   # the rule with its ordinary threshold, whether or not place-value structure was found (not in the plan; added after the results)
    return r["point"]["a_fe"] > r["thr"]["tau_a"] and r["ci"]["a_fe"][0] > 0 and r["estimate"] >= floor
print("%-28s %4s %6s %6s %9s %9s %7s %7s" % ("code", "n", "met", "place", "ordinary", "no floor", "median", "max"))
tot = [0] * 5; meds = []; mx = []
for k in sorted(c):
    v = c[k]; e = [r["estimate"] for r in v]
    q = [len(v), sum(r["compressive"] for r in v), sum(r["place"] for r in v), sum(ordinary(r, .25) for r in v), sum(ordinary(r, float("-inf")) for r in v)]
    print("%-28s %4d %6d %6d %9d %9d %7.2f %7.2f" % (k, *q, st.median(e), max(e)))
    if not k.startswith("control"): tot = [a + b for a, b in zip(tot, q)]; meds.append(st.median(e)); mx.append(max(e))
print("all interacting codes: n %d, met %d, place %d, ordinary threshold %d, no floor %d" % tuple(tot))
print("medians %.2f to %.2f, largest estimate %.2f; upper limit for 0 of 40: %.3f" % (min(meds), max(meds), max(mx), 1 - .05 ** (1 / 40)))
