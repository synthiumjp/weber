"""usage: python3 -I report.py out/w*.jsonl   (standard library only). Columns as defined in PLAN.md."""
import json, sys, statistics as st
from collections import defaultdict
c = defaultdict(list)
for f in sys.argv[1:]:
    for l in open(f): r = json.loads(l); c[r["cell"]].append(r)
def ordinary(r): return r["point"]["a_fe"] > r["thr"]["tau_a"] and r["ci"]["a_fe"][0] > 0 and r["estimate"] >= .25
read = lambda k: "withstands" if k <= 1 else "fooled" if k >= 4 else "unclear"
print("| code | n | A: frozen rule met | A reading | place-value found | B: met, no place-value found | C: ordinary threshold met | C reading | median estimate (min to max) | n at 1.34 or more |\n|" + "---|" * 10)
for k in sorted(c):
    v = c[k]; e = [r["estimate"] for r in v]; a = sum(r["compressive"] for r in v); o = sum(map(ordinary, v))
    print("| %s | %d | %d | %s | %d | %d | %d | %s | %.2f (%.2f to %.2f) | %d |" % (k, len(v), a, read(a), sum(r["place"] for r in v), sum(r["compressive"] and not r["place"] for r in v), o, read(o), st.median(e), min(e), max(e), sum(x >= 1.34 for x in e)))
