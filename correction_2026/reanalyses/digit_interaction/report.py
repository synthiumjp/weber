"""Counts of 'compressive' calls per cell with the filed reading: 0-1 of 40 = withstands, 4 or more = fooled, 2-3 = unclear."""
import json, sys, collections, statistics as st
G = collections.defaultdict(list)
for f in sys.argv[1:]:
    for r in map(json.loads, open(f)): G[r["cell"]].append(r)
print("| code | datasets | called compressive | called place-value only | median estimate (middle 90%) | estimate when called compressive | reading |\n|---|---|---|---|---|---|---|")
for c, R in sorted(G.items()):
    e = sorted(r["estimate"] for r in R); k = sum(r["compressive"] for r in R); ec = [r["estimate"] for r in R if r["compressive"]]; n = len(R)
    rd = "control" if c.startswith("control") else "withstands" if k <= 1 else "fooled" if k >= 4 else "unclear"
    print(f"| {c} | {n} | {k} | {sum(r['verdict'] == 'place' for r in R)} | {st.median(e):.2f} ({e[int(.05 * (n - 1))]:.2f} to {e[int(.95 * (n - 1))]:.2f}) | {f'{min(ec):.2f} to {max(ec):.2f}' if ec else '-'} | {rd if n == 40 else 'incomplete'} |")
