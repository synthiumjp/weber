"""Synthetic validation of the v5/v6 rule on the Pythia grid (555 items): size and power by code and d. python -I p557_report.py [K]
Uses numcode/validation/analyse_v6_full.evaluate (verdict_v5 + power rule, sign-flip c as registered). Rows: out/p557_K20_d{768,2048}{A,B}.jsonl (K = 20 per kind, nested prefix of the registered 50)."""
import sys, glob, json, collections, os
ROOT = os.environ.get("CONSOLIDATED_ROOT") or os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))   # repo root (override: CONSOLIDATED_ROOT)
sys.path.insert(0, os.path.join(ROOT, "numcode", "validation")); sys.path.insert(0, os.path.join(ROOT, "numcode"))
from analyse_v6_full import evaluate, comp, plc, kn
D = os.path.dirname(os.path.abspath(__file__)); K = int(sys.argv[1]) if len(sys.argv) > 1 else 20
G = collections.defaultdict(list)
for f in sorted(glob.glob(f"{D}/out/p557_K20_d*.jsonl")):
    for l in open(f):
        r = json.loads(l); G[(r["d"], r["label"])].append(r)
L = ["| d | code | truth | N | compressive claim (incl. mixture) | place claim | verdicts comp/mix/place/neither/not-ident | median a_fe / a_ref | median tau_a | median a_ref |", "|---|---|---|---|---|---|---|---|---|---|"]
out = {}
import numpy as np
TRUTH = {"lin_p0.1": "compressive (frequency-warped line; NOT a null, noisecal.py:127)"}   # v0.3 correction: lin_p0.1 was first listed as a null
for (d, lab), rr in sorted(G.items()):
    E = [evaluate(r, K, flip=True) for r in rr]; n = len(rr); c = collections.Counter(e["lab"] for e in E)
    ncomp = sum(comp(e["lab"]) for e in E); npl = sum(plc(e["lab"]) for e in E)
    ratio = np.median([r["point"]["a_fe"] / e["a_ref"] for r, e in zip(rr, E)])
    out[f"{d}|{lab}"] = dict(n=n, comp=ncomp, place=npl, truth=TRUTH.get(lab, rr[0]["truth"]), verdicts=dict(c), ratio=float(ratio), tau_a=float(np.median([e["thr"]["tau_a"] for e in E])), a_ref=float(np.median([e["a_ref"] for e in E])))
    L.append(f"| {d} | {lab} | {TRUTH.get(lab, rr[0]['truth'])} | {n} | {kn(ncomp, n)} | {kn(npl, n)} | {c['compressive']}/{c['mixture']}/{c['place']}/{c['neither']}/{c['notident']} | {ratio:.2f} | {out[f'{d}|{lab}']['tau_a']:.4f} | {out[f'{d}|{lab}']['a_ref']:.4f} |")
open(f"{D}/p557_v03_report.md", "w").write("\n".join(L) + "\n"); json.dump(out, open(f"{D}/p557_v03_report.json", "w"), indent=1); print("\n".join(L))
