"""v0.3 H-S3 recomputation from the stored hs3_data (no new model run): (1) arbitrary-location set N cleaned of every position whose 16-item window (r-8 .. r+7) contains a multiple of 100
(r mod 100 in 93..99 or 0..8 excluded) and of multiples of 10; (2) |N| both versions; (3) power of the t criterion and of the tally. python -I hs3_report_v03.py"""
import json, glob, os, numpy as np
from scipy import stats
D = os.path.dirname(os.path.abspath(__file__)); out = {}; L = ["| run | cell | R(100) | S_round [95% ctx CI] | t_H (df) | |N| old | p_N old | |N| clean | p_N clean | max R(clean N) | present (old N) | present (clean N) |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
for f in sorted(glob.glob(f"{D}/hs3_data/hs3_*_g*.json")):
    d = json.load(open(f)); tag = os.path.basename(f)[4:-5]
    for k, c in d["cells"].items():
        r = np.array(c["r"]); lnR = np.array(c["lnR"]); H = d["H_refs"]; p = c["point"]; ci = c["ci"]
        l100 = p["lnR100"]; lh = np.array([lnR[int(np.flatnonzero(r == h)[0])] for h in H]); df = len(lh) - 1
        tH = (l100 - lh.mean()) / (lh.std(ddof=1) * np.sqrt(1 + 1 / len(lh))); tcrit = stats.t.ppf(0.95, df)
        old = (r >= 108) & (r % 10 != 0); clean = old & (((r % 100) >= 9) & ((r % 100) <= 92))
        pN = lambda m: (1 + np.sum(lnR[m] >= l100)) / (1 + m.sum())
        po, pc = pN(old), pN(clean)
        o = dict(tag=tag, cell=k, nH=len(H), R100=float(np.exp(l100)), tH=float(tH), tcrit=float(tcrit), nN_old=int(old.sum()), pN_old=float(po), nN_clean=int(clean.sum()), pN_clean=float(pc), maxR_clean=float(np.exp(lnR[clean].max())),
                 pres_old=bool(tH > tcrit and po <= .05 and ci["S_round"][0] > 0), pres_clean=bool(tH > tcrit and pc <= .05 and ci["S_round"][0] > 0), S=p["S_round"], S_ci=ci["S_round"])
        out[f"{tag}|{k}"] = o
        if k in ("R2/early", "R2/late"):
            L.append(f"| {tag} | {k} | {o['R100']:.2f} | {o['S'] :.2f} [{o['S_ci'][0]:.2f},{o['S_ci'][1]:.2f}] | {tH:.2f} ({df}) | {o['nN_old']} | {po:.3f} | {o['nN_clean']} | {pc:.3f} | {o['maxR_clean']:.2f} | {o['pres_old']} | {o['pres_clean']} |")
json.dump(out, open(f"{D}/hs3_report_v03.json", "w"), indent=1)
# power of the t criterion (one-sided 0.05) : noncentral t, delta = S / (sd_H sqrt(1+1/|H|)); seen S_round 0.33-0.38, sd_H from the json
PW = ["\n| df (|H|) | S_round | sd_H | noncentral t power |", "|---|---|---|---|"]
for nH, sds in ((4, (0.10, 0.12)), (8, (0.10, 0.12))):
    for S in (0.17, 0.25, 0.33, 0.38):
        for sd in sds:
            df = nH - 1; nc = S / (sd * np.sqrt(1 + 1 / nH)); pw = stats.nct.sf(stats.t.ppf(.95, df), df, nc)
            PW.append(f"| {df} ({nH}) | {S:.2f} | {sd:.2f} | {pw:.2f} |"); out[f"pw|{nH}|{S}|{sd}"] = float(pw)
open(f"{D}/hs3_report_v03.md", "w").write("\n".join(L) + "\n" + "\n".join(PW) + "\n"); print("\n".join(L)); print("\n".join(PW))
json.dump(out, open(f"{D}/hs3_report_v03.json", "w"), indent=1)
