"""v0.4: applies the registered held-out r2 floor (0.90) to the stored probe-target results of the third review (wf_review_json/, produced by review_v03/wf_target.py, the same estimator
as wf_targets.py) and writes wf_target_report.md/.json. Reads JSON only; seconds on one core.  python -I wf_floor_report.py"""
import json, glob, os
HERE = os.path.dirname(os.path.abspath(__file__)); FLOOR = 0.90
L = ["| cell | target | WF slope (primary LL0.30, n>=10) | SE = max(jack, boot) | ln-sigma slope (dispersion term) | ln-g slope (gain term) | held-out r2 (band mean) | >= 0.90: reported? |", "|---|---|---|---|---|---|---|---|"]
T = ["| cell | slope of ln(total across-carrier residual SD) on ln n (decoder-free, stored 100-dim space) |", "|---|---|"]; out = {}
for f in sorted(glob.glob(os.path.join(HERE, "wf_review_json", "wf_target_*.json"))):
    d = json.load(open(f)); tag = os.path.basename(f)[10:-5]; out[tag] = {"total_resid_slope": d["slope_ln_total_resid_sd"]}
    T.append(f"| {tag} | {d['slope_ln_total_resid_sd']:+.4f} |")
    for t in ("ln", "sqrt", "lin"):
        e = d[t]["est"]["LL0.30|10"]; se = max(d[t]["jack"]["LL0.30|10"], d[t]["boot"].get("LL0.30|10", 0.0)); g = d[t]["diag"]; ok = g["r2"] >= FLOOR
        out[tag][t] = dict(est=e, se=se, r2=g["r2"], s_sig=g["s_sig"], s_g=g["s_g"], reported=ok)
        est = "n/a" if e != e else f"{e:+.3f}"; L.append(f"| {tag} | {t} | {est if ok else '(not reported)'} | {se:.3f} | {g['s_sig']:+.3f} | {g['s_g']:+.3f} | {g['r2']:.3f} | {'yes' if ok else 'NO (no axis)'} |")
S = json.load(open(os.path.join(HERE, "wf_review_json", "wf_synth.json")))
M = ["| synthetic code (constant isotropic noise) | target | slope | held-out r2 | reported at floor 0.90 |", "|---|---|---|---|---|"]
for k, v in S.items():
    for t, r in v.items(): M.append(f"| {k} | {t} | {r['slope']:+.3f} | {r['r2']:.3f} | {'yes' if r['r2'] >= FLOOR else 'no'} |")
trained = [v[t]["r2"] for k, v in out.items() if k.startswith(("llama", "olmo")) for t in ("ln", "sqrt", "lin")]; ri = [v[t]["r2"] for k, v in out.items() if k.startswith("ri_") for t in ("ln", "sqrt", "lin")]
H = f"Held-out r2 of the axis mean: trained cells {min(trained):.3f}-{max(trained):.3f} (12 values); random-init cells {min(ri):.4f}-{max(ri):.4f} (24 values). Floor {FLOOR}."
txt = "# WF arm under three probe targets, with the registered r2 floor (v0.4)\n\n" + H + "\n\n" + "\n".join(L) + "\n\n## Decoder-free homoscedasticity slope\n\n" + "\n".join(T) + "\n\n## Synthetic constant-noise control\n\n" + "\n".join(M) + "\n"
open(os.path.join(HERE, "wf_target_report.md"), "w").write(txt); json.dump(out, open(os.path.join(HERE, "wf_target_report.json"), "w"), indent=1); print(txt)
