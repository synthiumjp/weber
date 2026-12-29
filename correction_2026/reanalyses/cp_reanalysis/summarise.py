"""Aggregate cell JSONs into CSV/markdown tables + SVG plots (no matplotlib available)."""
import sys, json, csv
sys.path.insert(0, "<CONSOLIDATED>/reviews/cp_reanalysis")
import numpy as np
import common as C

def load(c, m): return json.load(open(C.OUT / "cells" / f"{c}__{m}.json"))
cells = {(c, m): load(c, m) for c in C.CONDITIONS for m in C.MODELS}
SHORT = {"gemma2-9b-it": "gemma2", "llama3-8b-base": "llama3-base", "llama3-8b-instruct": "llama3-inst",
         "mistral-7b-instruct": "mistral", "phi35-mini-instruct": "phi35", "qwen25-7b-instruct": "qwen25"}
out = []
def P(s=""): out.append(s)
def table(h, rows):
    P("| " + " | ".join(h) + " |"); P("|" + "---|" * len(h))
    for r in rows: P("| " + " | ".join(str(x) for x in r) + " |")
    P()
f3 = lambda x: f"{x:+.3f}"; g3 = lambda x: f"{x:.3f}"

# ---------- A
P("## A. Replication (cosine RDM on rsa_centroids; primary-layer mean of rho_cp - rho_cont)"); P()
rows = []; A_csv = []
maxdiff_all = 0
for c in C.CONDITIONS:
    for m in C.MODELS:
        r = cells[(c, m)]; s = r["A"]["stored"]; lo, hi = r["primary"]
        if "layers" in s:
            sa = np.mean((np.array(s["layers"]["cp_additive"]) - np.array(s["layers"]["continuous"]))[lo:hi])
            md = max(np.max(np.abs(np.array(s["layers"][k]) - np.array(r["A"]["rho_" + ("cont" if k == "continuous" else "cp")]))) for k in s["layers"])
            maxdiff_all = max(maxdiff_all, md); kind = "per-layer rho"
        else:
            sa = s["adv"]; md = abs(round(r["A"]["cp_adv"], 4) - sa); kind = "summary (4 dp)"
            maxdiff_all = max(maxdiff_all, md)
        A_csv.append({"cond": c, "model": m, "stored_cp_adv": sa, "recomputed_cp_adv": r["A"]["cp_adv"], "recomputed_mean_rho_cont": r["A"]["mean_cont"],
                      "recomputed_mean_rho_cp": r["A"]["mean_cp"], "max_abs_diff": md, "stored_kind": kind})
        rows.append([c, SHORT[m], kind, f"{sa:+.4f}", f"{r['A']['cp_adv']:+.4f}", f"{md:.1e}", f"{r['A']['mean_cont']:.3f}", f"{r['A']['mean_cp']:.3f}"])
table(["cond", "model", "stored form", "stored CP adv", "recomputed", "max abs diff", "mean rho log", "mean rho CP"], rows)
P(f"Maximum absolute discrepancy over all 48 cells: {maxdiff_all:.2e}."); P()
with open(C.OUT / "A_replication.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, list(A_csv[0])); w.writeheader(); w.writerows(A_csv)

# ---------- C
P("## C. Cross-validated distances: RSA on d2_cv RDMs and split-half reliability (primary-layer means)"); P()
rows = []; C_csv = []
for c in C.CONDITIONS:
    for m in C.MODELS:
        r = cells[(c, m)]
        rows.append([c, SHORT[m], f"{r['A']['cp_adv']:+.3f}", f"{r['C']['cp_adv']:+.3f}", f"{r['C']['mean_cont']:.3f}", f"{r['C']['mean_cp']:.3f}",
                     f"{r['C']['cp_wins']}/{r['primary'][1]-r['primary'][0]}", f"{r['C']['rel_cos_primary']:.2f}", f"{r['C']['rel_d2_primary']:.2f}"])
        C_csv.append({"cond": c, "model": m, "cos_cp_adv": r["A"]["cp_adv"], "d2cv_cp_adv": r["C"]["cp_adv"], "d2cv_rho_log": r["C"]["mean_cont"],
                      "d2cv_rho_cp": r["C"]["mean_cp"], "d2cv_cp_wins": r["C"]["cp_wins"], "split_half_rho_cosine": r["C"]["rel_cos_primary"],
                      "split_half_rho_sqeuclid": r["C"]["rel_d2_primary"], "nonpositive_mean_d2cv_layers": len(r["nonpos_mean_layers"])})
table(["cond", "model", "cosine CP adv", "d2cv CP adv", "d2cv rho log", "d2cv rho CP", "layers CP>log", "split-half (cos)", "split-half (d2)"], rows)
with open(C.OUT / "C_cv_rsa.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, list(C_csv[0])); w.writeheader(); w.writerows(C_csv)

# ---------- D
P("## D. Regression of primary-layer-mean normalised d2_cv RDM on competing RDMs"); P()
D_csv = []
for c in C.CONDITIONS:
    P(f"### {c}"); rows = []
    for m in C.MODELS:
        D = cells[(c, m)]["D"]
        pr = D["perm_response"]; pc = D["perm_catlabel"]
        D_csv.append({"cond": c, "model": m, "predictors": "|".join(D["fit_names"]), "r2": D["r2"], "constant_dropped": "|".join(D["constant_dropped"]),
                      **{f"beta_{k}": v for k, v in D["beta"].items()}, **{f"partial_r2_{k}": v for k, v in D["partial_r2"].items()},
                      **{f"unique_r2_{k}": v for k, v in D["unique_r2"].items()}, **{f"vif_{k}": v for k, v in D["vif"].items()},
                      "p_perm_r2": pr["p_r2"], "p_perm_cat_unique_response": pr["p_cat_unique_ge"], "p_perm_cat_unique_catlabel": pc["p_cat_unique_ge"],
                      "perlayer_cat_beta_mean": D["perlayer_catbeta_mean"], "perlayer_cat_beta_pos_frac": D["perlayer_catbeta_pos_frac"]})
        b = D["beta"]; names = D["fit_names"]
        rows.append([SHORT[m], f"{D['r2']:.2f}"] + [f"{b[k]:+.3f}" if k in b else "n/a" for k in ["dlog", "dcat", "dlast", "round_n", "dlin"]] +
                    [f"{D['partial_r2']['dcat']:.2f}", f"{D['unique_r2']['dcat']:.3f}", f"{pr['p_cat_unique_ge']:.4f}", f"{pc['p_cat_unique_ge']:.4f}", f"{pr['p_r2']:.4f}",
                     f"{D['perlayer_catbeta_pos_frac']:.2f}"])
    table(["model", "R2", "b log", "b cat", "b lastdig", "b round", "b lin", "partial R2 cat", "unique R2 cat", "p cat (Mantel resp.)", "p cat (cat-label perm)", "p model R2", "frac layers b_cat>0"], rows)
    D0 = cells[(c, C.MODELS[0])]["D"]
    P(f"Predictors fitted: {', '.join(D0['fit_names'])}; constant (dropped): {D0['constant_dropped'] or 'none'}; design notes: {D0['design_notes'] or 'none'}."); P()
with open(C.OUT / "D_regression.csv", "w", newline="") as fh:
    keys = sorted({k for r in D_csv for k in r}, key=lambda k: (k not in ("cond", "model"), k))
    w = csv.DictWriter(fh, keys); w.writeheader(); w.writerows(D_csv)
P("### D. VIF (decade_10 and decade_100, standardised predictors)"); rows = []
for c in ["decade_10", "decade_100", "control_150"]:
    for m in C.MODELS:
        v = cells[(c, m)]["D"]["vif"]; rows.append([c, SHORT[m]] + [f"{v.get(k, float('nan')):.1f}" for k in ["dlog", "dcat", "dlast", "round_n", "dlin"]])
table(["cond", "model", "VIF log", "VIF cat", "VIF lastdig", "VIF round", "VIF lin"], rows)

# ---------- E
def E_arrays(r, pair, key="cv"): return np.array(r["E"][pair][key])
P("## E. Round-matched boundary contrasts (normalised d2_cv, primary-layer means)"); P()
E_csv = []
def sign_agree(ca, cb): return float(np.mean(np.sign(ca) == np.sign(cb)))
# decade_100
rows = []; rows2 = []
for m in C.MODELS:
    r = cells[("decade_100", m)]; lo, hi = r["primary"]; sl = slice(lo, hi)
    g = lambda p, k="cv": E_arrays(r, p, k)[sl]
    c100 = g("99-100") - g("100-101"); ca = g("99-100", "a") - g("100-101", "a"); cb = g("99-100", "b") - g("100-101", "b")
    step = (g("98-99") + g("101-102")) / 2
    jump = g("99-101").mean() / (g("98-99").mean() + g("101-102").mean())
    lv = np.log([98, 99, 100, 101, 102]); dl = lambda a, b: (lv[b] - lv[a]) ** 2
    jump_log = dl(1, 3) / (dl(0, 1) + dl(3, 4)); ratio_log = dl(1, 2) / dl(2, 3)
    rows.append([SHORT[m]] + [f"{g(p).mean():.3f}" for p in ["98-99", "99-100", "100-101", "101-102", "99-101"]] + [f"{c100.mean():+.3f}", f"{(c100 > 0).mean():.2f}",
                 f"{g('99-100').mean() / g('100-101').mean():.2f}", f"{ratio_log:.2f}"])
    rows2.append([SHORT[m], f"{ca.mean():+.3f}", f"{cb.mean():+.3f}", f"{sign_agree(ca, cb):.2f}", f"{np.corrcoef(ca, cb)[0, 1]:+.2f}", f"{g('99-100').mean() / step.mean():.2f}",
                  f"{g('100-101').mean() / step.mean():.2f}", f"{jump:.2f}", f"{jump_log:.2f}"])
    E_csv.append({"cond": "decade_100", "model": m, "c": c100.mean(), "frac_layers_pos": float((c100 > 0).mean()), "c_a_only": ca.mean(), "c_b_only": cb.mean(),
                  "sign_agree_ab": sign_agree(ca, cb), "d99_100": g("99-100").mean(), "d100_101": g("100-101").mean(), "d98_99": g("98-99").mean(),
                  "d101_102": g("101-102").mean(), "d99_101": g("99-101").mean(), "jump_ratio": jump, "jump_ratio_log_pred": jump_log})
P("### decade_100: pair distances and c_100 = d(99,100) - d(100,101)"); 
table(["model", "d(98,99)", "d(99,100)", "d(100,101)", "d(101,102)", "d(99,101)", "c_100", "frac layers c>0", "d(99,100)/d(100,101)", "log-model pred. ratio"], rows)
P("### decade_100: half-split check (a-only vs b-only squared distances, each normalised) and jump ratios")
table(["model", "c_100 from a only", "c_100 from b only", "sign agreement a/b over layers", "corr a/b over layers", "d(99,100)/mean step", "d(100,101)/mean step", "J = d(99,101)/[d(98,99)+d(101,102)]", "J under log model"], rows2)
# decade_10 + controls
def adj_table(cond, bpair, nxt, label):
    rows = []
    for m in C.MODELS:
        r = cells[(cond, m)]; lo, hi = r["primary"]; sl = slice(lo, hi)
        pairs = list(r["E"].keys())
        arr = lambda p, k="cv": E_arrays(r, p, k)[sl]
        cvm = {p: arr(p).mean() for p in pairs}
        others = [p for p in pairs if p != bpair]
        c = arr(bpair) - arr(nxt); ca = arr(bpair, "a") - arr(nxt, "a"); cb = arr(bpair, "b") - arr(nxt, "b")
        ratio = cvm[bpair] / np.mean([cvm[p] for p in others])
        rank = 1 + sum(cvm[p] > cvm[bpair] for p in others)
        vals = np.array(r["values"], float); lv = np.log(vals) if cond.startswith("decade") or cond.startswith("control") else vals
        pl = {p: (lv[r["values"].index(int(p.split("-")[1]))] - lv[r["values"].index(int(p.split("-")[0]))]) ** 2 for p in pairs}
        ratio_log = pl[bpair] / np.mean([pl[p] for p in others])
        last = pairs[-1]
        rows.append([SHORT[m], f"{cvm[bpair]:.3f}", f"{cvm[nxt]:.3f}", f"{c.mean():+.3f}", f"{(c > 0).mean():.2f}", f"{ratio:.2f}", f"{ratio_log:.2f}", f"{rank}/{len(pairs)}",
                     f"{cvm[last]:.3f}" if cond == "decade_10" else "", f"{ca.mean():+.3f}", f"{cb.mean():+.3f}", f"{sign_agree(ca, cb):.2f}"])
        E_csv.append({"cond": cond, "model": m, "c": c.mean(), "frac_layers_pos": float((c > 0).mean()), "ratio_boundary_over_mean_other_adjacent": ratio,
                      "ratio_log_pred": ratio_log, "rank_of_boundary_pair": rank, "c_a_only": ca.mean(), "c_b_only": cb.mean(), "sign_agree_ab": sign_agree(ca, cb),
                      "d_boundary": cvm[bpair], "d_next": cvm[nxt]})
    P(f"### {label}")
    table(["model", f"d{bpair}", f"d{nxt}", "c", "frac layers c>0", "ratio to mean of other adjacent", "log-model pred. ratio", "rank among adjacent (1=largest)",
           "d(19,20)" if cond == "decade_10" else "", "c from a only", "c from b only", "sign agree a/b"], rows)
adj_table("decade_10", "9-10", "10-11", "decade_10: c_10 = d(9,10) - d(10,11); boundary adjacent pair vs the 15 other consecutive pairs (4..20)")
adj_table("control_15", "14-15", "15-16", "control_15 (no length change): d(14,15) - d(15,16), vs 7 other consecutive pairs")
adj_table("control_150", "145-150", "150-155", "control_150 (no length change): d(145,150) - d(150,155), vs 7 other step-5 pairs")
with open(C.OUT / "E_contrasts.csv", "w", newline="") as fh:
    keys = sorted({k for r in E_csv for k in r}, key=lambda k: (k not in ("cond", "model"), k))
    w = csv.DictWriter(fh, keys); w.writeheader(); w.writerows(E_csv)

# decade_10: d(19,20) vs mean of other adjacent
P("### decade_10: is d(19,20) (round, within 2-digit) like d(9,10)? (primary-layer mean normalised d2_cv)")
rows = []
for m in C.MODELS:
    r = cells[("decade_10", m)]; lo, hi = r["primary"]; sl = slice(lo, hi)
    g = lambda p: E_arrays(r, p)[sl].mean()
    pairs = list(r["E"]); mid = [p for p in pairs if p not in ("9-10", "19-20")]
    rows.append([SHORT[m], f"{g('9-10'):.3f}", f"{g('10-11'):.3f}", f"{g('19-20'):.3f}", f"{g('18-19'):.3f}", f"{np.mean([g(p) for p in mid]):.3f}",
                 f"{g('19-20')/np.mean([g(p) for p in mid]):.2f}", f"{g('9-10')/np.mean([g(p) for p in mid]):.2f}"])
table(["model", "d(9,10)", "d(10,11)", "d(19,20)", "d(18,19)", "mean other adjacent", "d(19,20)/mean other", "d(9,10)/mean other"], rows)

# ---------- cross-model contrast: Llama vs digit-split
P("### Llama-3 (single token) vs digit-split models: c_100 and c_10 and D category terms")
rows = []
for m in C.MODELS:
    e100 = [e for e in E_csv if e["cond"] == "decade_100" and e["model"] == m][0]; e10 = [e for e in E_csv if e["cond"] == "decade_10" and e["model"] == m][0]
    D100 = cells[("decade_100", m)]["D"]; D10 = cells[("decade_10", m)]["D"]
    rows.append([SHORT[m], "single-token" if m in C.LLAMA else "digit-split", f"{e100['c']:+.3f}", f"{e10['c']:+.3f}",
                 f"{D100['unique_r2']['dcat']:.3f}", f"{D100['unique_r2']['dlast']:.3f}", f"{D10['unique_r2']['dcat']:.3f}", f"{D10['unique_r2']['dlast']:.3f}"])
table(["model", "tokenisation", "c_100", "c_10", "unique R2 cat (100)", "unique R2 last-digit (100)", "unique R2 cat (10)", "unique R2 last-digit (10)"], rows)
open(C.OUT / "tables.md", "w").write("\n".join(out))

# ---------- SVG plots of per-layer contrasts
COL = {"gemma2-9b-it": "#1f77b4", "llama3-8b-base": "#d62728", "llama3-8b-instruct": "#ff7f0e", "mistral-7b-instruct": "#2ca02c", "phi35-mini-instruct": "#9467bd", "qwen25-7b-instruct": "#8c564b"}
def svg_lines(fname, title, series, xlabel, ylabel, prim):
    W, H, ml, mr, mt, mb = 640, 380, 60, 150, 40, 45
    xs = [x for s in series for x in range(len(s[2]))]; ys = [y for s in series for y in s[2] if np.isfinite(y)]
    xmax = max(xs); ymin, ymax = min(ys + [0]), max(ys + [0]); pad = 0.05 * (ymax - ymin)
    ymin -= pad; ymax += pad
    X = lambda x: ml + (W - ml - mr) * x / xmax; Y = lambda y: mt + (H - mt - mb) * (1 - (y - ymin) / (ymax - ymin))
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" font-family="sans-serif" font-size="11"><rect width="{W}" height="{H}" fill="white"/>',
         f'<text x="{ml}" y="20" font-size="13" font-weight="bold">{title}</text>',
         f'<line x1="{ml}" y1="{Y(0)}" x2="{W-mr}" y2="{Y(0)}" stroke="#888" stroke-dasharray="4"/>',
         f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{H-mb}" stroke="black"/><line x1="{ml}" y1="{H-mb}" x2="{W-mr}" y2="{H-mb}" stroke="black"/>']
    for t in np.linspace(ymin, ymax, 5):
        s.append(f'<text x="{ml-5}" y="{Y(t)+4}" text-anchor="end">{t:.2f}</text><line x1="{ml-3}" y1="{Y(t)}" x2="{ml}" y2="{Y(t)}" stroke="black"/>')
    for t in range(0, xmax + 1, 5): s.append(f'<text x="{X(t)}" y="{H-mb+14}" text-anchor="middle">{t}</text>')
    s.append(f'<text x="{(ml+W-mr)/2}" y="{H-8}" text-anchor="middle">{xlabel}</text>')
    s.append(f'<text x="14" y="{H/2}" transform="rotate(-90 14 {H/2})" text-anchor="middle">{ylabel}</text>')
    for i, (name, col, y, p) in enumerate(series):
        pts = " ".join(f"{X(k):.1f},{Y(v):.1f}" for k, v in enumerate(y) if np.isfinite(v))
        s.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="1.5" stroke-opacity="0.35"/>')
        pp = " ".join(f"{X(k):.1f},{Y(y[k]):.1f}" for k in range(p[0], p[1]) if np.isfinite(y[k]))
        s.append(f'<polyline points="{pp}" fill="none" stroke="{col}" stroke-width="2.5"{" stroke-dasharray=\"6 3\"" if "llama" in name else ""}/>')
        s.append(f'<line x1="{W-mr+10}" y1="{50+i*18}" x2="{W-mr+30}" y2="{50+i*18}" stroke="{col}" stroke-width="2.5"{" stroke-dasharray=\"6 3\"" if "llama" in name else ""}/><text x="{W-mr+34}" y="{54+i*18}">{SHORT[name]}</text>')
    s.append(f'<text x="{W-mr+10}" y="{50+6*18+8}" font-size="10">bold = primary layers</text></svg>')
    open(C.OUT / fname, "w").write("\n".join(s))
for cond, a, b, p2, ttl in [("decade_100", "99-100", "100-101", None, "decade_100: c_100 = d(99,100) - d(100,101), normalised d2_cv"),
                            ("decade_10", "9-10", "10-11", None, "decade_10: c_10 = d(9,10) - d(10,11), normalised d2_cv"),
                            ("control_15", "14-15", "15-16", None, "control_15 (no length change): d(14,15) - d(15,16)"),
                            ("control_150", "145-150", "150-155", None, "control_150 (no length change): d(145,150) - d(150,155)")]:
    ser = []
    for m in C.MODELS:
        r = cells[(cond, m)]; y = np.array(r["E"][a]["cv"]) - np.array(r["E"][b]["cv"]); ser.append((m, COL[m], y, tuple(r["primary"])))
    svg_lines(f"E_contrast_{cond}.svg", ttl, ser, "layer", "contrast (normalised d2_cv)", None)
print("ok")
