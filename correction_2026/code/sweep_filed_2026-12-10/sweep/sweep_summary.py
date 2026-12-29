#!/usr/bin/env python
"""Sweep summary: every registered table and figure of SCALE_STUDY_PLAN_v0.5 / the registration, from stored analysis outputs. CPU only, reads JSON, seconds.

  python -I sweep_summary.py --registry sweep_models.json --data DATA_DIR --out OUT_DIR [--only-seen] [--excluded excluded_models.json]
  --excluded: JSON {model key: reason} of the models excluded under registration section 4 (the orchestrator writes excluded_models.json); they are removed before every table, k is taken from the
  k(N) table for the realised composition, and the list is printed at the top of summary.md.
DATA_DIR/<key>/ holds, per model (missing files = that item reported as missing):
  results_m555.json  analyze.py results on the M555 grid (all Tier-1 models; seen models: scale_plan/v02/matched557/<m>/results.json)
  results_g999.json  analyze.py results on G999 (non-Pythia models)
  hs3_g999.json      hs3_stats.py output on G999 (Llama/OLMo/Granite, seen); hs3_g557.json for Pythia (M555 grid, 4 references)
  wf_R2_early.json, wf_R2_late.json   wf_targets.py outputs (descriptive WF arm)
  results_allayer.json   optional: analyze.py run on the all-layer root of a <= 3B model (layer profile)
  pair_reps_m555.json, pair_reps_g999.json   optional, instruct models only: paired context-bootstrap replicates (pair_reps.py run on the two stored roots OF THAT GRID: a_fe/a_ref on M555, S_round on G999)
  flip_R2_late_m555.json, flip_R2_late_g999.json   optional: flip_rate.py output (calibration-resampling flip rate of the R2/late verdict)
Sections written to OUT_DIR/summary.md and summary.json (+ PNG figures):
  1 H-S1 tally (frozen count_rules_v04.py: k for the REALISED composition; family-majority clause; exact binomial interval), per-model table, forest plot (a_fe/a_ref with CI)
  2 H-S2 regression (family FE + generation terms + b log10 params; df = N - rank; sensitivities +log10 d and L, drop D models, drop Llama-70B, new models only;
    within-family slopes with the conjunction rule, leverage statement, grid-disagreement reading, secondary outcome share_mag)
  3 H-S3 per-model tests (t_H at df = |H| - 1, p_N on the cleaned N, S_round CI lower bound; Pythia 'weakly present' descriptive) and the descriptive tally
  4 H-S5 paired differences (paired context-bootstrap replicates of the right grid when they exist; otherwise the unpaired normal approximation, labelled as a deviation);  4b H-S4 (R2/late verdicts, a_fe/a_ref vs log10 params, flip rates)
  5 per-layer profiles of a_fe / a_ref;  6 random-init per-architecture summary;  7 descriptive WF arm (three probe targets, held-out r2 floor 0.90);  8 H-S6 descriptive
  (digit-split vs single-token, Qwen and Falcon3 as two families; two-sided Mann-Whitney of S_round and t_H, digit-split models vs the new G999 Tier-1 models)."""
from __future__ import annotations
import argparse, json, math, os, sys
import numpy as np
from scipy import stats
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scale_plan", "v04")); sys.path.insert(0, HERE)
import count_rules_v04 as CR
FLOOR = 0.90; WFKEY = "LL0.30|10"
FAMS_T1 = ("Llama", "OLMo", "Pythia", "Granite")

def jl(p):
    return json.load(open(p)) if os.path.exists(p) else None
def fmt(x, d=3):
    return "n/a" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{d}f}"

# ------------------------------------------------------------------ per-model extraction from analyze.py results
def r2e(res):
    c = (res or {}).get("cells", {}).get("R2/early")
    if not c: return None
    x = c["verdict"]["ctx"]; lo, hi = (v / x["a_ref"] for v in x["a_fe_ci"])
    raw = x.get("raw"); pw = x.get("power_at_s_ref")
    compressive = raw in ("compressive", "mixture") if raw else str(x["verdict"]).startswith("compressive")
    ident = bool(pw is not None and pw >= 0.8 and x.get("identifiable"))
    status = "compressive" if compressive else ("unidentifiable" if (raw == "neither" and not ident) else "non-compressive")
    ds = (c.get("descriptive") or {}).get("decomp_seven") or {}
    return dict(verdict=x["verdict"], raw=raw, status=status, ratio=x["a_over_a_ref"], ci=[lo, hi], se=(hi - lo) / 2 / 1.96, a_fe=x["a_fe"], a_ref=x["a_ref"], tau_a=c["thresholds_z3"]["tau_a"],
                tau_a_over_a_ref=c["thresholds_z3"]["tau_a"] / x["a_ref"], margin=(x["a_fe"] - x["tau_a_used"]) / x["a_ref"], power=pw, share_mag=ds.get("share_mag"),
                layers=c["layers"], prereg_conformant=(res.get("meta") or {}).get("prereg_conformant"), ci_a_fe=x["a_fe_ci"])

def cell_ratio(res, cell):
    c = (res or {}).get("cells", {}).get(cell)
    if not c: return None
    x = c["verdict"]["ctx"]; return dict(ratio=x["a_over_a_ref"], a_fe=x["a_fe"], verdict=x["verdict"], ci=[v / x["a_ref"] for v in x["a_fe_ci"]])

def per_layer(res, cell):
    c = (res or {}).get("cells", {}).get(cell)
    if not c: return None
    ar = c["verdict"]["ctx"]["a_ref"]; pl = c["descriptive"].get("per_layer")
    return None if not pl else {int(l): v["a_fe"] / ar for l, v in pl.items()}

def hs3_cell(d, cell="R2/early", tail=0.05):
    """Definitions of hs3_report_v03.py (cleaned N), applied to one hs3_stats.py cell."""
    if not d or cell not in d["cells"]: return None
    c = d["cells"][cell]; r = np.array(c["r"]); lnR = np.array(c["lnR"]); H = d["H_refs"]; p = c["point"]; ci = c["ci"]
    l100 = p["lnR100"]; lh = np.array([lnR[int(np.flatnonzero(r == h)[0])] for h in H]); df = len(lh) - 1
    tH = (l100 - lh.mean()) / (lh.std(ddof=1) * math.sqrt(1 + 1 / len(lh))); tcrit = float(stats.t.ppf(1 - tail, df))
    clean = (r >= 108) & (r % 10 != 0) & ((r % 100 >= 9) & (r % 100 <= 92)); pN = float((1 + np.sum(lnR[clean] >= l100)) / (1 + clean.sum()))
    lb = ci["S_round"][0]
    return dict(R100=float(np.exp(l100)), S_round=p["S_round"], S_ci=ci["S_round"], tH=float(tH), df=df, tcrit=tcrit, nN=int(clean.sum()), pN=pN,
                present=bool(tH > tcrit and pN <= 0.05 and lb > 0), weakly_present=bool(lb > 0 and pN <= 0.05), t_ok=bool(tH > tcrit))

# ------------------------------------------------------------------ H-S1
def binom_ci(x, n):
    if n == 0: return [float("nan"), float("nan")]
    r = stats.binomtest(int(x), int(n)).proportion_ci(0.95, "exact"); return [r.low, r.high]

def hs1(models, data):
    rows = []; 
    for m in models:
        r = r2e(data[m["key"]].get("m555")); rows.append(dict(key=m["key"], family=m["family"], seen=m["seen"], role=m["role"], **(r or {"status": "missing"})))
    new = [r for r in rows if r["role"] == "T1" and not r["seen"] and r["status"] != "missing"]
    missing = [r["key"] for r in rows if r["role"] == "T1" and r["status"] == "missing"]
    unident = [r for r in new if r["status"] == "unidentifiable"]; inN = [r for r in new if r["status"] != "unidentifiable"]
    fam = {f: (sum(1 for r in inN if r["family"] == f), sum(1 for r in inN if r["family"] == f and r["status"] == "compressive")) for f in FAMS_T1}
    fs = tuple(fam[f][0] for f in FAMS_T1); X = sum(v[1] for v in fam.values()); N = sum(fs)
    out = dict(rows=rows, N=N, X=X, composition=dict(zip(FAMS_T1, fs)), families={f: dict(n=v[0], x=v[1]) for f, v in fam.items()}, unidentifiable=[r["key"] for r in unident], missing=missing,
               exact_ci=binom_ci(X, N))
    if N == 0: out.update(k=None, claim=None, reading="no new Tier-1 model analysed"); return out
    k = CR.k_cal(fs); out["k"] = k; out["table_row"] = CR.row(fs, k) if k is not None else None
    majority = all((2 * x > n) or n < 3 for n, x in fam.values()); out["family_majority_clause"] = majority
    if len(unident) > len(new) / 3: out.update(claim=False, reading="descriptive: more than a third of the new models are not identifiable (A12)")
    elif missing: out.update(claim=None, reading="INCOMPLETE: models missing " + ", ".join(missing))
    elif k is None: out.update(claim=False, reading="no k reaches size 0.05 for this composition: descriptive")
    else: out.update(claim=bool(X >= k and majority), reading=("claim: X >= k and every family with >= 3 models has a compressive majority" if X >= k and majority else "no claim (descriptive count)"))
    return out

def forest(rows, path, title):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    rows = [r for r in rows if r.get("ratio") is not None and r["role"] in ("T1", "seen")]
    order = {f: i for i, f in enumerate(FAMS_T1)}; rows.sort(key=lambda r: (order.get(r["family"], 9), r.get("params_B") or 0))
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(rows) + 1.5)); col = {"compressive": "#1b6ca8", "non-compressive": "#b5472f", "unidentifiable": "#888888"}
    for i, r in enumerate(rows):
        ax.errorbar(r["ratio"], i, xerr=[[r["ratio"] - r["ci"][0]], [r["ci"][1] - r["ratio"]]], fmt="D" if r["seen"] else "o", color=col.get(r["status"], "k"), mfc="white" if r["seen"] else None, capsize=2)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([f"{r['key']}{' (seen)' if r['seen'] else ''}" for r in rows], fontsize=7); ax.invert_yaxis(); ax.axvline(0, color="k", lw=0.5)
    ax.set_xlabel("a_fe / a_ref at R2/early on 1..557 (95% context-bootstrap CI)"); ax.set_title(title, fontsize=9)
    ax.text(1.0, -0.12, "blue compressive, red non-compressive, grey not identifiable; open diamond = seen model", transform=ax.transAxes, ha="right", fontsize=6)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)

# ------------------------------------------------------------------ H-S2
def design(ms, extra=()):
    fam = sorted({m["family"] for m in ms}); cols = [np.array([m["family"] == f for m in ms], float) for f in fam]
    for f in fam:
        gs = sorted({m["group"] for m in ms if m["family"] == f})
        for g in gs[1:]: cols.append(np.array([(m["family"] == f and m["group"] == g) for m in ms], float))
    x = np.log10(np.array([m["params_B"] for m in ms]) * 1e9); X = np.column_stack(cols + [x - x.mean()] + [np.asarray(e, float) - np.mean(e) for e in extra]); return X, fam, x

def ols_b(ms, y, extra=()):
    X, fam, x = design(ms, extra); n, p = X.shape; rank = np.linalg.matrix_rank(X); df = n - rank
    if df < 1: return dict(n=n, rank=rank, df=df, b=None)
    XtXi = np.linalg.pinv(X.T @ X); beta = XtXi @ X.T @ y; res = y - X @ beta; s2 = float(res @ res) / df; ib = len(fam) + sum(len({m["group"] for m in ms if m["family"] == f}) - 1 for f in fam)
    se = math.sqrt(s2 * XtXi[ib, ib]); t = stats.t.ppf(0.975, df)
    return dict(n=n, rank=int(rank), df=int(df), b=float(beta[ib]), se=se, ci=[float(beta[ib] - t * se), float(beta[ib] + t * se)], se_unit=float(math.sqrt(XtXi[ib, ib])), sigma=math.sqrt(s2))

def within_family(ms, y):
    out = {}
    for f in sorted({m["family"] for m in ms}):
        idx = [i for i, m in enumerate(ms) if m["family"] == f]; gs = {}
        for i in idx: gs.setdefault(ms[i]["group"], []).append(i)
        contributing = sum(len(v) for v in gs.values() if len(v) >= 2); sxx = sxy = 0.0; ss = {}
        for g, ii in gs.items():
            if len(ii) < 2: continue
            xx = np.array([math.log10(ms[i]["params_B"] * 1e9) for i in ii]); yy = np.array([y[i] for i in ii]); xx -= xx.mean(); yy -= yy.mean(); sxx += float(xx @ xx); sxy += float(xx @ yy)
        out[f] = dict(n=len(idx), within_ss_log10_params=sxx, slope=(sxy / sxx if sxx > 0 else None), eligible=bool(contributing >= 3))
    return out

def leverage(ms):
    ss = {}
    for f in sorted({m["family"] for m in ms}):
        gs = {}
        for m in ms:
            if m["family"] == f: gs.setdefault(m["group"], []).append(math.log10(m["params_B"] * 1e9))
        ss[f] = sum(float(((np.array(v) - np.mean(v)) ** 2).sum()) for v in gs.values() if len(v) >= 2)
    tot = sum(ss.values()); return dict(ss=ss, total=tot, share={f: (v / tot if tot else None) for f, v in ss.items()})

def hs2_block(ms, y, extra_names=None):
    """ms: model dicts (params_B, group, family, d, L, flag_D, seen, key), y: outcome. Returns the registered report and the sensitivities."""
    def one(sel, extra=False):
        sub = [i for i in range(len(ms)) if sel(ms[i])]; mm = [ms[i] for i in sub]; yy = np.array([y[i] for i in sub])
        if len(mm) < 4: return dict(n=len(mm), b=None, note="too few models")
        ex = (np.log10([m["d"] for m in mm]), [m["L"] for m in mm]) if extra else ()
        r = ols_b(mm, yy, ex); wf = within_family(mm, yy); r["within_family"] = wf; r["leverage"] = leverage(mm)
        el = [v["slope"] for v in wf.values() if v["eligible"] and v["slope"] is not None]
        r["trend_language"] = bool(r.get("b") is not None and (r["ci"][0] > 0 or r["ci"][1] < 0) and el and all(np.sign(s) == np.sign(r["b"]) for s in el))
        return r
    S = {"primary": one(lambda m: True), "plus_log10_d_and_L": one(lambda m: True, extra=True), "drop_D_models": one(lambda m: not m["flag_D"]),
         "drop_llama_70B": one(lambda m: m["key"] != "Llama-3.1-70B"), "new_only": one(lambda m: not m["seen"])}
    return S

def hs2(models, data, grid="m555", key="ratio"):
    ms, y = [], []
    for m in models:
        if m["role"] not in ("T1", "seen") or m["family"] not in FAMS_T1: continue
        r = r2e(data[m["key"]].get(grid))
        if r is None: continue
        v = r["ratio"] if key == "ratio" else r["share_mag"]
        if v is None: continue
        ms.append(m); y.append(v)
    return ms, np.array(y)

# ------------------------------------------------------------------ WF arm
def wf_arm(models, data):
    out = {}
    for m in models:
        for cell in ("R2_early", "R2_late"):
            d = data[m["key"]].get("wf_" + cell)
            if not d: continue
            tn = stats.t.ppf(0.95, 29); ses = [d.get("total_resid_jack_se"), d.get("total_resid_boot_se")]; se_tot = None if any(v is None for v in ses) else max(ses)      # a missing SE is reported as missing, never as a zero-width interval
            rec = dict(decoder_free=dict(slope=d["slope_ln_total_resid_sd"], se=se_tot, ci90=None if se_tot is None else [d["slope_ln_total_resid_sd"] - tn * se_tot, d["slope_ln_total_resid_sd"] + tn * se_tot]))
            for t in ("ln", "sqrt", "lin"):
                if t not in d: continue
                dg = d[t]["diag"]; se = max(d[t]["jack"][WFKEY], d[t]["boot"][WFKEY]); ok = dg["r2"] >= FLOOR
                est = d[t]["est"][WFKEY]; ci90 = [est - tn * se, est + tn * se]
                rec[t] = dict(r2=dg["r2"], reported=bool(ok), wf=est if ok else None, se=se if ok else None, ci90=ci90 if ok else None, dispersion_term=dg["s_sig"] if ok else None, gain_term=dg["s_g"] if ok else None,
                              label="WF slope, ln-n target" if t == "ln" else f"WF slope, {t} target")
            out[f"{m['key']}|{cell}"] = rec
    return out

# ------------------------------------------------------------------ random-init
def randinit(models, data, trained_hs3):
    """Random-init runs (role randinit) and the Pythia step-0 baselines (role step0, GPT-NeoX; M555 results, hs3 on the 4-reference grid): per architecture, runs present at R2/early (H-S3 definition),
    runs with a compressive verdict, one-sided 95% upper bound, paired contrast of S_round against the trained reference of each run."""
    arch = {}
    for m in models:
        if m["role"] not in ("randinit", "step0"): continue
        d = data[m["key"]]
        if m["role"] == "step0": h = hs3_cell(d.get("hs3_g557")); r = r2e(d.get("m555"))
        else: h = hs3_cell(d.get("hs3_g999")); r = r2e(d.get("g999") or d.get("m555"))
        a = arch.setdefault(m["arch"], dict(runs=[], seen=m["seen"], grid="M555 (4 references)" if m["role"] == "step0" else "G999"))
        a["runs"].append(dict(key=m["key"], seed=m.get("seed"), ref=m["ri_reference"], hs3=h, status=None if r is None else r["status"], verdict=None if r is None else r["verdict"], ratio=None if r is None else r["ratio"]))
    for a_, a in arch.items():
        runs = [r for r in a["runs"] if r["hs3"] is not None]; K = len(runs); x = sum(1 for r in runs if r["hs3"]["present"])
        a.update(K=K, n_present=x, n_compressive=sum(1 for r in a["runs"] if r["status"] == "compressive"), n_with_verdict=sum(1 for r in a["runs"] if r["status"] is not None),
                 upper95=(1 - 0.05 ** (1 / K) if (K and x == 0) else (binom_ci(x, K)[1] if K else None)))
        refs = sorted({r["ref"] for r in runs}); a["ref"] = refs[0] if len(refs) == 1 else None
        t = trained_hs3.get(a["ref"]) if a["ref"] else None; a["trained_ref_S_round"] = None if not t else t["S_round"]
        a["paired_contrast_S_round"] = [trained_hs3[r["ref"]]["S_round"] - r["hs3"]["S_round"] for r in runs if r["ref"] in trained_hs3] or None
    return arch

# ------------------------------------------------------------------ H-S5
def _pr_ok(pr, grid):
    """A pair_reps file is used only if it was built on the grid of the statistic (M555 for a_fe/a_ref, G999 for S_round); files without a grid label are accepted (older runs)."""
    return pr is not None and pr.get("grid") in (None, grid)

def pairs(models, data):
    out = []; byk = {m["key"]: m for m in models}
    for m in models:
        if m["role"] != "pair_inst": continue
        b = byk.get(m["pair"])
        if b is None: continue
        rb, ri = r2e(data[b["key"]].get("m555")), r2e(data[m["key"]].get("m555"))
        prm, prg = data[m["key"]].get("pair_reps_m555"), data[m["key"]].get("pair_reps_g999")
        hb, hi = hs3_cell(data[b["key"]].get("hs3_g999")), hs3_cell(data[m["key"]].get("hs3_g999"))
        rec = dict(base=b["key"], instruct=m["key"], delta_ratio=None, delta_S_round=None, grids=dict(ratio="M555", S_round="G999"))
        if rb and ri:
            d = ri["ratio"] - rb["ratio"]; rec["delta_ratio"] = dict(value=d)
            if _pr_ok(prm, "M555") and "ratio_delta" in prm: rec["delta_ratio"].update(ci=[float(np.percentile(prm["ratio_delta"], 2.5)), float(np.percentile(prm["ratio_delta"], 97.5))], method="paired context bootstrap (M555 roots)")
            else: s = math.hypot(rb["se"], ri["se"]); rec["delta_ratio"].update(ci=[d - 1.96 * s, d + 1.96 * s], method="UNPAIRED normal approximation (no M555 pair_reps): a deviation; conservative, ignores the positive correlation from shared carriers")
        if hb and hi:
            d = hi["S_round"] - hb["S_round"]; rec["delta_S_round"] = dict(value=d)
            if _pr_ok(prg, "G999") and "S_round_delta" in prg: rec["delta_S_round"].update(ci=[float(np.percentile(prg["S_round_delta"], 2.5)), float(np.percentile(prg["S_round_delta"], 97.5))], method="paired context bootstrap (G999 roots)")
            else:
                s = math.hypot((hb["S_ci"][1] - hb["S_ci"][0]) / 3.92, (hi["S_ci"][1] - hi["S_ci"][0]) / 3.92); rec["delta_S_round"].update(ci=[d - 1.96 * s, d + 1.96 * s], method="UNPAIRED normal approximation (no G999 pair_reps): a deviation")
        out.append(rec)
    return out

# ------------------------------------------------------------------ H-S4 (descriptive)
def hs4(models, data):
    """R2/late verdict and a_fe/a_ref (with context-bootstrap interval) for every Tier-1 and seen model, per grid (Pythia: M555 only), with log10 parameters and the calibration-resampling flip rate if flip_R2_late_<grid>.json exists."""
    rows = []
    for m in models:
        if m["role"] not in ("T1", "seen"): continue
        for grid in ("m555", "g999"):
            if grid == "g999" and m["family"] == "Pythia": continue
            c = cell_ratio(data[m["key"]].get(grid), "R2/late")
            if not c: continue
            fl = data[m["key"]].get("flip_" + grid)
            rows.append(dict(key=m["key"], grid=grid, family=m["family"], seen=m["seen"], log10_params=math.log10(m["params_B"] * 1e9), verdict=c["verdict"], ratio=c["ratio"], ci=c["ci"], a_fe=c["a_fe"], flip_rate=None if not fl else fl.get("flip_rate")))
    sp = {}
    for grid in ("m555", "g999"):
        rr = [r for r in rows if r["grid"] == grid]
        if len(rr) >= 4: q = stats.spearmanr([r["log10_params"] for r in rr], [r["ratio"] for r in rr]); sp[grid] = dict(n=len(rr), rho=float(q.statistic), p=float(q.pvalue))
    return dict(rows=rows, spearman=sp)

# ------------------------------------------------------------------ driver
def run(registry, datadir, outdir, only_seen=False, excluded=None):
    os.makedirs(outdir, exist_ok=True); models = json.load(open(registry))
    excl = (excluded if isinstance(excluded, dict) else json.load(open(excluded))) if excluded else {}
    unknown = [k for k in excl if k not in {m["key"] for m in models}]
    if unknown: raise SystemExit(f"unknown excluded keys {unknown}")
    data = {}
    for m in models:
        d = os.path.join(datadir, m["key"].replace(":", "_")); g = lambda n: jl(os.path.join(d, n))
        data[m["key"]] = dict(m555=g("results_m555.json"), g999=g("results_g999.json"), hs3_g999=g("hs3_g999.json"), hs3_g557=g("hs3_g557.json"), allayer=g("results_allayer.json"), pair_reps_m555=g("pair_reps_m555.json"), pair_reps_g999=g("pair_reps_g999.json"),
                              flip_m555=g("flip_R2_late_m555.json"), flip_g999=g("flip_R2_late_g999.json"), wf_R2_early=g("wf_R2_early.json"), wf_R2_late=g("wf_R2_late.json"))
    if only_seen: models = [m for m in models if m["seen"] or m["role"] in ("pair_inst",)]
    models = [m for m in models if m["key"] not in excl]
    S = {"excluded": excl}; L = ["# Sweep summary", ""]
    L += ["Excluded under registration section 4 (k below is the k(N) table value for the realised composition): " + ("none" if not excl else "; ".join(f"{k}: {v}" for k, v in excl.items())), ""]
    # 1 H-S1
    h1 = hs1([m for m in models if m["role"] in ("T1", "seen")], data); S["hs1"] = h1
    L += ["## 1. H-S1 tally (R2/early on M555; new models only)", "", f"Composition (Llama/OLMo/Pythia/Granite) {list(h1['composition'].values())}, N = {h1['N']}, X = {h1['X']}, k = {h1.get('k')}, family-majority clause {h1.get('family_majority_clause')}; exact 95% binomial interval for X/N {[round(v, 3) for v in h1['exact_ci']]}; **reading: {h1.get('reading')}**.", ""]
    if h1.get("table_row"): tr = h1["table_row"]; L += [f"Size at p0 = 0.6 for rho = 0 / 0.2 / 0.4: {fmt(tr['size_rho0.0'])} / {fmt(tr['size_rho0.2'])} / {fmt(tr['size_rho0.4'])}; power at 0.9: {fmt(tr['pow0.9_rho0.0'], 2)} / {fmt(tr['pow0.9_rho0.2'], 2)} / {fmt(tr['pow0.9_rho0.4'], 2)}.", ""]
    L += ["| model | family | seen | verdict | status | a_fe/a_ref [95% CI] | tau_a/a_ref | margin (a_fe-tau_a)/a_ref | power |", "|---|---|---|---|---|---|---|---|---|"]
    for r in h1["rows"]:
        if r.get("ratio") is None: L.append(f"| {r['key']} | {r['family']} | {r['seen']} | missing | | | | | |"); continue
        L.append(f"| {r['key']} | {r['family']} | {r['seen']} | {r['verdict'][:48]} | {r['status']} | {r['ratio']:.2f} [{r['ci'][0]:.2f}, {r['ci'][1]:.2f}] | {r['tau_a_over_a_ref']:.2f} | {r['margin']:.2f} | {fmt(r['power'], 2)} |")
    L += ["", "Family-by-family (compressive / in N): " + ", ".join(f"{f} {v['x']}/{v['n']}" for f, v in h1["families"].items()), ""]
    fr = [dict(r, params_B=next(m["params_B"] for m in models if m["key"] == r["key"])) for r in h1["rows"]]
    if any(r.get("ratio") is not None for r in fr): forest(fr, os.path.join(outdir, "forest_hs1_m555.png"), "H-S1: R2/early a_fe/a_ref on 1..557"); L += ["![forest](forest_hs1_m555.png)", ""]
    # 2 H-S2
    S["hs2"] = {}; L += ["## 2. H-S2 (estimate on 1..557; family FE + generation terms + b log10 params)", ""]
    for grid, label in (("m555", "M555 (all Tier-1 incl. Pythia)"), ("g999", "G999 (non-Pythia)")):
        ms, y = hs2(models, data, grid)
        if len(ms) < 4: L += [f"- {label}: {len(ms)} models, not estimated", ""]; continue
        if grid == "g999": ms2 = [m for m in ms]
        blk = hs2_block(ms, y); S["hs2"][grid] = blk; p = blk["primary"]
        L += [f"### {label}: N = {p['n']}, rank {p['rank']}, df {p['df']}", "", "| variant | N | df | b (per decade) | 95% t-interval | trend language |", "|---|---|---|---|---|---|"]
        for k, v in blk.items():
            L.append(f"| {k} | {v['n']} | {v.get('df')} | {fmt(v.get('b'))} | {'' if v.get('b') is None else '[%.3f, %.3f]' % tuple(v['ci'])} | {v.get('trend_language')} |")
        lv = p["leverage"]; L += ["", "Leverage (within-group SS of log10 params): " + ", ".join(f"{f} {v:.2f} ({100 * (lv['share'][f] or 0):.0f}%)" for f, v in lv["ss"].items()) + f"; total {lv['total']:.2f}.",
              "Within-family slopes: " + ", ".join(f"{f} {fmt(v['slope'])}{'' if v['eligible'] else ' (not in the conjunction)'}" for f, v in p["within_family"].items()) + "."]
        L.append("")
    if "m555" in S["hs2"] and "g999" in S["hs2"]:
        a, b = S["hs2"]["m555"]["primary"], S["hs2"]["g999"]["primary"]
        npy, _y = hs2([m for m in models if m["family"] != "Pythia"], data, "m555"); npb = hs2_block(npy, _y)["primary"] if len(npy) >= 4 else None
        if npb and npb.get("b") is not None and b.get("b") is not None:
            overlap = not (npb["ci"][1] < b["ci"][0] or b["ci"][1] < npb["ci"][0]); same = np.sign(npb["b"]) == np.sign(b["b"])
            S["hs2"]["grid_reading"] = "grids agree" if (overlap and same) else "grid-dependent; no trend claim on either grid"
            if not (overlap and same):
                for g_ in ("m555", "g999"):
                    for v_ in S["hs2"][g_].values(): v_["trend_language"] = False; v_["trend_language_note"] = "suppressed: grid-dependent reading"
            L += [f"Grid reading (non-Pythia models, M555 vs G999): b = {npb['b']:.3f} vs {b['b']:.3f}: **{S['hs2']['grid_reading']}**", ""]
    ms, y = hs2(models, data, "m555", "share_mag")
    if len(ms) >= 4: blk = hs2_block(ms, y); S["hs2"]["share_mag_m555"] = blk; p = blk["primary"]; L += [f"Secondary outcome share_mag (M555): b = {fmt(p.get('b'))}, 95% interval {'' if p.get('b') is None else [round(v, 3) for v in p['ci']]}, df {p.get('df')}", ""]
    ms, y = hs2(models, data, "g999", "share_mag")
    if len(ms) >= 4: blk = hs2_block(ms, y); S["hs2"]["share_mag_g999"] = blk; p = blk["primary"]; L += [f"Secondary outcome share_mag (G999, non-Pythia): b = {fmt(p.get('b'))}, 95% interval {'' if p.get('b') is None else [round(v, 3) for v in p['ci']]}, df {p.get('df')}; the context-bootstrap interval of each model's share_mag comes from scale_plan/v03/grid_profile.py, not from this script", ""]
    # 3 H-S3
    S["hs3"] = {}; L += ["## 3. H-S3 per-model tests (R2/early; t_H one-sided 0.05 at df = |H|-1, p_N on the cleaned N, lower bound of the S_round context CI above 0)", "", "| model | grid | R(100) | S_round [95% CI] | t_H (df) | p_N | present |", "|---|---|---|---|---|---|---|"]
    tally = {}
    for m in models:
        if m["role"] not in ("T1", "seen", "pair_inst", "descr_single", "descr_digit", "descr_digit_seen"): continue
        d = data[m["key"]]; g = "g999" if m["family"] != "Pythia" else "g557"; h = hs3_cell(d.get("hs3_" + g))
        if not h: continue
        S["hs3"][m["key"]] = h
        lab = "weakly present (descriptive)" if (m["family"] == "Pythia" and h["weakly_present"]) else str(h["present"])
        L.append(f"| {m['key']}{' (seen)' if m['seen'] else ''} | {g} | {h['R100']:.2f} | {h['S_round']:.2f} [{h['S_ci'][0]:.2f}, {h['S_ci'][1]:.2f}] | {h['tH']:.2f} ({h['df']}) | {h['pN']:.3f} | {lab} |")
        if m["role"] == "T1" and not m["seen"] and m["family"] != "Pythia": tally.setdefault(m["family"], []).append(h["present"])
    nt = sum(len(v) for v in tally.values()); xt = sum(sum(v) for v in tally.values()); S["hs3_tally"] = dict(X=xt, N=nt, exact_ci=binom_ci(xt, nt), by_family={f: [sum(v), len(v)] for f, v in tally.items()})
    L += ["", f"Descriptive tally (no claim): {xt} of {nt} new G999 models present; exact 95% interval {[round(v, 3) for v in binom_ci(xt, nt)]}; by family " + ", ".join(f"{f} {sum(v)}/{len(v)}" for f, v in tally.items()) + ".", ""]
    # 4 H-S5
    S["hs5"] = pairs(models, data); L += ["## 4. H-S5 paired differences (instruct minus base)", ""]
    for r in S["hs5"]:
        for k in ("delta_ratio", "delta_S_round"):
            v = r[k]; L.append(f"- {r['instruct']} - {r['base']}: {k} = " + ("not available" if not v else f"{v['value']:+.3f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}] ({v['method']})"))
    L.append("")
    S["hs4"] = hs4(models, data); L += ["## 4b. H-S4 (descriptive): R2/late verdict and a_fe/a_ref by grid, with the calibration-resampling flip rate", "", "| model | grid | R2/late verdict | a_fe/a_ref [95% CI] | log10 params | flip rate |", "|---|---|---|---|---|---|"]
    for r in S["hs4"]["rows"]: L.append(f"| {r['key']}{' (seen)' if r['seen'] else ''} | {r['grid']} | {str(r['verdict'])[:40]} | {r['ratio']:.2f} [{r['ci'][0]:.2f}, {r['ci'][1]:.2f}] | {r['log10_params']:.2f} | {fmt(r['flip_rate'], 2)} |")
    L += ["", "Spearman rho of a_fe/a_ref against log10 parameters (descriptive; not a test of anything): " + (", ".join(f"{g} n = {v['n']}, rho = {v['rho']:.2f}" for g, v in S["hs4"]["spearman"].items()) or "fewer than 4 models"), ""]
    # 5 per-layer profiles
    S["per_layer"] = {}; L += ["## 5. Per-layer profile of a_fe / a_ref (descriptive)", ""]
    for m in models:
        if m["role"] not in ("T1", "seen"): continue
        for cell in ("R2/early", "R2/late"):
            p = per_layer(data[m["key"]].get("allayer") or data[m["key"]].get("m555"), cell)
            if p: S["per_layer"][f"{m['key']}|{cell}"] = p
    for k, p in S["per_layer"].items(): L.append(f"- {k}: " + ", ".join(f"L{l}: {v:.2f}" for l, v in sorted(p.items())))
    if S["per_layer"]:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4))
        for k, p in S["per_layer"].items():
            if k.endswith("R2/early") or k.endswith("R2/late"): ax.plot(sorted(p), [p[l] for l in sorted(p)], marker=".", lw=0.8, label=k)
        ax.set_xlabel("hidden-state index"); ax.set_ylabel("a_fe / a_ref (per layer)"); ax.legend(fontsize=5, ncol=2); fig.tight_layout(); fig.savefig(os.path.join(outdir, "per_layer_profiles.png"), dpi=140); plt.close(fig); L += ["", "![profiles](per_layer_profiles.png)"]
    L.append("")
    # 6 random-init
    S["randinit"] = randinit(models, data, S["hs3"]); L += ["## 6. Random-init, per architecture (no pooled rate)", "", "| architecture | K runs | present at R2/early | compressive verdict (of runs analysed) | one-sided 95% upper bound | trained reference S_round | S_round trained minus baseline, per run |", "|---|---|---|---|---|---|---|"]
    for a_, a in S["randinit"].items():
        L.append(f"| {a_} | {a['K']} | {a['n_present']} | {a['n_compressive']} of {a['n_with_verdict']} | {fmt(a['upper95'], 2)} | {fmt(a['trained_ref_S_round'], 2)} | {'' if not a['paired_contrast_S_round'] else ', '.join(f'{v:+.2f}' for v in a['paired_contrast_S_round'])} |")
    L.append("")
    # 7 WF arm
    S["wf"] = wf_arm(models, data); L += ["## 7. Descriptive WF arm (three probe targets; held-out r2 floor 0.90; no Weber or scalar-variability label)", "", "| model | cell | decoder-free slope [90%] | target | held-out r2 | WF slope | SE | dispersion term | gain term |", "|---|---|---|---|---|---|---|---|---|"]
    for k, rec in S["wf"].items():
        df_ = rec["decoder_free"]
        for t in ("ln", "sqrt", "lin"):
            if t not in rec: continue
            e = rec[t]; L.append(f"| {k.split('|')[0]} | {k.split('|')[1]} | {df_['slope']:+.4f} {'[SE missing]' if df_['ci90'] is None else '[%+.3f, %+.3f]' % tuple(df_['ci90'])} | {t} | {e['r2']:.3f} | {fmt(e['wf']) if e['reported'] else 'no axis'} | {fmt(e['se']) if e['reported'] else ''} | {fmt(e['dispersion_term']) if e['reported'] else ''} | {fmt(e['gain_term']) if e['reported'] else ''} |")
    L.append("")
    # 8 H-S6
    L += ["## 8. H-S6 (descriptive): digit-split vs single-token S_round / t_H", ""]
    S["hs6"] = {}
    for m in models:
        h = hs3_cell(data[m["key"]].get("hs3_g999") or data[m["key"]].get("hs3_g557")) if m["role"] in ("T1", "seen", "descr_digit", "descr_digit_seen", "pair_inst", "descr_single") else None
        if h: S["hs6"][m["key"]] = dict(family=m["family"], role=m["role"], digit=m["role"] in ("descr_digit", "descr_digit_seen"), S_round=h["S_round"], tH=h["tH"])
    for fam in sorted({v["family"] for v in S["hs6"].values()}):
        vs = [v for v in S["hs6"].values() if v["family"] == fam]; L.append(f"- {fam}: n = {len(vs)}, median S_round {np.median([v['S_round'] for v in vs]):.2f}, median t_H {np.median([v['tH'] for v in vs]):.2f}")
    dig = [v for v in S["hs6"].values() if v["digit"]]
    t1 = [S["hs6"][m["key"]] for m in models if m["role"] == "T1" and m["family"] != "Pythia" and m["key"] in S["hs6"]]
    if len(dig) >= 3 and len(t1) >= 3:
        for q in ("S_round", "tH"):
            u = stats.mannwhitneyu([v[q] for v in dig], [v[q] for v in t1], alternative="two-sided")
            S.setdefault("hs6_rank", {})[q] = dict(U=float(u.statistic), p=float(u.pvalue), n_digit=len(dig), n_t1=len(t1))
        L.append("- Two-sided Mann-Whitney, digit-split models (Qwen2.5, Falcon3; descriptive, no claim) vs new G999 Tier-1 models (Pythia left out): " + "; ".join(f"{q}: U = {v['U']:.1f}, p = {v['p']:.3f} (n = {v['n_digit']} vs {v['n_t1']})" for q, v in S["hs6_rank"].items()))
    L.append("- Qwen2.5 and Falcon3 are separate digit-split families; family and tokenization remain confounded within each, and Falcon3's 1B/3B/10B derive from the 7B (plan 2.3c).")
    json.dump(S, open(os.path.join(outdir, "summary.json"), "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    open(os.path.join(outdir, "summary.md"), "w").write("\n".join(L) + "\n"); return S

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--registry", default=os.path.join(HERE, "sweep_models.json")); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True); ap.add_argument("--only-seen", action="store_true")
    ap.add_argument("--excluded", default=None, help="JSON {model key: reason}: models excluded under registration section 4")
    a = ap.parse_args(); run(a.registry, a.data, a.out, a.only_seen, a.excluded); print("wrote", os.path.join(a.out, "summary.md"))
