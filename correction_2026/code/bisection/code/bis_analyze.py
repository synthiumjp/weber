#!/usr/bin/env python
"""Stored logits of one model -> the Y structure of the frozen rule (bisect-1.0) -> `bisect_rule.label_model` -> analysis.json, analysis.txt and position_by_ratio.csv (plan sections 1, 5, 6, 9).
Y[pair] = array (cells, frames, assignments, orders) of y = logit(label of the HIGH anchor) - logit(label of the LOW anchor), cells = probes of the pair in ascending order (anchors included),
computed in float64 from the stored float32 logits. The rule is imported from sims_v2/bisect_rule.py (read only), with its own `seed_for` and `resid_log_freq`; nothing of it is copied except the three lines that rebuild
the pair functions D for display (checked against the rule's own bisection points) and the bootstrap loop that gives the per-pair interval of the main figure (checked against the rule's own `t_boot_sd`).
Main result: position_by_ratio.csv and the same table in analysis.txt (per pair: relative position t of the point with its interval, harmonic, geometric and arithmetic reference); the label is a summary of it.
Usage: python -I -B bis_analyze.py --run-dir DIR [--out DIR/analysis.json] [--txt DIR/analysis.txt] [--csv DIR/position_by_ratio.csv] [--model-key K] [--nboot N] [--seed S]. Exit 0 done, 2 the run directory does not verify."""
import argparse, csv, importlib.util, json, math, os, sys
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
import bis_common as BC, bis_prompts as BP

def load_rule(sims_dir=None):
    fp = os.path.join(sims_dir or BC.SIMS_DIR, "bisect_rule.py"); spec = importlib.util.spec_from_file_location("bisect_rule", fp); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); m.__file__ = fp; return m

# ------------------------------------------------------------------ stored logits -> Y
def hi_lo_columns(st):
    """-> array (frames, assignments, 2): for each frame and assignment the stored column (0 or 1) that holds the label of the high anchor and the one that holds the label of the low anchor."""
    out = np.zeros((st.n_frames, BP.N_ASSIGN, 2), int)
    for f, (t, labset) in enumerate(st.frames):
        for s in range(BP.N_ASSIGN):
            hi, lo = st.label_of(True, labset, s), st.label_of(False, labset, s)
            out[f, s] = (list(st.labels[labset]).index(hi), list(st.labels[labset]).index(lo))
    return out

def build_Y(st, set_name, arr):
    """arr: structured array (l0, l1, ...) in pass-index order. -> dict pair -> (cells, frames, assignments, orders) float64."""
    cells = st.cells(set_name); F, O = st.n_frames, st.n_orders
    if len(arr) != len(cells) * F * BP.N_ASSIGN * O: raise ValueError(f"{len(arr)} stored passes, the set has {len(cells) * F * BP.N_ASSIGN * O}")
    L = np.stack([arr["l0"].astype(np.float64), arr["l1"].astype(np.float64)], axis=-1).reshape(len(cells), F, BP.N_ASSIGN, O, 2); hl = hi_lo_columns(st); y = np.zeros(L.shape[:-1])
    for f in range(F):
        for s in range(BP.N_ASSIGN): y[:, f, s, :] = L[:, f, s, :, hl[f, s, 0]] - L[:, f, s, :, hl[f, s, 1]]
    Y = {}; pairs = np.array([j for j, _ in cells])
    for j in st.pair_ids(set_name): Y[j] = y[pairs == j]
    return Y

LABELS = BC.load_settings()["labels"]                    # the ONE place of the label strings (bis_settings.json); the rule's own strings must equal them (tested)
LABEL_KEY = {v: k for k, v in LABELS.items()}

def resid_table(R, stim_dir, set_name):
    """Residual log token frequency of every numeral, by the rule's own `resid_log_freq` (count column: Pythia training-stream counts for the common set, open-text mentions for the extended set)."""
    col = "pile_space_token_count_1_557" if set_name == "common" else "open_text_mentions"
    rows = list(csv.DictReader(open(os.path.join(stim_dir, "frequencies.csv"))))
    return R.resid_log_freq([int(r["n"]) for r in rows], [float(r[col]) if r[col] not in ("", "nan", "NaN") else np.nan for r in rows])

def pair_functions(Y, design, used):
    """The functions D of the rule (frame-normalised mean over the frames used), rebuilt for display."""
    d = {q["pair"]: Y[q["pair"]].mean(axis=(2, 3)) for q in design}
    scale = np.array([np.median(np.concatenate([np.abs(d[q["pair"]][1:-1, f]) for q in design])) for f in range(Y[design[0]["pair"]].shape[1])]); scale[scale <= 0] = 1.0
    return {q["pair"]: (d[q["pair"]][1:-1][:, used] / scale[used]).mean(axis=1) for q in design}

def pair_intervals(R, design, D, res, seed, nboot):
    """95% percentile interval of the relative position t of every usable fit pair, from the rule's own bootstrap (decades of probes within pair): the same draws, in the same order, from the same seed
    as `label_model` (its first use of the random stream). Returns (dict pair -> (lo, hi), max |sd - rule's t_boot_sd|)."""
    rng = np.random.default_rng(seed); U = [r for r in res["pairs"] if r["in_fit"] and r["usable"]]; byq = {q["pair"]: q for q in design}; tb = np.empty((nboot, len(U)))
    for k, r in enumerate(U):
        q = byq[r["pair"]]; xs = np.asarray(q["xs"], float); blocks = (xs[1:-1] // 10).astype(int); ub, inv = np.unique(blocks, return_inverse=True)
        cnt = rng.multinomial(len(ub), np.full(len(ub), 1 / len(ub)), size=nboot); bp = R.bisection_point(D[q["pair"]], xs, cnt[:, inv].astype(float))[0]
        tb[:, k] = np.log(bp / q["a"]) / np.log(q["b"] / q["a"])
    iv = {r["pair"]: (float(np.percentile(tb[:, k], 2.5)), float(np.percentile(tb[:, k], 97.5))) for k, r in enumerate(U)}
    return iv, float(np.abs(tb.std(axis=0).round(4) - np.asarray(res["t_boot_sd"])).max())

def position_rows(res, iv):
    """Rows of the main table: one per pair the rule returns (every pair of the set when the anchor gate passed)."""
    out = []
    for r in res.get("pairs", []):
        lo, hi = iv.get(r["pair"], (None, None))
        out.append(dict(pair=r["pair"], family=r["family"], low_anchor=r["a"], high_anchor=r["b"], ratio=r["ratio"], in_fit=int(bool(r["in_fit"])), located=int(bool(r["located"])), usable=int(bool(r["usable"])), point=r["bp"], t=r["t"],
                        t_lo=lo, t_hi=hi, t_harmonic=r["t_harmonic"], t_geometric=0.5, t_arithmetic=r["t_arithmetic"], separation_index=r["Q"], amplitude=r.get("amplitude")))
    return out
CSV_FIELDS = ["pair", "family", "low_anchor", "high_anchor", "ratio", "in_fit", "located", "usable", "point", "t", "t_lo", "t_hi", "t_harmonic", "t_geometric", "t_arithmetic", "separation_index", "amplitude"]

def write_csv(path, rows):
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS); w.writeheader()
        for r in rows: w.writerow({k: ("" if r[k] is None else (repr(float(r[k])) if isinstance(r[k], (float, np.floating)) else r[k])) for k in CSV_FIELDS})
    os.replace(tmp, path)

def tolist(o):
    if isinstance(o, dict): return {str(k): tolist(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [tolist(v) for v in o]
    if isinstance(o, np.ndarray): return tolist(o.tolist())
    if isinstance(o, (np.floating,)): return None if not np.isfinite(o) else float(o)
    if isinstance(o, float): return None if not math.isfinite(o) else o
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.bool_,)): return bool(o)
    return o

# ------------------------------------------------------------------ the analysis
def analyze(arr, st, set_name, model_key="model", R=None, nboot=None, seed=None, stim_dir=None):
    R = R or load_rule(); Y = build_Y(st, set_name, arr); design = st.design_for_rule(set_name); rt = resid_table(R, stim_dir or st.dir, set_name)
    seed = R.seed_for(model_key) if seed is None else seed; nb = int(nboot or R.NBOOT)
    res = R.label_model(Y, design, seed=seed, resid_table=rt, nboot=nb)
    if res["label"] not in LABEL_KEY: raise ValueError(f"the rule returned the label {res['label']!r}, which is not in bis_settings.json")
    out = dict(model_key=model_key, set=set_name, seed=int(seed), nboot=nb, rule=res.get("rule"), label=res["label"], label_key=LABEL_KEY[res["label"]], reason=res.get("reason"), result=res)
    used = res["frames_used"]; out["frames_used"] = used; out["frames"] = [list(f) for f in st.frames]; iv = {}
    if len(used) >= R.MIN_FRAMES:
        D = pair_functions(Y, design, used); out["functions"] = {str(q["pair"]): dict(x=q["xs"][1:-1], D=D[q["pair"]]) for q in design}
        if "pairs" in res:
            byq = {q["pair"]: q for q in design}
            out["function_rebuild_max_abs_diff_in_bisection_point"] = max(abs(float(R.bisection_point(D[r["pair"]], np.asarray(byq[r["pair"]]["xs"], float))[0][0]) - r["bp"]) for r in res["pairs"])
        if "t_boot_sd" in res: iv, out["interval_check_max_abs_diff_in_sd"] = pair_intervals(R, design, D, res, seed, nb)
    out["positions"] = position_rows(res, iv); out["gates"] = gate_report(R, res, design); out["per_ratio"] = per_ratio_table(res, design)
    out["label_reasons"] = label_reasons(R, res); out["exponents"] = exponent_tables(res, st); out["wording"] = wording(out, model_key)
    return tolist(out)

def exponent_tables(res, st):
    """Exponent (equal weight, no bias term) per ratio family, per frame used and per label assignment: displayed, no label (the per-frame spread is gate 3)."""
    if "p_nobias_by_frame" not in res: return None
    names = [f"{st.frames[f][0]}/{st.frames[f][1]}" for f in res["frames_used"]]
    return dict(by_family=res.get("p_nobias_by_family"), by_frame=dict(zip(names, res["p_nobias_by_frame"])), by_assignment={"0 (the low anchor carries the first label of the set)": res["p_nobias_by_assignment"][0], "1 (swapped)": res["p_nobias_by_assignment"][1]},
                joint_exponent_with_free_weight=res.get("p"), kappa=res.get("kappa"))

def frame_probability_summary(arr, st):
    """Summed probability of the two labels per pass: median and range per frame (all passes). Displayed only; it enters no label."""
    F, A, O = st.n_frames, BP.N_ASSIGN, st.n_orders; n = len(arr) // (F * A * O); fr = np.tile(np.repeat(np.arange(F), A * O), n); out = {}
    for f in range(F):
        v = arr["psum"][fr == f].astype(np.float64); out[f"{st.frames[f][0]}/{st.frames[f][1]}"] = dict(median=float(np.median(v)), min=float(v.min()), max=float(v.max()), n=int(v.size))
    return out

def vocab_diagnostics(arr, label_ids, st, set_name):
    """Share of passes whose vocabulary maximum is one of the two scored labels; mean gap between the vocabulary maximum and the larger label logit (>= 0). Descriptive."""
    F, A, O = st.n_frames, BP.N_ASSIGN, st.n_orders; n = len(arr) // (F * A * O); fr = np.tile(np.repeat(np.arange(F), A * O), n)
    ids = np.array([label_ids[st.frames[f][1]] for f in range(F)])
    top_is_label = (arr["vid"] == ids[fr, 0]) | (arr["vid"] == ids[fr, 1])
    gap = arr["vmax"].astype(np.float64) - np.maximum(arr["l0"], arr["l1"]).astype(np.float64)
    return dict(share_top_token_is_a_label=float(top_is_label.mean()), by_frame=[float(top_is_label[fr == f].mean()) for f in range(F)], mean_gap_vmax_minus_label=float(gap.mean()), max_gap=float(gap.max()), min_gap=float(gap.min()))

def gate_report(R, res, design):
    """The gates in the plan's order with the reason for each: list of dict(gate, passed, reason). Gates after a failed gate are 'not evaluated'."""
    G = []; share = res.get("anchor_share"); used = res.get("frames_used", []); g1 = len(used) >= R.MIN_FRAMES
    txt = "; ".join(f"frame {f + 1}: " + "/".join(f"{v:.3f}" for v in share[f]) + (" used" if f in used else " not used") for f in range(len(share))) if share else ""
    G.append(dict(gate="1 anchors", passed=g1, reason=f"a frame is used when the share of anchor cells with the demonstrated sign is at least {R.ANCHOR_GATE:g} under each label assignment separately; {len(used)} frames used, at least {R.MIN_FRAMES} needed. Shares (assignment 0/1): {txt}"))
    if not g1: G.append(dict(gate="2 monotone function", passed=None, reason="not evaluated (gate 1 failed)")); G.append(dict(gate="3 frames agree", passed=None, reason="not evaluated (gate 1 failed)")); return G
    if "n_usable" in res:
        n_u, n_f = res["n_usable"], res["n_fit"]; ok_share = n_u >= R.MIN_SHARE * n_f; ok_large = res["n_large"] >= R.MIN_LARGE
        G.append(dict(gate="2 monotone function", passed=bool(ok_share and ok_large), reason=f"usable fit pairs (separation index >= {R.Q_MIN:g} and at least {R.EDGE} probes on each side of the cut): {n_u} of {n_f} = {n_u / max(n_f, 1):.2f}, needed at least {R.MIN_SHARE:g} "
                      f"({'met' if ok_share else 'NOT met'}); usable pairs with ratio 3 or more: {res['n_large']}, needed at least {R.MIN_LARGE} ({'met' if ok_large else 'NOT met'})"))
    if "frame_range" not in res: G.append(dict(gate="3 frames agree", passed=None, reason="not evaluated (gate 2 failed)")); return G
    ok = res["frame_range"] <= R.FRAME_RANGE
    G.append(dict(gate="3 frames agree", passed=bool(ok), reason=f"exponent fitted per frame (no bias term): {', '.join(f'{p:.2f}' for p in res['p_nobias_by_frame'])}; range {res['frame_range']:.2f}, allowed at most {R.FRAME_RANGE:g}"))
    return G

def label_reasons(R, res):
    """Reasons along the label table, in its order, for a model that passed the gates."""
    if "p_nobias_ci" not in res: return []
    lo, hi = res["p_nobias_ci"]; L = []
    L.append(f"{LABELS['steps']}: excess share {res['step_excess']:.3f} (share {res['step_share']:.3f}); the label applies from {R.STEP_EXCESS:g}: {'APPLIES' if res['step_excess'] >= R.STEP_EXCESS else 'no'}")
    kc = res["kappa_ci"]; L.append(f"{LABELS['not_single']}, weight check (a): fitted weight of the high anchor {0.5 + res['kappa']:.2f} [{0.5 + kc[0]:.2f}, {0.5 + kc[1]:.2f}] (kappa {res['kappa']:+.2f} [{kc[0]:+.2f}, {kc[1]:+.2f}]): {'interval of kappa excludes 0' if res['bias_detected'] else 'interval of kappa contains 0'}")
    rc = res.get("ratio_contrast_ci", [None, None])
    L.append(f"{LABELS['not_single']}, ratio contrast (b): " + (f"exponent of ratio >= {R.HIGH_RATIO:g} minus exponent of ratio {R.LOW_RATIO[0]:g} to {R.LOW_RATIO[1]:g}: {res['ratio_contrast']:+.2f} [{rc[0]:+.2f}, {rc[1]:+.2f}]: {'interval excludes 0' if res['ratio_dependent'] else 'interval contains 0'}"
             if res.get("ratio_contrast") is not None else "not computed (fewer than 3 usable pairs in a ratio group)"))
    L.append(f"Exponent (equal weight): {res['p_nobias']:.2f} [{lo:.2f}, {hi:.2f}]; {LABELS['near_geometric']} needs 0 inside and the interval below {R.REF_HALF:g}; {LABELS['near_arithmetic']} needs 1 inside and the interval above {R.REF_HALF:g}; {LABELS['between']}: inside (0, 1); {LABELS['outside']}: wholly below 0 or above 1")
    return L

def per_ratio_table(res, design):
    """One row per family: pairs, usable pairs, mean ratio, mean relative position of the point of the usable fit pairs (0 low anchor, 1 high anchor; geometric 0.5), the same under the harmonic and the arithmetic mean, and the exponent fitted to that family alone."""
    rows = []; pairs = res.get("pairs", [])
    for fam in dict.fromkeys(q["family"] for q in design):
        P = [r for r in pairs if r["family"] == fam]
        if not P: continue
        U = [r for r in P if r["usable"] and r["in_fit"]]
        rows.append(dict(family=fam, n_pairs=len(P), n_usable=len(U), ratio_mean=float(np.mean([r["ratio"] for r in P])), t_mean_usable=(float(np.mean([r["t"] for r in U])) if U else None), t_harmonic=float(np.mean([r["t_harmonic"] for r in P])), t_geometric=0.5,
                         t_arithmetic=float(np.mean([r["t_arithmetic"] for r in P])), p_nobias=res.get("p_nobias_by_family", {}).get(fam), in_fit=bool(P[0]["in_fit"])))
    return rows

# ------------------------------------------------------------------ wording (plan section 9, sentence for sentence)
def pstr(res):
    p, ci = res["p_nobias"], res["p_nobias_ci"]; return f"{p:.2f} [{ci[0]:.2f}, {ci[1]:.2f}]"

def frames_sentence(out):
    fr = ", ".join(f"{out['frames'][f][0]}/{out['frames'][f][1]}" for f in out["frames_used"]) or "none"
    return f"Frames used: {fr}; the figure and table are position_by_ratio.csv and the table above."

def wording(out, key):
    """The sentence the plan allows for the label (section 9) with its numbers filled in, preceded by the frames sentence. Nothing beyond those sentences is a claim."""
    res = out["result"]; k = out["label_key"]
    if k == "near_geometric":
        s = (f"In {key}, the points of equal preference lay near the geometric mean of the anchors (power-mean exponent {pstr(res)}, equal weights assumed), not near the arithmetic mean. Exponents below 0 are not excluded. "
             "An exponent of 0.5 with a weight of the high anchor of about 0.43 gives the same result in most simulated runs. A compressive scale, a linear scale with proportional spread, and similarity in token frequency are not separated.")
    elif k == "near_arithmetic":
        s = (f"In {key}, the points of equal preference lay near the arithmetic mean of the anchors (power-mean exponent {pstr(res)}, equal weights assumed), not near the geometric mean. Exponents above 1 are not excluded. "
             "An exponent of 0.5 with a weight of the high anchor of about 0.57 gives the same result in most simulated runs. A linear scale, coarse coding by leading digits and one-sided saturation are not separated.")
    elif k in ("between", "outside"):
        where = "between the means" if k == "between" else ("below the geometric" if res["p_nobias_ci"][1] < 0 else "above the arithmetic")
        s = f"The exponent was {pstr(res)}, {where}."
    elif k == "not_single":
        parts = []
        if res.get("ratio_dependent"): rc = res["ratio_contrast_ci"]; parts.append(f"the equal-weight exponent differed between ratios near 2 and ratios of 4 or more by {res['ratio_contrast']:+.2f} [{rc[0]:+.2f}, {rc[1]:+.2f}]")
        if res.get("bias_detected"): kc = res["kappa_ci"]; parts.append(f"the fitted weight of the high anchor was {0.5 + res['kappa']:.2f} [{0.5 + kc[0]:.2f}, {0.5 + kc[1]:.2f}]")
        s = ("The points were not described by one power mean with equal weights: " + "; ".join(parts) + " (table). An anchor-side preference and a point that moves with the ratio are not separated. No comparison with human data is made.")
    elif k == "steps":
        s = f"{res['step_share']:.2f} of the functions' rise lay at hundreds boundaries. The exponent is not interpreted."
    else:
        why = out.get("reason") or (f"the interval of the exponent, [{res['p_nobias_ci'][0]:.2f}, {res['p_nobias_ci'][1]:.2f}], falls under no label above" if "p_nobias_ci" in res else "no reason recorded")
        s = f"No statement about the point is possible for {key}. Reason: {why}."
    return dict(frames_sentence=frames_sentence(out), label_sentence=s)

# ------------------------------------------------------------------ text report
def fmt(v, d=2): return "n/a" if v is None else f"{v:.{d}f}"

def report(A, diag=None, psum=None):
    res = A["result"]; L = []; add = L.append
    add(f"BISECTION ANALYSIS  model {A['model_key']}  stimulus set {A['set']}  rule {A['rule']}  bootstrap {A['nboot']} draws, seed {A['seed']}")
    add(""); add(f"LABEL: {A['label']}" + (f"   (reason: {A['reason']})" if A.get("reason") else "")); add("")
    add("GATES (plan section 5, in this order)")
    for g in A["gates"]: add(f"  {g['gate']}: " + ("not evaluated" if g["passed"] is None else ("PASS" if g["passed"] else "FAIL")) + f". {g['reason']}")
    add("")
    if "p_nobias_ci" in res:
        add("LABEL TABLE (in order; the first that applies decides)")
        for s in A["label_reasons"]: add("  " + s)
        add("")
        add(f"EXPONENT (equal weight of the anchors): p = {res['p_nobias']:.2f}, 95% interval [{res['p_nobias_ci'][0]:.2f}, {res['p_nobias_ci'][1]:.2f}]  (-1 harmonic, 0 geometric, 1 arithmetic)")
        add(f"WEIGHT FIT (check a): kappa = {res['kappa']:+.2f} [{res['kappa_ci'][0]:+.2f}, {res['kappa_ci'][1]:+.2f}], joint exponent {res['p']:.2f} [{res['p_ci'][0]:.2f}, {res['p_ci'][1]:.2f}]")
        add("RATIO CONTRAST (check b): " + (f"{res['ratio_contrast']:+.2f} [{res['ratio_contrast_ci'][0]:+.2f}, {res['ratio_contrast_ci'][1]:+.2f}] (exponent at ratio >= 4: {res['p_high_ratio']:.2f}; at ratio 1.7 to 2.2: {res['p_low_ratio']:.2f})" if res.get("ratio_contrast") is not None else "not computed"))
        add(f"STEPS: share of the rise at hundreds boundaries {res['step_share']:.3f}, excess over an even spread {res['step_excess']:.3f}"); add("")
    if res.get("pairs"):
        add("MAIN RESULT: relative position t of the point of equal preference, t = ln(point / low anchor) / ln(ratio), per pair, with its 95% interval (decades of probes bootstrapped, the rule's own draws; usable fit pairs only), against the three references")
        add(f"  {'pair':>4s} {'family':6s}{'low':>5s}{'high':>5s}{'ratio':>7s} {'use':>3s}{'point':>8s}{'t':>7s}{'t lo':>7s}{'t hi':>7s}{'t harm':>8s}{'t geo':>7s}{'t arith':>8s}")
        for r in A["positions"]:
            add(f"  {r['pair']:4d} {r['family']:6s}{r['low_anchor']:5d}{r['high_anchor']:5d}{r['ratio']:7.2f} {('yes' if r['usable'] else 'no'):>3s}{r['point']:8.1f}{r['t']:7.3f}{fmt(r['t_lo'], 3):>7s}{fmt(r['t_hi'], 3):>7s}{r['t_harmonic']:8.3f}{r['t_geometric']:7.2f}{r['t_arithmetic']:8.3f}" + ("" if r["in_fit"] else "   [across 100, description only]") + ("" if r["usable"] or not r["in_fit"] else "   [not usable: not in the fit]"))
        add("")
        add("PER-RATIO TABLE (family means; p = exponent fitted to the usable pairs of that family alone)")
        add(f"  {'family':8s}{'pairs':>6s}{'usable':>7s}{'ratio':>7s}{'t mean':>8s}{'t harm':>8s}{'t geo':>7s}{'t arith':>8s}{'p':>8s}")
        for r in A["per_ratio"]: add(f"  {r['family']:8s}{r['n_pairs']:6d}{r['n_usable']:7d}{r['ratio_mean']:7.2f}{fmt(r['t_mean_usable'], 3):>8s}{r['t_harmonic']:8.3f}{r['t_geometric']:7.2f}{r['t_arithmetic']:8.3f}{fmt(r['p_nobias']):>8s}" + ("" if r["in_fit"] else "   (description only)"))
        add("")
    ex = A.get("exponents")
    if ex:
        add("EXPONENT (equal weight) PER FAMILY, PER FRAME AND PER LABEL ASSIGNMENT (displayed, no label)")
        add("  per family: " + ", ".join(f"{k} {v:.2f}" for k, v in (ex["by_family"] or {}).items())); add("  per frame: " + ", ".join(f"{k} {v:.2f}" for k, v in ex["by_frame"].items()))
        add("  per label assignment: " + ", ".join(f"{k}: {v:.2f}" for k, v in ex["by_assignment"].items())); add("")
    fn = A.get("functions")
    if fn:
        add("EVERY PAIR'S FUNCTION D(x) (mean of y over assignments and orders, divided by the frame's median |D|, averaged over the frames used; probe: value; anchors excluded)")
        for r in A["positions"]:
            f = fn.get(str(r["pair"]))
            if f: add(f"  pair {r['pair']} ({r['low_anchor']} to {r['high_anchor']}): " + " ".join(f"{int(x)}:{v:.2f}" for x, v in zip(f["x"], f["D"])))
        add("")
    add("DISPLAYED, NO LABEL")
    sec = res.get("secondary") or {}
    if sec: add(f"  recency (orders ending on the high anchor minus the others, half): {fmt(sec.get('recency'), 3)}; label preference (second assignment minus first, half): {fmt(sec.get('label_bias'), 3)}")
    if "resid_freq" in sec: add(f"  residuals of D on residual log token frequency {sec['resid_freq']:+.3f}, digits shared with each anchor {sec['resid_overlap']:+.3f}, multiples of ten {sec['resid_round10']:+.3f}")
    if res.get("theta_size") is not None: add(f"  amplitude (mean D of the upper third of probes minus the lower third), ln amplitude on ln(low anchor): {res['theta_size']:+.2f} [{res['theta_size_ci'][0]:+.2f}, {res['theta_size_ci'][1]:+.2f}]; on ln(ln ratio): {res['theta_ratio']:+.2f} [{res['theta_ratio_ci'][0]:+.2f}, {res['theta_ratio_ci'][1]:+.2f}] (two coefficients, no category)")
    elif "p_nobias_ci" in res: add("  amplitude coefficients: not computed (fewer than 8 usable pairs with positive amplitude)")
    if psum: add("  summed probability of the two labels per pass (median [min, max] over all passes of the frame; enters no label): " + "; ".join(f"{k} {v['median']:.3f} [{v['min']:.3f}, {v['max']:.3f}]" for k, v in psum.items()))
    if diag: add(f"  read-out: share of passes whose vocabulary maximum is one of the two labels {diag['share_top_token_is_a_label']:.3f} (by frame {', '.join(f'{v:.2f}' for v in diag['by_frame'])}); mean gap vocabulary maximum minus larger label logit {diag['mean_gap_vmax_minus_label']:.2f}")
    add(""); add("WORDING ALLOWED BY THE PLAN (section 9)"); add("  " + A["wording"]["frames_sentence"]); add("  " + A["wording"]["label_sentence"])
    return "\n".join(L) + "\n"

def run(a, log=print):
    d = a.run_dir
    if not os.path.exists(os.path.join(d, "done.json")): log(f"{d}: no done.json (the run is not finished)"); return 2
    import bis_run as RUN
    msg = RUN.verify_done(d)
    if msg: log(f"{d}: {msg}"); return 2
    dj = json.load(open(os.path.join(d, "done.json"))); cfg = json.load(open(os.path.join(d, "run_config.json"))); st = BP.load(a.stimuli); arr = np.load(os.path.join(d, "logits.npy"))
    key = a.model_key or cfg.get("model_key") or "model"; set_name = dj.get("set") or cfg.get("set")
    R = load_rule(a.sims); A = analyze(arr, st, set_name, key, R, nboot=a.nboot, seed=a.seed, stim_dir=a.stimuli or BC.STIM_DIR)
    pre = json.load(open(os.path.join(d, "preflight.json"))); diag = vocab_diagnostics(arr, pre["label_ids"], st, set_name); psum = frame_probability_summary(arr, st)
    fz = BC.frozen_report(a.sims)
    A["readout"] = diag; A["summed_label_probability"] = psum; A["run_meta"] = dict(logits_sha256=dj["logits_sha256"], n_passes=dj.get("n_passes"), stimuli_sha256=BC.stimulus_hashes(a.stimuli), rule_sha256=BC.sha256_file(os.path.join(a.sims or BC.SIMS_DIR, "bisect_rule.py")),
                                              frozen_problems=fz["problems"], frozen_info=fz["info"], code_sha256=BC.code_hashes(), stimuli_manifest_problems=st.manifest_problems)
    out = a.out or os.path.join(d, "analysis.json"); base = os.path.dirname(os.path.abspath(out)); txt = a.txt or os.path.join(base, "analysis.txt"); csvp = a.csv or os.path.join(base, "position_by_ratio.csv")
    BC.atomic_write(out, json.dumps(tolist(A), indent=1, sort_keys=True)); BC.atomic_write(txt, report(A, diag, psum)); write_csv(csvp, A["positions"])
    log(f"{key}: {A['label']}" + (f" ({A['reason']})" if A.get("reason") else "")); return 0

def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0]); ap.add_argument("--run-dir", required=True); ap.add_argument("--out", default=None); ap.add_argument("--txt", default=None); ap.add_argument("--csv", default=None)
    ap.add_argument("--model-key", default=None); ap.add_argument("--nboot", type=int, default=None, help="override of the rule's bootstrap draws (tests only)"); ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--stimuli", default=None); ap.add_argument("--sims", default=None); return ap.parse_args(argv)

if __name__ == "__main__": sys.exit(run(parse()))
