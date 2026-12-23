"""Bisection of numeral intervals: the decision rule (one function, `label_model`). No randomness except the bootstrap, whose seed is an argument.

Input  Y: dict pair index -> array (n_cells, 4 frames, 2 assignments, 4 orders) of
          y = logit(label of the HIGH anchor) - logit(label of the LOW anchor); cells are the probes of that pair in ascending order, first and last cell = the anchors.
       design: list of dicts (pair, family, a, b, xs = ascending probe numerals including both anchors, in_fit).
Output: dict with `label` and every reported number.

The label rests on the exponent p of the power mean ((a^p + b^p)/2)^(1/p) that best places the bisection points of all usable pairs (p = -1 harmonic, 0 geometric, 1 arithmetic),
fitted with EQUAL weight of the two anchors. Two checks guard that reading. (1) A second fit with a free weight w of the high anchor (bias term kappa = w - 1/2). (2) The ratio contrast: the equal-weight exponent of the
pairs with ratio of 4 or more minus that of the pairs with ratio near 2. When the interval of kappa or of the contrast excludes 0 the exponent is not labelled
("Not a single power mean"): an anchor-side bias and a bisection point that moves with the anchor ratio both give this, and the design does not separate them.
The labels "Near the geometric mean" and "Near the arithmetic mean" state where the points lay; they are not names of a scale.
Displayed without any category: the regression of the functions' amplitude on number size and anchor ratio, the exponent per label assignment, and the residual regression.
Version 1.0 differs from 0.1 (frozen and validated on 2026-12-19, then revised after review) in: the two label names; no amplitude categories; the exponent per label
assignment; removal of two unused displayed numbers, one of which named a family that does not exist; `seed_for` and `resid_log_freq`. Thresholds, estimator, interval
method, the two checks and the label order are unchanged.

Constants below are the rule. Nothing here is tuned on model output."""
import zlib
import numpy as np

RULE_VERSION = "bisect-1.0"
ANCHOR_GATE = 0.90         # share of anchor cells classified with the demonstrated label, per frame and per assignment
MIN_FRAMES = 2
Q_MIN = 0.60               # separation index of a pair's function at its best cut
EDGE = 3                   # the cut must leave at least this many interior probes on each side
HALF_WINDOW = 8            # the local line uses the 8 probes below and the 8 above the cut
MIN_SHARE = 0.70           # share of the fit pairs that must be usable
MIN_LARGE = 4              # of them: at least 4 with ratio of 3 or more
FRAME_RANGE = 0.60         # largest allowed difference between frames in the exponent fitted without bias term
STEP_EXCESS = 0.08         # share of the functions' rise that lies at hundreds boundaries, beyond the share expected if the rise were spread evenly over the gaps between probes
LOW_RATIO, HIGH_RATIO = (1.7, 2.2), 4.0    # ratio contrast: exponent of the pairs with ratio of 4 or more minus exponent of the pairs with ratio 1.7 to 2.2
T975 = [np.nan, 12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064,
        2.060, 2.056, 2.052, 2.048, 2.045, 2.042]      # 0.975 quantile of Student t by degrees of freedom (30 or more: 2.042)
NBOOT = 400
P_GRID = np.round(np.arange(-3.0, 3.0001, 0.05), 2)
W_GRID = np.round(np.arange(0.25, 0.7501, 0.01), 2)
REF_HALF = 0.5             # the exponent halfway between geometric (0) and arithmetic (1)


# ---------------------------------------------------------------- pieces
def seed_for(model_key):
    """Bootstrap seed of a real model: crc32 of the text 'bisect|' + model key."""
    return zlib.crc32(f"bisect|{model_key}".encode())

def resid_log_freq(n, count):
    """Residual log token frequency for the residual regression. n: numerals, count: their counts (Pythia models: count of the space-prefixed numeral token in the Pythia
    training stream, numerals 1 to 557; other models: standalone mentions in the open pretraining text, 1 to 999; both columns of the deposited frequencies.csv).
    Residual = ln count minus a quadratic in ln n fitted by least squares to the numerals from 30 upward that have a positive count. -> array indexed by numeral (0 where there is no count)."""
    n = np.asarray(n, int); count = np.asarray(count, float); ok = np.isfinite(count) & (count > 0) & (n >= 30)
    co = np.polyfit(np.log(n[ok]), np.log(count[ok]), 2); out = np.zeros(1000); ok2 = np.isfinite(count) & (count > 0)
    out[n[ok2]] = np.log(count[ok2]) - np.polyval(co, np.log(n[ok2])); return out

def reference_t(ratio):
    """Relative position (in ln x) of the harmonic, geometric and arithmetic mean of anchors with this ratio: the three reference curves of the main figure."""
    return dict(harmonic=float(power_mean_t(-1.0, 0.5, ratio)), geometric=0.5, arithmetic=float(power_mean_t(1.0, 0.5, ratio)))

def power_mean_t(p, w, r):
    """Relative position in log coordinates, ln(M/a)/ln(b/a), of the weighted power mean M = ((1-w) a^p + w b^p)^(1/p) of anchors with ratio r = b/a. p = 0: t = w."""
    p = np.asarray(p, float); r = np.asarray(r, float)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        t = np.log((1 - w) + w * r ** p) / (p * np.log(r))
    return np.where(np.abs(p) < 1e-9, w, t)

def grid_table(ratios):
    """-> (T (n_grid, n_pairs), grid p, grid w)."""
    pp, ww = np.meshgrid(P_GRID, W_GRID, indexing="ij"); pp, ww = pp.ravel(), ww.ravel()
    return power_mean_t(pp[:, None], ww[:, None], np.asarray(ratios)[None, :]), pp, ww

def cut(D, xs_ext, W=None):
    """Best cut of a function D over ascending probes: the split that minimises the cumulative sum (everything below counted as 'low', everything above as 'high').
    xs_ext = [a, probes..., b]. W: optional (B, n) resampling weights. -> (bisection point(s), first index of the minimum, last index, separation index Q)."""
    D = np.asarray(D, float); n = len(D)
    V = D[None, :] if W is None else W * D[None, :]
    C = np.concatenate([np.zeros((V.shape[0], 1)), np.cumsum(V, axis=1)], axis=1)
    m = C.min(axis=1, keepdims=True); tol = 1e-12 * (1 + np.abs(C).max())
    ismin = C <= m + tol; first = ismin.argmax(axis=1); last = n - ismin[:, ::-1].argmax(axis=1)
    bp = 0.5 * (xs_ext[first] + xs_ext[last + 1])
    tot = np.abs(V).sum(axis=1); Q = np.where(tot > 0, (C[:, -1] - 2 * m[:, 0]) / np.where(tot > 0, tot, 1), 0.0)
    return bp, first, last, Q

def bisection_point(D, xs_ext, W=None, H=None):
    """Bisection point of one pair. Step 1: the best cut. Step 2: a least-squares line of D on x through the H probes below and the H above the cut; its zero is the
    bisection point when the slope is positive and the zero lies inside the window; the window is then centred once more on that zero. Otherwise the cut is kept.
    -> (bp, first, last, Q) as `cut`."""
    H = HALF_WINDOW if H is None else H
    D = np.asarray(D, float); n = len(D); x = np.asarray(xs_ext[1:-1], float); bp, first, last, Q = cut(D, xs_ext, W)
    Wm = np.ones((len(bp), n)) if W is None else W; idx = np.arange(n)[None, :]; k = (first + last + 1) // 2
    for _ in range(2):
        lo = np.clip(k - H, 0, max(n - 2 * H, 0)); w = Wm * ((idx >= lo[:, None]) & (idx < lo[:, None] + 2 * H))
        sw = w.sum(1); ok = sw > 2; sw = np.where(ok, sw, 1); mx = (w * x).sum(1) / sw; my = (w * D).sum(1) / sw
        sxx = (w * (x - mx[:, None]) ** 2).sum(1); sxy = (w * (x - mx[:, None]) * (D - my[:, None])).sum(1)
        with np.errstate(divide="ignore", invalid="ignore"): x0 = mx - my * sxx / sxy
        xlo = x[lo]; xhi = x[np.minimum(lo + 2 * H, n) - 1]
        good = ok & (sxy > 0) & (sxx > 0) & np.isfinite(x0) & (x0 >= xlo) & (x0 <= xhi)
        bp = np.where(good, x0, bp); k = np.where(good, np.searchsorted(x, np.where(good, x0, x[0])), k)
    return bp, first, last, Q

def pava(y):
    """Isotonic (non-decreasing) least-squares fit."""
    y = np.asarray(y, float); vals, wts, lens = [], [], []
    for v in y:
        vals.append(v); wts.append(1.0); lens.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            w = wts[-2] + wts[-1]; v2 = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / w; l = lens[-2] + lens[-1]
            vals[-2:] = [v2]; wts[-2:] = [w]; lens[-2:] = [l]
    return np.repeat(vals, lens)

def fit_grid(t, mult, T, pp, ww):
    """Least squares over the grid of sum_pairs mult * (t - T)^2. t, mult: (B, P). -> (p_joint, w_joint, p_nobias) each (B,)."""
    sse = (mult * t * t).sum(1)[:, None] - 2 * (mult * t) @ T.T + mult @ (T * T).T
    g = sse.argmin(1); nb = np.flatnonzero(np.abs(ww - 0.5) < 1e-9); g0 = nb[sse[:, nb].argmin(1)]
    return pp[g], ww[g], pp[g0]

def frame_curves(Y, design):
    """Per pair: d[f] = mean over assignments and orders (cells x frames)."""
    return {d["pair"]: Y[d["pair"]].mean(axis=(2, 3)) for d in design}

def anchor_gate(Y, design):
    """-> array (4 frames, 2 assignments): share of anchor cells (all pairs, both anchors, 4 orders) whose sign is the demonstrated one."""
    ok = np.zeros((4, 2)); n = 0
    for d in design:
        y = Y[d["pair"]]; ok += (y[0] < 0).sum(axis=2) + (y[-1] > 0).sum(axis=2); n += 2 * y.shape[3]
    return ok / n


# ---------------------------------------------------------------- the rule
def label_model(Y, design, seed=0, resid_table=None, nboot=NBOOT):
    out = dict(rule=RULE_VERSION); rng = np.random.default_rng(seed)
    # 1. frame gate
    g = anchor_gate(Y, design); used = [f for f in range(4) if g[f].min() >= ANCHOR_GATE]
    out.update(anchor_share=g.round(4).tolist(), frames_used=used)
    if len(used) < MIN_FRAMES:
        out.update(label="Unusable", reason="anchors not classified under both label assignments in two frames"); return out
    # 2. functions: frame-normalised mean over used frames
    d = frame_curves(Y, design)
    scale = np.array([np.median(np.concatenate([np.abs(d[q["pair"]][1:-1, f]) for q in design])) for f in range(4)]); scale[scale <= 0] = 1.0
    D = {q["pair"]: (d[q["pair"]][1:-1][:, used] / scale[used]).mean(axis=1) for q in design}
    # 3. per pair: cut, separation, usable
    fit = [q for q in design if q["in_fit"]]; rows = []; byq = {q["pair"]: q for q in design}
    for q in design:
        xs = np.asarray(q["xs"], float); bp, first, last, Q = bisection_point(D[q["pair"]], xs); n = len(xs) - 2
        located = bool(first[0] >= EDGE and last[0] <= n - EDGE)
        a, b = q["a"], q["b"]
        rows.append(dict(pair=q["pair"], family=q["family"], a=a, b=b, ratio=b / a, bp=float(bp[0]), t=float(np.log(bp[0] / a) / np.log(b / a)), Q=float(Q[0]), located=located,
                         usable=bool(located and Q[0] >= Q_MIN), in_fit=q["in_fit"], t_harmonic=reference_t(b / a)["harmonic"], t_arithmetic=reference_t(b / a)["arithmetic"]))
    out["pairs"] = rows
    U = [r for r in rows if r["in_fit"] and r["usable"]]
    n_small = sum(r["ratio"] < 1.3 for r in U); n_large = sum(r["ratio"] >= 3 for r in U)
    out.update(n_usable=len(U), n_fit=len(fit), n_small=n_small, n_large=n_large)
    if len(U) < MIN_SHARE * len(fit) or n_large < MIN_LARGE:
        out.update(label="Unusable", reason="too few pairs with a monotone function and a located bisection point"); return out
    # 4. exponent: point estimates
    ratios = np.array([r["ratio"] for r in U]); T, pp, ww = grid_table(ratios); t0 = np.array([r["t"] for r in U])[None, :]; one = np.ones_like(t0)
    pj, wj, p0 = fit_grid(t0, one, T, pp, ww)
    out.update(p=float(pj[0]), kappa=float(wj[0] - 0.5), p_nobias=float(p0[0]))
    out["p_nobias_by_family"] = {}
    for fname in sorted({r["family"] for r in U}):
        m = np.array([[1.0 if r["family"] == fname else 0.0 for r in U]]); out["p_nobias_by_family"][fname] = float(fit_grid(t0, m, T, pp, ww)[2][0])
    # 5. frame agreement (exponent without bias term, per frame, same usable pairs)
    pf = []
    for f in used:
        tf = []
        for r in U:
            q = byq[r["pair"]]; xs = np.asarray(q["xs"], float); bpf = bisection_point(d[q["pair"]][1:-1, f], xs)[0][0]; tf.append(np.log(bpf / q["a"]) / np.log(q["b"] / q["a"]))
        pf.append(float(fit_grid(np.array(tf)[None, :], one, T, pp, ww)[2][0]))
    out.update(p_nobias_by_frame=pf, frame_range=float(max(pf) - min(pf)))
    # 5b. displayed only: exponent per label assignment (0: the low anchor carries the first label of the set; 1: swapped). A label preference shifts the two in opposite directions.
    pa = []
    for s_ in (0, 1):
        ta = []
        for r in U:
            q = byq[r["pair"]]; xs = np.asarray(q["xs"], float); Ds = (Y[q["pair"]][1:-1, :, s_, :].mean(axis=2)[:, used] / scale[used]).mean(axis=1)
            bpa = float(np.clip(bisection_point(Ds, xs)[0][0], q["a"] + 0.5, q["b"] - 0.5)); ta.append(np.log(bpa / q["a"]) / np.log(q["b"] / q["a"]))
        pa.append(float(fit_grid(np.array(ta)[None, :], one, T, pp, ww)[2][0]))
    out["p_nobias_by_assignment"] = pa
    # 6. steps at hundreds
    num = den = exp_ = 0.0
    for r in U:
        q = byq[r["pair"]]; xs = np.asarray(q["xs"][1:-1]); f_ = pava(D[q["pair"]]); den += f_[-1] - f_[0]; nb = 0
        for H in range(100 * (int(q["a"]) // 100 + 1), int(q["b"]), 100):
            k = int(np.searchsorted(xs, H))
            if 2 <= k <= len(xs) - 2: num += f_[k] - f_[k - 1]; nb += 1
        exp_ += (f_[-1] - f_[0]) * nb / (len(xs) - 1)
    out["step_share"] = float(num / den) if den > 0 else 0.0; out["step_excess"] = float((num - exp_) / den) if den > 0 else 0.0
    # 7. bootstrap: pairs within family, decades within pair
    P = len(U); tb = np.empty((nboot, P)); mult = np.zeros((nboot, P)); amp0 = np.empty(P)
    for k, r in enumerate(U):
        q = byq[r["pair"]]; xs = np.asarray(q["xs"], float); blocks = (xs[1:-1] // 10).astype(int); ub, inv = np.unique(blocks, return_inverse=True)
        cnt = rng.multinomial(len(ub), np.full(len(ub), 1 / len(ub)), size=nboot); bp = bisection_point(D[q["pair"]], xs, cnt[:, inv].astype(float))[0]
        tb[:, k] = np.log(bp / q["a"]) / np.log(q["b"] / q["a"])
    fam = np.array([r["family"] for r in U])
    for fname in np.unique(fam):
        idx = np.flatnonzero(fam == fname); draw = rng.integers(0, len(idx), size=(nboot, len(idx)))
        for c in range(len(idx)): np.add.at(mult, (np.arange(nboot), idx[draw[:, c]]), 1.0)
    bj, bw, b0 = fit_grid(tb, mult, T, pp, ww)
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    out.update(p_ci=ci(bj), kappa_ci=ci(bw - 0.5), p_nobias_ci=ci(b0), t_boot_sd=tb.std(axis=0).round(4).tolist())
    # 7b. ratio contrast: exponent (equal weights) of the high-ratio pairs minus that of the low-ratio pairs
    mlo = ((ratios >= LOW_RATIO[0]) & (ratios <= LOW_RATIO[1])).astype(float)[None, :]; mhi = (ratios >= HIGH_RATIO).astype(float)[None, :]
    if mlo.sum() >= 3 and mhi.sum() >= 3:
        out["p_low_ratio"] = float(fit_grid(t0, mlo, T, pp, ww)[2][0]); out["p_high_ratio"] = float(fit_grid(t0, mhi, T, pp, ww)[2][0]); out["ratio_contrast"] = out["p_high_ratio"] - out["p_low_ratio"]
        okb = ((mult * mlo).sum(1) > 0) & ((mult * mhi).sum(1) > 0)
        out["ratio_contrast_ci"] = ci((fit_grid(tb, mult * mhi, T, pp, ww)[2] - fit_grid(tb, mult * mlo, T, pp, ww)[2])[okb])
    else: out.update(ratio_contrast=None, ratio_contrast_ci=[None, None])
    # 7c. displayed only, no category: amplitude of the function (mean of the upper third of the probes minus mean of the lower third) against number size and anchor ratio.
    # Least squares over usable pairs: ln amplitude = c + theta_size * ln(low anchor) + theta_ratio * ln(ln ratio); 95% t-intervals, the pair is the unit.
    for k, r in enumerate(U):
        Dq = D[r["pair"]]; n3 = max(1, len(Dq) // 3); amp0[k] = Dq[-n3:].mean() - Dq[:n3].mean(); r["amplitude"] = float(amp0[k])
    okp = amp0 > 0; out["theta_size"] = out["theta_ratio"] = None; out["theta_size_ci"] = out["theta_ratio_ci"] = [None, None]
    if okp.sum() >= 8:
        X = np.column_stack([np.ones(okp.sum()), np.log([r["a"] for r in U])[okp], np.log(np.log(ratios[okp]))]); yv = np.log(amp0[okp])
        beta, *_ = np.linalg.lstsq(X, yv, rcond=None); res = yv - X @ beta; df = len(yv) - 3; cov = (res @ res / df) * np.linalg.inv(X.T @ X); se = np.sqrt(np.diag(cov)); tq = T975[min(df, len(T975) - 1)]
        out.update(theta_size=float(beta[1]), theta_ratio=float(beta[2]), theta_size_ci=[float(beta[1] - tq * se[1]), float(beta[1] + tq * se[1])], theta_ratio_ci=[float(beta[2] - tq * se[2]), float(beta[2] + tq * se[2])])
    # 8. label
    out["bias_detected"] = bool(out["kappa_ci"][0] > 0 or out["kappa_ci"][1] < 0)
    rc = out["ratio_contrast_ci"]; out["ratio_dependent"] = bool(rc[0] is not None and (rc[0] > 0 or rc[1] < 0))
    lo, hi = out["p_nobias_ci"]
    if out["frame_range"] > FRAME_RANGE: out.update(label="Unusable", reason="frames disagree")
    elif out["step_excess"] >= STEP_EXCESS: out["label"] = "Steps at hundreds"
    elif out["bias_detected"] or out["ratio_dependent"]: out["label"] = "Not a single power mean"
    elif lo <= 0 <= hi and hi < REF_HALF: out["label"] = "Near the geometric mean"
    elif lo <= 1 <= hi and lo > REF_HALF: out["label"] = "Near the arithmetic mean"
    elif lo > 0 and hi < 1: out["label"] = "Between"
    elif hi < 0 or lo > 1: out["label"] = "Outside"
    else: out["label"] = "Not located"
    # 9. secondary numbers (no label depends on them)
    out["secondary"] = secondary(Y, D, design, rows, resid_table)
    return out


def secondary(Y, D, design, rows, resid_table=None):
    """Recency, label preference and the residual regression. Descriptive; no label depends on them."""
    S = {}; byp = {r["pair"]: r for r in rows}
    rec = [(Y[q["pair"]][1:-1][..., [0, 3]].mean() - Y[q["pair"]][1:-1][..., [1, 2]].mean()) / 2 for q in design]       # orders 0 and 3 end on the high anchor
    S["recency"] = float(np.mean(rec)); S["label_bias"] = float(np.mean([(Y[q["pair"]][1:-1][:, :, 1].mean() - Y[q["pair"]][1:-1][:, :, 0].mean()) / 2 for q in design]))
    if resid_table is not None:
        e, F, O, R10 = [], [], [], []
        for q in design:
            if not q["in_fit"] or not byp[q["pair"]]["usable"]: continue
            xs = np.asarray(q["xs"][1:-1]); res = D[q["pair"]] - pava(D[q["pair"]]); sa, sb = str(q["a"]).zfill(3), str(q["b"]).zfill(3)
            for x, r_ in zip(xs, res):
                s = str(int(x)).zfill(3); e.append(r_); F.append(resid_table[int(x)]); R10.append(float(x % 10 == 0))
                O.append(sum(s[i] == sb[i] for i in (1, 2)) - sum(s[i] == sa[i] for i in (1, 2)))
        X = np.column_stack([np.ones(len(e)), F, O, R10]); beta = np.linalg.lstsq(X, np.array(e), rcond=None)[0]
        S.update(resid_freq=float(beta[1]), resid_overlap=float(beta[2]), resid_round10=float(beta[3]))
    return S
