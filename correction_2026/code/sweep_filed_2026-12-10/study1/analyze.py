#!/usr/bin/env python
"""Study 1 analysis: arrays (FORMAT.md) -> per band x readout verdicts (PREREG_DRAFT 1.3-1.5). Reuses numcode; adds only thin wrappers:
  * per-layer cross-validated distances (carrier main effect removed, no whitening) and their band MEAN;
  * band-level noise surrogate (see below) so noisecal can be applied to a band;
  * item-weighted versions of the matched-place / carry statistics (context-and-item bootstrap);
  * the 'not identifiable' rule and the 4-way verdict naming; the H1 gate across models.

v5 rule (numcode VALIDATION_v5 sec. 11.1): the VERDICT comes only from the repaired rule (numcode.ampctl / numcode.h1rule): per-layer-normalised
band mean, item-fixed-effects a_fe, round-matched carry contrast c (place = b AND c), extended-null thresholds, effect floor 0.25 a_ref, power
rule at s_ref 0.5, context-only bootstrap CIs. The place rule requires BOTH b (the carry step) AND c, so b is part of the verdict (v5 b = matched carry step from numcode). The pre-v5
statistics (a_pair, the pre-v5 item-weighted b, item-weighted / fixed-denominator CIs, old thresholds, old rule) are still computed and stored,
under keys labelled descriptive; they never enter the verdict.

Band surrogate: the mean over layers of the cross-validated squared distance equals (1/L) x the cross-validated distance of the feature
CONCATENATION of those layers. noisecal needs an (n, c, d) array, so it is fitted on the concatenation (layers random-projected to
max_cal_dim / L dimensions each if the exact concatenation would exceed --max-cal-dim; exact concatenation otherwise). The statistics of
the DATA always use the exact per-layer distances. The surrogate is a design decision of this pipeline, not validated in numcode.
"""
from __future__ import annotations
import argparse, hashlib, json, os, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "6"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "6")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import s1io
sys.path.insert(0, s1io.NUMCODE_PARENT)
from numcode.cvdist import CVDist
from numcode import noisecal as nc
from numcode import ampctl, h1rule
from numcode.matched import get_design, eps_a, eps_b, mean_pair_d2
from numcode.decomp import decompose
from numcode.probe import probe_cv
from numcode.outputmetric import OutputDist

NAMES = {"compressive": "compressive magnitude", "mixture": "compressive magnitude + place", "place": "place-or-format",
         "neither": "linear-or-nothing"}
FLOOR = 0.25          # effect-size floor, fraction of a_ref (VALIDATION_v5 sec. 8)
S_REF = 0.5           # primary power-rule reference identity share
RULE = "v5"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


# ------------------------------------------------------------------ data loading
def remove_carrier_mean(H, carrier):
    """Subtract, for every carrier id shared by >= 2 (item, slot) cells, the mean over the cells of that carrier (in place). Cells with a
    unique carrier id are left unchanged (a main effect of a unique natural sentence is not estimable)."""
    n, c, d = H.shape
    if all(len(np.unique(carrier[:, s])) == 1 for s in range(c)) and len({int(carrier[0, s]) for s in range(c)}) == c:
        H -= H.mean(0, keepdims=True)              # carrier == slot (shared carriers): the per-slot item mean
        return H
    flat = H.reshape(n * c, d)
    ids = carrier.reshape(-1)
    u, inv, cnt = np.unique(ids, return_inverse=True, return_counts=True)
    for k in np.flatnonzero(cnt > 1):
        idx = np.flatnonzero(inv == k)
        flat[idx] -= flat[idx].mean(0, keepdims=True)
    # item-specific (unique-carrier) cells: no carrier effect is estimable (PREREG 1.4 decision 5); only per-slot centring over items
    uniq = (cnt[inv] == 1).reshape(n, c)
    for s_ in range(c):
        m = uniq[:, s_]
        if m.sum() > 1:
            H[m, s_] -= H[m, s_].mean(0, keepdims=True)
    return H


def standardise_dims(H):
    """Scale-dominant-dimension sensitivity (PREREG 1.4, Fable M4.2; OPTIONAL, default off): divide every dimension by the sd of that dimension over ALL
    item x context cells (TOTAL variance, not noise variance; after carrier-mean removal). This is not whitening: no covariance, no noise model.
    Dimensions with ~zero variance are left unscaled (floor 1e-6 x mean variance) so they cannot blow up."""
    n, c, d = H.shape
    flat = H.reshape(n * c, d)
    var = flat.astype(np.float64).var(0)
    floor = 1e-6 * float(var.mean()) if var.mean() > 0 else 1.0
    flat /= np.sqrt(np.maximum(var, floor)).astype(np.float32)
    return H


def load_layer(root, readout, layer, carrier, std_dims=False, ctx_idx=None):
    mm = s1io.open_layer(root, readout, layer)
    # PREREG 1.4 sensitivity 3 (strata): ctx_idx = context slots kept (None = all, the default path). `carrier` must already be restricted to the same slots.
    H = np.array(mm if ctx_idx is None else mm[:, list(ctx_idx), :], dtype=np.float32)
    H = remove_carrier_mean(H, carrier)
    return standardise_dims(H) if std_dims else H


# ------------------------------------------------------------------ weighted statistics (item bootstrap)
def eps_a_w(D, M, w, den=None):
    i, j = M.i[M.keep], M.j[M.keep]
    pw = w[i] * w[j]
    tot = w.sum() ** 2 - (w ** 2).sum()
    ybar = float(w @ D @ w / tot) if den is None else den
    if pw.sum() <= 0:
        return np.nan
    x, y, sid = M.dln_k, D[i, j], M.sid
    sw = np.bincount(sid, pw, minlength=M.ns)
    ok = sw > 0
    xm = np.bincount(sid, pw * x, minlength=M.ns) / np.where(ok, sw, 1)
    ym = np.bincount(sid, pw * y, minlength=M.ns) / np.where(ok, sw, 1)
    xt, yt = x - xm[sid], y - ym[sid]
    sxx = float((pw * xt ** 2).sum())
    if sxx <= 0:
        return np.nan
    beta = float((pw * xt * yt).sum() / sxx)
    sd = float(np.sqrt(sxx / pw.sum()))
    return beta * sd / ybar


def eps_b_w(D, M, w, levels=(1, 2, 3), den=None):
    ar = np.arange(M.n - 1)
    A = np.full(M.n, np.nan); A[ar] = D[ar, ar + 1]
    Wt = np.zeros(M.n); Wt[ar] = w[ar] * w[ar + 1]
    sel = np.flatnonzero(np.isin(M.level, levels))
    tot = w.sum() ** 2 - (w ** 2).sum()
    ybar = float(w @ D @ w / tot) if den is None else den
    wc, dc, dk = [], [], []
    for q in sel:
        ct = M.ctrl[q]
        wk = Wt[ct]
        t = M.carry_i[q]
        if Wt[t] <= 0 or wk.sum() <= 0:
            continue
        wc.append(Wt[t]); dc.append(A[t]); dk.append((wk * A[ct]).sum() / wk.sum())
    if not wc:
        return np.nan
    wc, dc, dk = map(np.array, (wc, dc, dk))
    return float((wc * (dc - dk)).sum() / wc.sum() / ybar)


def draw_boot(c, n, B, seed, strata=None):
    """B context-weight draws (ms, B x c) and item-weight draws (ws, B x n). Default: plain multinomial over the c contexts (= resampled carriers
    in the crossed matched-carrier set). strata (optional list of c labels, e.g. carrier family P/U/H): resample WITHIN each stratum, keeping the
    stratum sizes fixed (carrier-family-stratified bootstrap, PREREG 1.4 sensitivity analysis)."""
    rng = np.random.default_rng(seed)
    ms, ws = [], []
    if strata is not None:
        strata = np.asarray(strata)
        assert len(strata) == c, "strata must label every context slot"
        groups = [np.flatnonzero(strata == g) for g in np.unique(strata)]
    while len(ms) < B:
        if strata is None:
            m = rng.multinomial(c, np.ones(c) / c).astype(float)
        else:
            m = np.zeros(c)
            for g in groups:
                m[g] = rng.multinomial(len(g), np.ones(len(g)) / len(g))
        if (m > 0).sum() < 2:
            continue
        ms.append(m); ws.append(rng.multinomial(n, np.ones(n) / n).astype(float))
    return np.array(ms), np.array(ws)


def stats_and_cis(D0, Dfun, ms, ws, nums):
    """Point statistics on D0; bootstrap with Dfun(b) -> D for context draw b. Returns stats and CIs:
    ctx (context-only: the ONLY CI used by the v5 verdict; keys a_fe, b, c; a / a_pair are the old raw statistic, descriptive), ctx_item (prereg
    item-weighted, DESCRIPTIVE), and *_fixden variants in which the denominator (mean pair d2) is held at its
    point estimate in every replicate (removes the ratio blow-up when the denominator is near 0). ybar_ci = bootstrap CI of the denominator."""
    Mp, Ma = get_design(nums, 100, "pair"), get_design(nums, 100, "absdelta")
    st = dict(a_pair=eps_a(D0, Mp)["eps"], b=eps_b(D0, Ma)["eps"],
              a_fe=ampctl.eps_a_ctrl(D0, Mp, mode="fe")["eps"], c=ampctl.eps_c(D0, nums)["eps"])      # v5 statistics (D only)
    ones = np.ones(len(nums))
    y0 = mean_pair_d2(D0)
    r = {k: [] for k in ("a_ctx", "b_ctx", "a_ci", "b_ci", "a_ctx_fd", "b_ctx_fd", "a_ci_fd", "b_ci_fd", "ybar", "a_fe", "c")}
    for b in range(len(ms)):
        Db = Dfun(b)
        r["a_ctx"].append(eps_a(Db, Mp)["eps"]); r["b_ctx"].append(eps_b(Db, Ma)["eps"])
        r["a_ci"].append(eps_a_w(Db, Mp, ws[b])); r["b_ci"].append(eps_b_w(Db, Ma, ws[b]))
        r["a_ctx_fd"].append(eps_a(Db, Mp, ybar=y0)["eps"]); r["b_ctx_fd"].append(eps_b(Db, Ma, ybar=y0)["eps"])
        r["a_ci_fd"].append(eps_a_w(Db, Mp, ws[b], den=y0)); r["b_ci_fd"].append(eps_b_w(Db, Ma, ws[b], den=y0))
        r["ybar"].append(mean_pair_d2(Db))
        r["a_fe"].append(ampctl.eps_a_ctrl(Db, Mp, mode="fe")["eps"]); r["c"].append(ampctl.eps_c(Db, nums)["eps"])
    ci = lambda v: (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5)))
    cis = dict(ctx=dict(a=ci(r["a_ctx"]), b=ci(r["b_ctx"]), a_fe=ci(r["a_fe"]), c=ci(r["c"])),      # a_fe, b, c: context-only = the validated v5 CIs
                ctx_item=dict(a=ci(r["a_ci"]), b=ci(r["b_ci"])),
               ctx_fixden=dict(a=ci(r["a_ctx_fd"]), b=ci(r["b_ctx_fd"])), ctx_item_fixden=dict(a=ci(r["a_ci_fd"]), b=ci(r["b_ci_fd"])),
               ybar=y0, ybar_ci=ci(r["ybar"]), ybar_ci_includes_0=bool(ci(r["ybar"])[0] <= 0),
               boot_sd=dict(a_ctx=float(np.nanstd(r["a_ctx"])), a_ci=float(np.nanstd(r["a_ci"])), b_ctx=float(np.nanstd(r["b_ctx"])), b_ci=float(np.nanstd(r["b_ci"])),
                            a_ctx_fd=float(np.nanstd(r["a_ctx_fd"])), a_ci_fd=float(np.nanstd(r["a_ci_fd"]))),
               n_carry=int(len(Ma.carry_i)), n_matched_pairs=int(Mp.keep.sum()), n_round=int(ampctl.eps_c(D0, nums).get("n_round", 0)))
    st["_check_w1"] = (eps_a_w(D0, Mp, ones) - st["a_pair"], eps_b_w(D0, Ma, ones) - st["b"])
    return st, cis


# ------------------------------------------------------------------ band distances
def project_for_cal(H, k, seed):
    n, c, d = H.shape
    if k >= d:
        return H
    P = np.random.default_rng(seed).standard_normal((d, k)).astype(np.float32) / np.sqrt(k)
    return (H.reshape(n * c, d) @ P).reshape(n, c, k)


def band_distances(root, meta, readout, layers, carrier, ms, max_cal_dim, keep_dists=None, want_surrogate=True, std_dims=False, ctx_idx=None):
    """Streams layers. Per-layer normalised band mean (ampctl.BandAccumulator: each layer's D and its B bootstrap matrices are divided by that
    layer's mean pair d2 before the mean over layers). Returns D_band, Dm (B,n,n) bootstrap band distances, per-layer D (unnormalised), surrogate
    H_cal (layers divided by sqrt(scale_l), so its cross-validated distance is L x the normalised band mean), k, per-layer normalised D, scales, state_msq (per-layer mean squared state norm)."""
    n, c, d = meta["n_items"], meta["n_ctx"], meta["d"]
    L = len(layers)
    k = d if L * d <= max_cal_dim else max_cal_dim // L
    acc = ampctl.BandAccumulator(n, len(ms))
    Dl, Dl_norm, state_msq = {}, {}, []
    Dmb = np.empty((len(ms), n, n), np.float32)
    Hcal = np.empty((n, c, k * L), np.float32) if want_surrogate else None
    for li, l in enumerate(layers):
        H = load_layer(root, readout, l, carrier, std_dims=std_dims, **({} if ctx_idx is None else dict(ctx_idx=ctx_idx)))   # PREREG 1.4 sensitivity 3 (strata)
        state_msq.append(float(np.mean(np.sum(np.asarray(H, np.float64) ** 2, axis=-1))))   # mean over items and contexts of ||h||^2
        cv = CVDist(H, dtype=np.float32)
        D = cv.D()
        for b in range(len(ms)):
            Dmb[b] = cv.D(ms[b])
        acc.add(D, Dmb, layer=l, readout=readout)      # hard abort on scale <= 0 / non-finite (PREREG A13)
        scale = ampctl.check_scale(acc.scales[-1], layer=l, readout=readout)   # guards the surrogate's 1/sqrt(scale) too
        Dl[l] = D.astype(np.float32); Dl_norm[l] = (D / scale).astype(np.float32)
        if want_surrogate:
            Hcal[:, :, li * k:(li + 1) * k] = project_for_cal(H, k, 17 + l) / np.sqrt(scale)
        del H, cv
    del Dmb
    sc = np.asarray(acc.scales, float); msq = np.asarray(state_msq, float)
    ratio = sc / msq                                    # scale relative to the layer's OWN state msq; ~0 only for numerically constant layers
    if (ratio < 1e-6).any():                            # numerically constant layer (rounding noise around D = 0): not identifiable (PREREG A13)
        bad = [(l, float(r_)) for l, r_ in zip(layers, ratio) if r_ < 1e-6]
        raise ValueError(f"layers {[l for l, _ in bad]} at {readout}: scale / mean squared state norm = {', '.join(f'{r_:.3g}' for _, r_ in bad)} < 1e-6 "
                         "- numerically constant (constant readout token?) - not identifiable; see PREREG A13")
    D_band, Dm, scales = acc.result()
    return D_band, Dm, Dl, Hcal, k, Dl_norm, scales, state_msq


# ------------------------------------------------------------------ calibration (h1rule.calibrate_v5, >= K replicates per null kind)
def _nan(d):
    return {k: (np.nan if v is None else v) for k, v in d.items()}


# ------------------------------------------------------------------ v7: cache / cell fingerprints (PREREG_CHANGES_v7 item 11)
def surrogate_fp(Hcal):
    """Cheap checksum of the calibration surrogate: a fixed small slice (first 4 items x 2 contexts x 16 dims), scaled by its max |value| and
    rounded. Stored as the slice itself (compared with a tolerance, because float32 matmuls may differ in the last bits with the BLAS thread
    count) plus an informational sha1 of the rounded slice."""
    sl = np.asarray(Hcal[:4, :2, :16], dtype=np.float64).ravel()
    sl = sl / (np.abs(sl).max() or 1.0)
    sl = np.round(sl, 4)
    return dict(slice=[float(x) for x in sl], sha1=hashlib.sha1(sl.astype("<f8").tobytes()).hexdigest()[:16])


def fp_match(stored, expected):
    """True iff every key of `expected` is present in `stored` with an equal value (surrogate: slice allclose, rtol/atol 2e-3; compared only if both
    sides carry it). A missing / legacy fingerprint never matches."""
    if not isinstance(stored, dict):
        return False
    exp = json.loads(json.dumps(jsonable(expected)))
    for k, v in exp.items():
        if k == "surrogate":
            if "surrogate" in stored and v is not None and stored["surrogate"] is not None:
                if not np.allclose(stored["surrogate"]["slice"], v["slice"], rtol=2e-3, atol=2e-3):
                    return False
            continue
        if k not in stored or stored[k] != v:
            return False
    return True


def fp_diff(stored, expected):
    exp = json.loads(json.dumps(jsonable(expected)))
    if not isinstance(stored, dict):
        return "no fingerprint stored (legacy cache)"
    return "; ".join(f"{k}: stored {stored.get(k)!r} vs now {v!r}" for k, v in exp.items() if k != "surrogate" and stored.get(k) != v) or "surrogate checksum differs"


def check_row_fp(r, fp, path):
    if not fp_match(r.get("fp"), fp):
        raise SystemExit(f"ABORT: cache {path} holds a row that does not match this run ({fp_diff(r.get('fp'), fp)}). "
                         f"Use --redo (clears this cell's calib5_/power5_/placepow5_ caches) or a new --out.")


def resolve_ctx_subset(spec, root, n_ctx):
    """PREREG 1.4 sensitivity 3 (strata): --ctx-subset 'P04,U07,H03' (carrier / context ids) or '0,1,2' (slot indices of the extraction root), mixed allowed.
    Ids are read from <root>/context_ids.json (column = slot; each entry is '<id>:<n>', e.g. 'P04:17'; the id must be the same in every row of a
    column, else abort). Returns (slots ascending, labels 'slot:id'). Needs >= 2 distinct slots (the context bootstrap needs >= 2 contexts)."""
    ids = None
    cp = os.path.join(root, "context_ids.json")
    if os.path.exists(cp):
        cid = json.load(open(cp))["context_ids"]
        cols = [{str(row[s]).split(":")[0] for row in cid} for s in range(n_ctx)]
        if all(len(c) == 1 for c in cols):
            ids = [next(iter(c)) for c in cols]
        else:
            log("--ctx-subset: context_ids.json has no single id per slot column; only slot indices can be used")
    slots = set()
    for tok in [t.strip() for t in str(spec).split(",") if t.strip()]:
        if tok.isdigit():
            s_ = int(tok)
            if not 0 <= s_ < n_ctx:
                raise SystemExit(f"ABORT: --ctx-subset slot {s_} out of range (root has {n_ctx} slots)")
        else:
            if ids is None:
                raise SystemExit(f"ABORT: --ctx-subset id {tok!r} given but {cp} is missing or has no single id per slot column; use slot indices")
            if tok not in ids:
                raise SystemExit(f"ABORT: --ctx-subset id {tok!r} not in this root's context ids {ids}")
            s_ = ids.index(tok)
        slots.add(s_)
    slots = sorted(slots)
    if len(slots) < 2:
        raise SystemExit(f"ABORT: --ctx-subset needs at least 2 distinct context slots (got {slots}); the context bootstrap and the cross-validated distance need >= 2")
    return slots, [f"{s_}:{ids[s_]}" if ids else str(s_) for s_ in slots]


def cell_fp(a, meta, readout, band, layers=None):
    """Settings that determine a cell's content; stored with the cell and compared before an existing cell is reused."""
    d = dict(model_id=meta.get("model_id"), readout=readout, band=band, B=a.B, seed=a.seed)
    if readout != "R3":
        d.update(layers=list(layers if layers is not None else meta["bands"][band]), K=(a.K_R1 if (readout == "R1" and a.K_R1) else a.K),
                 power_K=a.power_K, power_B=a.power_B, power_refs=a.power_refs, max_cal_dim=a.max_cal_dim,
                 std_dims=bool(a.std_dims), boot_strata=a.boot_strata)
        if getattr(a, "ctx_labels", None) is not None:        # PREREG 1.4 sensitivity 3 (strata): key present only for subset runs (default fingerprints unchanged)
            d["ctx_subset"] = list(a.ctx_labels)
    return d


def clear_cell_caches(outdir, readout, band):
    n = 0
    for pre in ("calib5", "power5", "placepow5"):
        pth = os.path.join(outdir, f"{pre}_{readout}_{band}.jsonl")
        if os.path.exists(pth):
            os.remove(pth); n += 1
    return n


PREREG_VALUES = dict(K=50, B=24, power_B=24, power_K=50, max_cal_dim=2048, power_refs="0.5,0.75,0.9")


def prereg_conformant(a):
    """True iff the run uses the pre-registered settings (K 50, B 24, power K 50, power B 24, max_cal_dim 2048, power refs 0.5,0.75,0.9, one K for all cells)."""
    return bool(a.K == 50 and a.B == 24 and a.power_B == 24 and a.power_K == 50 and a.max_cal_dim == 2048 and not a.K_R1
                and [float(x) for x in a.power_refs.split(",")] == [0.5, 0.75, 0.9])


def calibrate_resumable(Hcal, nums, K, jl_path, seed=0, labels=None, log_every=5, fp=None):
    """Noise fit + K null datasets per kind of h1rule.KINDS_V5 (independent noise draws; 'own' = the band surrogate's own item-power profile).
    Resume: per-null rows in a jsonl; a kind with fewer than K rows is re-run (its k-th draw does not depend on K, so rows already written are
    identical and only the missing ones are appended). fp (v7): fingerprint written on every row and checked on every row read (mismatch -> SystemExit).
    Returns fit, {label: [dict(a_raw, a_fe, b, c)] * K}."""
    fit = nc.fit_noise(Hcal, seed=seed)
    cv = CVDist(Hcal, dtype=np.float32)
    labels = list(labels or h1rule.KINDS_V5)
    rows = {l: {} for l in labels}
    if os.path.exists(jl_path):
        for line in open(jl_path):
            r = json.loads(line)
            if fp is not None:
                check_row_fp(r, fp, jl_path)
            if r["label"] in rows and r["k"] < K:
                rows[r["label"]][r["k"]] = _nan(r["stats"])
    t0 = time.time(); cnt = 0
    with open(jl_path, "a") as f:
        for li, lab in enumerate(labels):
            if len(rows[lab]) >= K:
                continue
            _, out = h1rule.calibrate_v5(Hcal, nums, K, seed=seed * 1000003 + li * 10007, labels=[lab], fit=fit, cv=cv)
            for k, s in enumerate(out[lab]):
                if k in rows[lab]:
                    continue
                rows[lab][k] = s
                f.write(json.dumps(dict(label=lab, k=k, stats=jsonable(s), fp=jsonable(fp))) + "\n"); f.flush()
            cnt += 1
            if cnt % log_every == 0:
                log(f"  calibration {cnt} kinds (K={K}), {time.time() - t0:.0f}s")
    return fit, {l: [rows[l][k] for k in range(K)] for l in labels}


def power_rows_resumable(fit, nums, thr, s_ref, K, B, jl_path, seed=0, fp=None):
    """h1rule.power_v5 replicates (reference log code with identity share s_ref at the fitted noise and power; statistic a_fe with context-only
    bootstrap CI), one replicate per call so that the jsonl can be resumed."""
    rows = {}
    if os.path.exists(jl_path):
        for line in open(jl_path):
            r = json.loads(line)
            if fp is not None:
                check_row_fp(r, fp, jl_path)
            if r["s_ref"] == s_ref and r["k"] < K and r.get("B") == B:
                rows[r["k"]] = _nan(r)
    with open(jl_path, "a") as f:
        for k in range(K):
            if k in rows:
                continue
            r = h1rule.power_v5(fit, nums, thr, s_ref=s_ref, K=1, B=B, seed=seed * 1000 + k)[0]
            r = dict(s_ref=s_ref, k=k, B=B, fp=jsonable(fp), **r)
            rows[k] = r; f.write(json.dumps(jsonable(r)) + "\n"); f.flush()
    return [rows[k] for k in range(K)]


PLACE_REF_KIND = "digits"      # PREREG 1.4 decision 1 (v6): random digits at identity share S_REF (validation: run_v6_placepow.py ... digits 0.5 50)
PLACE_SEED_OFFSET = 17         # run_v6_placepow.py used seed = (dataset seed) + 17 for power_one


def place_power_rows(fit, nums, K, B, jl_path, seed=0, fp=None):
    """Place power rule (v6/v7): K replicates of the reference PLACE code (h1rule.power_one with ref_kind='digits', identity share S_REF) at the fitted
    noise; one replicate per call, resumable jsonl, fingerprinted rows. Stores b, c and their context-bootstrap CI lower bounds (B draws)."""
    rows = {}
    if os.path.exists(jl_path):
        for line in open(jl_path):
            r = json.loads(line)
            if fp is not None:
                check_row_fp(r, fp, jl_path)
            if r["k"] < K and r.get("B") == B:
                rows[r["k"]] = _nan(r)
    with open(jl_path, "a") as f:
        for k in range(K):
            if k in rows:
                continue
            r = h1rule.power_one(fit, nums, S_REF, B, seed + PLACE_SEED_OFFSET, k, "fe", ref_kind=PLACE_REF_KIND)
            r = dict(k=k, B=B, fp=jsonable(fp), **r)
            rows[k] = r; f.write(json.dumps(jsonable(r)) + "\n"); f.flush()
    return [rows[k] for k in range(K)]


def place_power_summary(rows, thr, min_power=0.8):
    """Power of the reference place code under the b AND c rule, matching run_v6_placepow.py / analyse_v6_placepow.py exactly: detected iff
    b > tau_b AND CI_lo(b) > 0 AND c > tau_c AND CI_lo(c) > 0. The sign-flip condition on c is NOT part of the place power (PREREG 1.4 decision 1:
    'The power simulations do not include the sign-flip condition'; the validation did not apply it); no effect floor."""
    b = np.array([r["b"] for r in rows], float); c = np.array([r["c"] for r in rows], float)
    blo = np.array([r["b_lo"] for r in rows], float); clo = np.array([r["c_lo"] for r in rows], float)
    det = (b > thr["tau_b"]) & (blo > 0) & (c > thr["tau_c"]) & (clo > 0)
    pw = float(det.mean())
    return dict(ref_kind=PLACE_REF_KIND, s_ref=S_REF, K=len(rows), power=pw, identifiable=bool(pw >= min_power),
                b_median=float(np.nanmedian(b)), c_median=float(np.nanmedian(c)),
                detection="b>tau_b & CI_lo(b)>0 & c>tau_c & CI_lo(c)>0 (no sign-flip, no floor; as validated)")


FLAG_NAMES = {"negligible": "negligible compressive component", "round-number distinctness": "round-number distinctness only"}


def power_label_v5(v, place, ps, s_ref, min_power=0.8):
    """Verdict wording under the power rule. A positive compressive test stays positive. Otherwise 'linear-or-nothing' only when the reference
    code (log, identity share s_ref) would have been detected by the full a-rule (threshold AND CI > 0 AND floor; tau_a_place when place is
    positive) with probability >= min_power; else 'not identifiable'. ps = h1rule.power_summary for the relevant threshold (or None if power is off)."""
    if v in ("compressive", "mixture"):
        return NAMES[v]
    pw = None if ps is None else ps["power_floor"]
    ok = ps is None or ps["identifiable"]
    if v == "neither":
        return (f"linear-or-nothing (no compressive component detected; power {pw:.2f} >= {min_power} for log identity share <= {s_ref})" if ok and pw is not None
                else "linear-or-nothing (power rule off)" if ps is None
                else f"not identifiable at s_ref={s_ref} (power {pw:.2f})")
    if ok:
        return "place-or-format"
    return f"place-or-format (compressive component not identifiable here; power {pw:.2f} at s_ref={s_ref} with tau_a_place)"


INFLATED_SUFFIX = " (power at s_ref below 0.8: effect size likely inflated)"


def place_label_part(place, place_power, min_power=0.8):
    """' | place not identifiable (power X)' when the place verdict is negative and the reference place code would have been detected with power < 0.8."""
    if place or place_power is None or place_power["power"] >= min_power:
        return ""
    return f" | place not identifiable (power {place_power['power']:.2f})"


def verdict_block(st, ci, thr, power, p_flip=None, place_power=None):
    """v5 verdict (the ONLY source of the verdict). Statistics: a_fe, b, c; thresholds from the extended nulls; context-only bootstrap CIs; effect
    floor FLOOR * a_ref (a_ref from the power simulations at the primary s_ref); power rule. Also stores the pre-v5 rule's verdict as DESCRIPTIVE."""
    pt = dict(a_raw=st["a_pair"], a_fe=st["a_fe"], b=st["b"], c=st["c"])
    cc = ci["ctx"]
    cic = dict(a_raw=cc["a"], a_fe=cc["a_fe"], b=cc["b"], c=cc["c"])
    prim = power.get(str(S_REF)) if power else None
    a_ref = prim["free"]["a_ref"] if prim else 0.0          # no power sims: floor disabled (recorded)
    v, flags, place = h1rule.verdict_v5(pt, cic, thr, a_ref, floor=FLOOR, p_flip=p_flip)   # v6: c also needs sign-flip p < 0.01 when p_flip is given
    ps = (prim["place"] if place else prim["free"]) if prim else None
    label = power_label_v5(v, place, ps, S_REF)
    if v in ("compressive", "mixture") and ps is not None and not ps["identifiable"]:
        label += INFLATED_SUFFIX                              # v7 item 12: verdict stays positive; label flags the possibly inflated effect
    label += place_label_part(place, place_power)             # v7 item 9: place power rule
    ta = thr["tau_a_place"] if place else thr["tau_a"]
    ctx = dict(verdict=label, raw=v, flags=flags, flag_names=[FLAG_NAMES.get(f, f) for f in flags], place=place,
               a_fe=pt["a_fe"], a_fe_ci=cc["a_fe"], tau_a_used=ta, tau_a_key="tau_a_place" if place else "tau_a",
               a_ref=a_ref, floor=FLOOR, floor_applied=bool(prim), a_over_a_ref=(pt["a_fe"] / a_ref if a_ref else None),
               b=pt["b"], b_ci=cc["b"], tau_b=thr["tau_b"], b_pos=bool(pt["b"] > thr["tau_b"] and cc["b"][0] > 0),
               c=pt["c"], c_ci=cc["c"], tau_c=thr["tau_c"], c_pos=bool(pt["c"] > thr["tau_c"] and cc["c"][0] > 0 and (p_flip is None or p_flip < 0.01)), c_p_flip=p_flip,
               power_at_s_ref=(ps["power_floor"] if ps else None), identifiable=(ps["identifiable"] if ps else None),
               place_power=(place_power["power"] if place_power else None), place_identifiable=(place_power["identifiable"] if place_power else None),
               n_round=ci.get("n_round"))
    old = h1rule.verdict_old(pt, dict(a_raw=cc["a"], b=cc["b"]), thr)
    return dict(rule=RULE, ctx=ctx, primary_s_ref=S_REF, power=power, place_power=place_power,
                descriptive_old_rule=dict(label="DESCRIPTIVE ONLY: pre-v5 rule (raw a_pair vs tau_a_old, b vs tau_b_old); not used for the verdict",
                                          verdict_raw=old, name=({"compressive": "log magnitude", "mixture": "log + place mixture"}.get(old, NAMES.get(old))),
                                          a_pair=pt["a_raw"], tau_a_old=thr["tau_a_old"], b=pt["b"], tau_b_old=thr["tau_b_old"]))


def descriptive_v5(nums, st, ci, Dl_norm, scales):
    """v5 descriptive tables: raw a next to a_fe, c next to b, and per-layer a_fe / b / c (+ raw a) from the per-layer normalised D. Statistics only."""
    out = dict(raw_vs_fe=dict(a_raw=st["a_pair"], a_fe=st["a_fe"], note="a_raw = pre-v5 statistic (amplitude-sensitive); a_fe = item+stratum fixed effects"),
               b_vs_c=dict(b=st["b"], c=st["c"], note="b = pre-v5 carry contrast (reads round-number distinctness as place); c = round-matched contrast"),
               ci_ctx=dict(a_raw=ci["ctx"]["a"], a_fe=ci["ctx"]["a_fe"], b=ci["ctx"]["b"], c=ci["ctx"]["c"]),
               layer_scale_mean_d2=dict(zip(map(str, Dl_norm), map(float, scales))))
    out["per_layer"] = {str(l): {k: float(v) for k, v in h1rule.stats_from_D(D.astype(np.float64), nums, modes=("raw", "fe")).items()} for l, D in Dl_norm.items()}
    return out


def descriptive(D, nums, Hcal):
    """Section 1.5 descriptive measures. NOT decision rules."""
    out = {"label": "DESCRIPTIVE ONLY (PREREG 1.5): no confirmatory claim"}
    t = time.time()
    try:
        r = decompose(D, nums, nonparam=True)
        out["decomp_seven"] = {k: r[k] for k in ("mag_gain", "mag_gain_any", "mag_gain_tot", "share_floor", "share_mag", "share_digit", "share_floor_np", "r2", "gamma", "dr2_log_vs_lin") if k in r}
        out["decomp_seven"]["small_over_far"] = r["np"]["small_over_far"]; out["decomp_seven"]["floor_np_upper_bound"] = r["np"]["floor_np"]
        r2 = decompose(D, nums, nonparam=False, nuisance="place")
        out["decomp_place_nuisance"] = {k: r2[k] for k in ("mag_gain", "mag_gain_any", "mag_gain_tot")}
    except Exception as e:   # descriptive must never kill the run
        out["decomp_error"] = repr(e)
    out["decomp_s"] = round(time.time() - t, 1)
    if Hcal is not None:
        t = time.time()
        try:
            p = probe_cv(Hcal, nums, n_folds=10)
            out["probe_heldout_items"] = {k: dict(r2=v["r2"], spearman=v["spearman"], shape_best=v["shape_best"]) for k, v in p.items()}
        except Exception as e:
            out["probe_error"] = repr(e)
        out["probe_s"] = round(time.time() - t, 1)
    return out


def power_block(fit, nums, thr, a, outdir, readout, band, fp=None):
    """Power simulations per s_ref (first = primary, 0.5 by PREREG; others descriptive). For each: h1rule.power_summary with tau_a ('free', no
    place structure) and tau_a_place ('place', used when b AND c are positive), floor FLOOR."""
    power = {}
    for s_ref in [float(x) for x in a.power_refs.split(",")]:
        rows = power_rows_resumable(fit, nums, thr, s_ref, a.power_K, a.power_B, os.path.join(outdir, f"power5_{readout}_{band}.jsonl"), seed=a.seed, fp=fp)
        power[str(s_ref)] = dict(s_ref=s_ref, K=len(rows), B=a.power_B, floor=FLOOR,
                                 free=h1rule.power_summary(rows, thr, floor=FLOOR, key="tau_a"),
                                 place=h1rule.power_summary(rows, thr, floor=FLOOR, key="tau_a_place"))
    return power


def _strata(a):
    p = getattr(a, "boot_strata", None)
    st = json.load(open(p)) if p else None
    sub = getattr(a, "ctx_slots", None)
    if st is not None and sub is not None:                 # PREREG 1.4 sensitivity 3 (strata): --boot-strata labels are per root slot
        st = [st[s_] for s_ in sub]
    return st


def analyse_hidden(root, meta, carrier, nums, readout, band, a, outdir, timing):
    layers = meta["bands"][band]
    if not layers:
        return dict(skipped="no sampled layers in band")
    t0 = time.time()
    sub = getattr(a, "ctx_slots", None)                      # PREREG 1.4 sensitivity 3 (strata): context subset (None = default, all slots)
    if sub is not None:
        meta = dict(meta, n_ctx=len(sub))                    # c = subset size everywhere downstream (bootstrap, distances, surrogate, calibration, power)
    ms, ws = draw_boot(meta["n_ctx"], meta["n_items"], a.B, seed=101, strata=_strata(a))
    D, Dm, Dl, Hcal, kcal, Dl_norm, scales, state_msq = band_distances(root, meta, readout, layers, carrier, ms, a.max_cal_dim, std_dims=getattr(a, 'std_dims', False),
                                                                      ctx_idx=sub)
    warns = []
    if sub is not None:                                      # small-c diagnostics (recorded, nothing changed)
        if len({tuple(m) for m in ms}) == 1:
            warns.append(f"c={len(sub)}: all B={len(ms)} context-bootstrap draws are identical (the only multinomial draw with >= 2 distinct contexts at c=2 is (1,1)); bootstrap CIs are degenerate (zero width) - interpret thresholds/power, not CIs")
        elif len(sub) < 5:
            warns.append(f"c={len(sub)} < 5: context bootstrap has very few distinct draws ({len({tuple(m) for m in ms})} of B={len(ms)}); CIs are coarse")
        for w_ in warns:
            log("WARNING:", w_)
    timing["distances_s"] = round(time.time() - t0, 1)
    st, ci = stats_and_cis(D, lambda b: Dm[b].astype(np.float64), ms, ws, nums)
    timing["stats_boot_s"] = round(time.time() - t0 - timing["distances_s"], 1)
    K = a.K_R1 if (readout == "R1" and a.K_R1) else a.K
    log(f"{readout}/{band}: a_fe={st['a_fe']:.4f} c={st['c']:.4f} b={st['b']:.4f} (raw a_pair={st['a_pair']:.4f}); calibrating (K={K}/kind x {len(h1rule.KINDS_V5)} kinds, surrogate d={Hcal.shape[2]})")
    t1 = time.time()
    jl = os.path.join(outdir, f"calib5_{readout}_{band}.jsonl")
    fpb = dict(cell_fp(a, meta, readout, band, layers), surrogate=surrogate_fp(Hcal), surrogate_dim=int(Hcal.shape[2]))
    fit, nulls = calibrate_resumable(Hcal, nums, K, jl, seed=a.seed, fp=dict(fpb, K=K))
    thr_z3 = h1rule.thresholds_v5(nulls, "fe", "z3"); thr_max = h1rule.thresholds_v5(nulls, "fe", "max")
    timing["calibration_s"] = round(time.time() - t1, 1)
    power, place_power = {}, None
    if a.power_K:
        t2 = time.time()
        fpp = dict(fpb, K=a.power_K)
        power = power_block(fit, nums, thr_z3, a, outdir, readout, band, fp=fpp)
        prow = place_power_rows(fit, nums, a.power_K, a.power_B, os.path.join(outdir, f"placepow5_{readout}_{band}.jsonl"), seed=a.seed, fp=fpp)
        place_power = place_power_summary(prow, thr_z3)
        timing["power_s"] = round(time.time() - t2, 1)
    dl, _ = ampctl.eps_c_diffs(D, nums)
    p_flip = ampctl.signflip_p(dl, 4000, seed=7)          # v6 (VALIDATION_v6 sec. 4): sign-flip test of the round-matched contrast c
    vb = verdict_block(st, ci, thr_z3, power, p_flip, place_power)
    desc = descriptive(D, nums, Hcal) if not a.no_descriptive else {"label": "DESCRIPTIVE ONLY (PREREG 1.5): no confirmatory claim", "skipped": "--no-descriptive"}
    desc.update(descriptive_v5(nums, st, ci, Dl_norm, scales))
    if a.save_dists:
        np.savez_compressed(os.path.join(outdir, f"D_{readout}_{band}.npz"), D=D.astype(np.float32), layers=np.array(layers), scales=scales,
                            **{f"D_L{l}": v for l, v in Dl.items()}, **{f"Dnorm_L{l}": v for l, v in Dl_norm.items()})
    return dict(readout=readout, band=band, rule=RULE, layers=layers, layer_scales=dict(zip(map(str, layers), map(float, scales))), layer_state_msq=dict(zip(map(str, layers), map(float, state_msq))),
                surrogate_dim=int(Hcal.shape[2]), K=K, B=a.B, fingerprint=jsonable(cell_fp(a, meta, readout, band, layers)),
                stats={k: v for k, v in st.items()}, ci=ci, thresholds_z3=thr_z3, thresholds_max=thr_max, verdict=vb,
                noise_fit=dict(r=fit.meta["r"], bulk=fit.meta["bulk"], power=fit.power, het_sd_log=fit.meta["het_sd_log"],
                               gamma_offdiag_rms=fit.meta["gamma_offdiag_rms"]),
                null_summary={l: dict(a_raw_mean=float(np.mean([r["a_raw"] for r in v])), a_fe_mean=float(np.mean([r["a_fe"] for r in v])),
                                      b_mean=float(np.mean([r["b"] for r in v])), c_mean=float(np.mean([r["c"] for r in v])), n=len(v)) for l, v in nulls.items()},
                descriptive=desc, timing=timing, **(dict(warnings=warns) if warns else {}))


def r3_format_removed(logp, mask):
    """Drop digit-initial and ',' continuation tokens (mask over the K stored vocabulary columns; the last 'other' column is kept) and renormalise
    each row (Fable minor 2). Returns float32 (N, C3, K_kept + 1)."""
    keep = np.concatenate([~np.asarray(mask, bool), [True]])
    sub = np.asarray(logp)[..., keep].astype(np.float64)
    m = sub.max(-1, keepdims=True)
    sub = sub - (m + np.log(np.exp(sub - m).sum(-1, keepdims=True)))
    return sub.astype(np.float32)


def analyse_r3(root, meta, nums, a, timing):
    """R3 is DESCRIPTIVE (PREREG 1.4): no threshold, no noise model; CIs only. Also reports the completion-format mass (digit-initial and ','
    continuations) per item and SKL with those continuations removed and renormalised (if R3_format_mask.npy exists)."""
    t0 = time.time()
    logp = np.load(os.path.join(root, "R3_logp.npy"), mmap_mode="r")
    od = OutputDist(np.array(logp), "skl_cross")
    ms, ws = draw_boot(od.n_ctx, od.n, a.B, seed=303)       # R3: plain bootstrap (its slots are the R3 templates, not the R1/R2 slots)
    D0 = od.D()
    st, ci = stats_and_cis(D0, lambda b: od.D(ms[b]), ms, ws, nums)
    om = float(np.load(os.path.join(root, "R3_other_mass.npy")).mean())
    timing["total_s"] = round(time.time() - t0, 1)
    pos = {k: dict(a_ci_lo_gt0=bool(ci[k]["a"][0] > 0), b_ci_lo_gt0=bool(ci[k]["b"][0] > 0)) for k in ("ctx", "ctx_item")}
    out = dict(readout="R3", band="output", stats=st, ci=ci, ci_only_positive=pos, mean_other_bucket_mass=om,
               note="DESCRIPTIVE (PREREG 1.4): R3 has no threshold and no noise model; CIs only (lower bound > 0 is not a verdict). Not part of the validated 4-way rule.",
               timing=timing)
    fm = os.path.join(root, "R3_format_mask.npy")
    if os.path.exists(fm):
        mask = np.load(fm)
        lp = np.array(logp)
        fmass = np.exp(lp[..., :-1][..., mask].astype(np.float64)).sum(-1)            # (N, C3) mass on digit-initial / ',' continuations
        od2 = OutputDist(r3_format_removed(lp, mask), "skl_cross")
        D2 = od2.D()
        st2, ci2 = stats_and_cis(D2, lambda b: od2.D(ms[b]), ms, ws, nums)
        out["format_removed"] = dict(n_format_tokens=int(mask.sum()), stats=st2, ci=ci2,
                                     format_mass_per_item=[float(x) for x in fmass.mean(1)], format_mass_mean=float(fmass.mean()),
                                     format_mass_sd_over_items=float(fmass.mean(1).std()),
                                     format_mass_corr_with_ln_n=float(np.corrcoef(fmass.mean(1), np.log(np.asarray(nums, float)))[0, 1]),
                                     note="SKL after removing digit-initial and ',' continuation tokens and renormalising; report beside the unremoved statistics")
    else:
        out["format_removed"] = dict(skipped="no R3_format_mask.npy in this extraction")
    return out


def analyse_model(a):
    conformant = prereg_conformant(a)
    if not conformant and not a.dev:
        raise SystemExit(f"ABORT: settings differ from the pre-registered values (K 50, B 24, power-B 24, power-K 50, max-cal-dim 2048, power-refs 0.5,0.75,0.9, no --K-R1): "
                         f"K={a.K} B={a.B} power-B={a.power_B} power-K={a.power_K} max-cal-dim={a.max_cal_dim} power-refs={a.power_refs} K-R1={a.K_R1}. Pass --dev for a non-confirmatory run.")
    root = a.root
    meta = s1io.load_meta(root)
    prog = json.load(open(os.path.join(root, "progress.json")))
    if not prog.get("complete"):
        log("WARNING: extraction not complete")
    nums = np.load(os.path.join(root, "items.npy"))
    carrier = np.load(os.path.join(root, "carrier_ids.npy"))
    a.ctx_slots = a.ctx_labels = None
    if a.ctx_subset:                                         # PREREG 1.4 sensitivity 3 (strata): restrict to a subset of this root's context slots
        a.ctx_slots, a.ctx_labels = resolve_ctx_subset(a.ctx_subset, root, meta["n_ctx"])
        carrier = carrier[:, a.ctx_slots]
        log(f"--ctx-subset: using {len(a.ctx_slots)} of {meta['n_ctx']} context slots: {a.ctx_labels}; R3 is skipped (its slots are the R3 templates, not the R1/R2 slots)")
    os.makedirs(a.out, exist_ok=True)
    res_path = os.path.join(a.out, "results.json")
    res = json.load(open(res_path)) if os.path.exists(res_path) else {}
    res["model"] = dict(model_id=meta.get("model_id"), model_sha=meta.get("model_sha"), tokenizer_sha=meta.get("tokenizer_sha"),
                        layers=meta["layers"], bands=meta["bands"], n_items=meta["n_items"], n_ctx=meta["n_ctx"], d=meta["d"], format_version=meta["format_version"])
    res.setdefault("cells", {})
    res["meta"] = dict(rule=RULE, K=a.K, K_R1=a.K_R1, K_effective=dict(R1=(a.K_R1 or a.K), R2=a.K), n_null_kinds=len(h1rule.KINDS_V5), null_kinds=list(h1rule.KINDS_V5),
                       B=a.B, power_K=a.power_K, power_B=a.power_B, power_refs=a.power_refs, floor=FLOOR, primary_s_ref=S_REF, seed=a.seed,
                       max_cal_dim=a.max_cal_dim, threshold_rule="z3 (mean + 3 sd over the pooled null family); 'max' also stored",
                       prereg_conformant=conformant, dev=bool(a.dev), place_power=dict(ref_kind=PLACE_REF_KIND, s_ref=S_REF, K=a.power_K, B=a.power_B),
                       note="K = null datasets per kind per cell; the pre-registered value is 50 (nested prefixes validated at K=2..50, VALIDATION_v6)")
    res["meta"]["std_dims"] = bool(a.std_dims)
    res["meta"]["boot_strata"] = a.boot_strata
    if a.ctx_slots is not None:                              # PREREG 1.4 sensitivity 3 (strata): recorded; refused by the H1 gate (never gate-eligible)
        res["meta"]["ctx_subset"] = dict(spec=a.ctx_subset, slots=a.ctx_slots, labels=a.ctx_labels, n_ctx_root=meta["n_ctx"])
        res["meta"]["gate_eligible"] = False
    if res.get("cells") and res.get("_ctx_subset_used") != (a.ctx_labels):
        raise SystemExit("ABORT: this --out holds results with a different --ctx-subset setting; use a separate --out directory")
    if a.ctx_labels is not None:
        res["_ctx_subset_used"] = list(a.ctx_labels)
    if res.get("cells") and res.get("_std_dims_used") not in (None, bool(a.std_dims)):
        raise SystemExit("ABORT: this --out holds results with a different --std-dims setting; use a separate --out directory")
    res["_std_dims_used"] = bool(a.std_dims)
    for readout in a.readouts.split(","):
        bands = ["output"] if readout == "R3" else a.bands.split(",")
        for band in bands:
            key = f"{readout}/{band}"
            if key in res["cells"] and res["cells"][key].get("rule") == RULE and not a.redo:
                want = cell_fp(a, meta, readout, band)
                if not fp_match(res["cells"][key].get("fingerprint"), want):
                    raise SystemExit(f"ABORT: existing cell {key} in {res_path} was made with different settings ({fp_diff(res['cells'][key].get('fingerprint'), want)}). "
                                     f"Use --redo or a new --out.")
                continue
            timing = {}
            if a.redo:
                n_del = clear_cell_caches(a.out, readout, band)
                if n_del:
                    log(f"--redo: removed {n_del} cache file(s) of {key}")
            if readout == "R3":
                if a.ctx_slots is not None:
                    continue                                 # PREREG 1.4 sensitivity 3 (strata): R3 has no root slots; not computed for a subset
                if not os.path.exists(os.path.join(root, "R3_logp.npy")):
                    continue
                res["cells"][key] = analyse_r3(root, meta, nums, a, timing)
            else:
                res["cells"][key] = analyse_hidden(root, meta, carrier, nums, readout, band, a, a.out, timing)
            res["cells"][key]["fingerprint"] = jsonable(cell_fp(a, meta, readout, band))
            json.dump(jsonable(res), open(res_path, "w"), indent=1)          # incremental
            log("done", key)
    res["h1_gate_inputs"] = {k: v["verdict"]["ctx"]["verdict"] for k, v in res["cells"].items() if k.startswith("R2/") and "verdict" in v}
    json.dump(jsonable(res), open(res_path, "w"), indent=1)
    write_report(res, os.path.join(a.out, "report.md"))
    return res


def compare_std(path_default, path_std):
    """Scale-dominant-dimension sensitivity (PREREG 1.4): cell-by-cell verdicts of the default run and the --std-dims run (same extraction).
    A cell whose verdict (the label before ' (') differs is reported as 'representation-scale dependent'. Returns a list of rows and prints them."""
    A, S = (json.load(open(p)) for p in (path_default, path_std))
    rows = []
    for k in sorted(A["cells"]):
        va = A["cells"][k].get("verdict", {}).get("ctx", {}).get("verdict")
        vs = S["cells"].get(k, {}).get("verdict", {}).get("ctx", {}).get("verdict")
        if va is None or vs is None:
            continue
        same = va.split(" (")[0] == vs.split(" (")[0]
        rows.append(dict(cell=k, default=va, std_dims=vs, status="same" if same else "representation-scale dependent"))
    for r in rows:
        print(f"{r['cell']:12s} default: {r['default']:45s} std-dims: {r['std_dims']:45s} {r['status']}")
    return rows


# ------------------------------------------------------------------ H1 gate and report
def _gate_cell(c):
    """One R2 cell -> dict(verdict, raw, identifiable, fires). identifiable = power rule on AND power at s_ref 0.5 >= 0.8 (tau_a or tau_a_place per the
    cell). fires = raw 'neither' (linear-or-nothing) AND identifiable. Missing cell -> verdict None, not identifiable, does not fire."""
    if not c or "verdict" not in c:
        return dict(verdict=None, raw=None, identifiable=False, power=None, fires=False)
    x = c["verdict"]["ctx"]
    pw = x.get("power_at_s_ref")
    ident = bool(pw is not None and pw >= 0.8 and x.get("identifiable"))
    raw = x.get("raw")
    return dict(verdict=x["verdict"], raw=raw, identifiable=ident, power=pw, fires=bool(raw == "neither" and not x.get("place") and ident),
                place_like=bool(raw == "place" or str(x["verdict"]).startswith("place-or-format")))


def _check_gate_fingerprints(r):
    """Reject results whose R2 cells (the ones the gate uses) were not produced with the pre-registered settings (PREREG_VALUES, via the cell
    fingerprint) or used a non-preregistered analysis variant (--std-dims, --boot-strata; also checked in meta)."""
    mid = r["model"]["model_id"]
    meta = r.get("meta") or {}
    if meta.get("std_dims") or meta.get("boot_strata") or meta.get("ctx_subset") or meta.get("gate_eligible") is False:
        raise ValueError(f"h1_gate: results for {mid} used a non-preregistered analysis variant (meta std_dims={meta.get('std_dims')!r}, boot_strata={meta.get('boot_strata')!r}, "
                         f"ctx_subset={meta.get('ctx_subset')!r}, gate_eligible={meta.get('gate_eligible')!r})")      # PREREG 1.4 sensitivity 3 (strata): subset runs never feed the gate
    for b in ("early", "late"):
        c = (r.get("cells") or {}).get(f"R2/{b}")
        if not c:
            continue                                        # missing cell: handled by the gate (does not fire)
        if 0 in (c.get("layers") or []):
            raise ValueError(f"h1_gate: R2/{b} of {mid} includes layer 0, which is not identifiable at R2 (PREREG A13)")
        fp = c.get("fingerprint")
        if not fp:
            raise ValueError(f"h1_gate: R2/{b} of {mid} has no fingerprint (legacy cell); cannot verify pre-registered settings")
        bad = [k for k in ("K", "B", "power_B", "power_K", "max_cal_dim") if fp.get(k) != PREREG_VALUES[k]]
        try:
            if [float(x) for x in str(fp.get("power_refs")).split(",")] != [float(x) for x in PREREG_VALUES["power_refs"].split(",")]:
                bad.append("power_refs")
        except ValueError:
            bad.append("power_refs")
        if fp.get("std_dims"):
            bad.append("std_dims")
        if fp.get("boot_strata"):
            bad.append("boot_strata")
        if fp.get("ctx_subset"):
            bad.append("ctx_subset")                        # PREREG 1.4 sensitivity 3 (strata)
        if bad:
            raise ValueError(f"h1_gate: R2/{b} of {mid} was not produced with pre-registered settings (non-preregistered: {', '.join(bad)}; fingerprint {fp})")


def h1_gate(results):
    """PREREG 1.4 (v7 reading, PREREG_CHANGES_v7 item 8): Studies 2-3 are redesigned iff, for BOTH models and BOTH bands, the R2 cell reads
    'linear-or-nothing' WITH the power rule on and power >= 0.8 (identifiable). A place-or-format cell (with or without the 'not identifiable' suffix),
    any 'not identifiable' cell, any 'power rule off' cell and any missing cell means the gate does not fire. The gate refuses results that are not
    pre-registration conformant and two results files of the same model. State: 'redesign triggered' | 'not triggered' | 'uninformative (n identifiable
    R2 cells < 4)' | 'provisional (one model only)'. Primary CI = context-only."""
    ids = [r["model"]["model_id"] for r in results]
    if len(set(ids)) < len(ids):
        raise ValueError(f"h1_gate: the results files are for the same model ({ids}); the gate needs two different models")
    for r in results:
        _check_gate_fingerprints(r)
        if not (r.get("meta") or {}).get("prereg_conformant"):
            raise ValueError(f"h1_gate: results for {r['model']['model_id']} are not pre-registration conformant (meta.prereg_conformant is not true); "
                             "a --dev or legacy run cannot feed the gate")
    per, notes = [], []
    for r in results:
        cells = {b: _gate_cell(r["cells"].get(f"R2/{b}")) for b in ("early", "late")}
        for b, g in cells.items():
            if g.get("place_like"):
                notes.append(f"{r['model']['model_id']} R2/{b}: place-or-format; the gate was uninformative about the compressive component for this cell")
        per.append(dict(model=r["model"]["model_id"], cells=cells, n_identifiable=sum(g["identifiable"] for g in cells.values()),
                        all_fire=all(g["fires"] for g in cells.values()),
                        R2_early=cells["early"]["verdict"], R2_late=cells["late"]["verdict"]))
    n_id = sum(p["n_identifiable"] for p in per)
    if len(per) < 2:
        state, trig = "provisional (one model only)", None
    elif all(p["all_fire"] for p in per):
        state, trig = "redesign triggered", True
    elif n_id < 4:
        state, trig = "uninformative (n identifiable R2 cells < 4)", False
    else:
        state, trig = "not triggered", False
    return dict(per_model=per, n_identifiable_R2_cells=n_id, n_R2_cells=4, gate=state, redesign_triggered=trig,
                one_model_would_trigger=bool(per and all(p["all_fire"] for p in per)), notes=notes,
                note="Fires only on positive evidence of no compressive component: linear-or-nothing with the power rule on and power >= 0.8 in both bands for both models. "
                     "'not identifiable', place-or-format, 'power rule off' and missing cells never fire it. Primary CI = context-only.")


def write_report(res, path):
    L = [f"# Study 1 analysis report", "", f"model: `{res['model']['model_id']}`  sha `{str(res['model']['model_sha'])[:12]}`  tokenizer `{str(res['model']['tokenizer_sha'])[:12]}`",
         f"items {res['model']['n_items']}, contexts {res['model']['n_ctx']}, d {res['model']['d']}, layers {res['model']['layers']}", "",
         f"## Decisions (v5 rule: threshold z3 AND context-only bootstrap CI lower bound > 0 AND a_fe >= {FLOOR} a_ref; place = b AND c)", "",
         "| cell | verdict | flags | a_fe | tau_a (used) | CI_a_fe | a_ref | raw a_pair (descr.) | b | tau_b | c | tau_c | CI_c | n_round | power at s_ref 0.5 | place power |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, c in res["cells"].items():
        if "verdict" not in c:
            continue
        v = c["verdict"]["ctx"]; s_ = c["stats"]
        f = lambda x: "nan" if x is None else f"{x:.4f}"
        fi = lambda x: f"[{f(x[0])}, {f(x[1])}]"
        L.append(f"| {k} | **{v['verdict']}** | {', '.join(v['flag_names']) or '-'} | {f(v['a_fe'])} | {f(v['tau_a_used'])} ({v['tau_a_key']}) | {fi(v['a_fe_ci'])} | {f(v['a_ref'])} | {f(s_['a_pair'])} | {f(v['b'])} | {f(v['tau_b'])} | {f(v['c'])} | {f(v['tau_c'])} | {fi(v['c_ci'])} | {v.get('n_round')} | {f(v['power_at_s_ref'])} | {f(v.get('place_power'))} |")
    for k, c in res["cells"].items():
        if k.startswith("R3"):
            L += ["", f"## R3 (output side) - PROVISIONAL", "", c["note"], "", f"a_pair={c['stats']['a_pair']:.4f} CI(context-only)={c['ci']['ctx']['a']}; b={c['stats']['b']:.4f} CI={c['ci']['ctx']['b']}; mean mass in 'other' bucket {c['mean_other_bucket_mass']:.4f}"]
    wl = [f"* {k}: {w}" for k, c in res["cells"].items() for w in (c.get("warnings") or [])]      # PREREG 1.4 sensitivity 3 (strata): small-c warnings (subset runs only)
    if wl:
        L += ["", "## Warnings (--ctx-subset, small c)", ""] + wl
    L += ["", "## Descriptive: raw a next to a_fe, b next to c, per layer (a_raw / a_fe / b / c) - DESCRIPTIVE ONLY", ""]
    for k, c in res["cells"].items():
        d = (c.get("descriptive") or {}).get("per_layer")
        if d:
            L.append(f"* {k}: " + "; ".join(f"L{l}: " + "/".join(format(v[x], ".4f") for x in ("a_raw", "a_fe", "b", "c")) for l, v in d.items()))
    L += ["", "## Pre-v5 rule (descriptive only; not the verdict)", ""]
    for k, c in res["cells"].items():
        o = c.get("verdict", {}).get("descriptive_old_rule") if isinstance(c.get("verdict"), dict) else None
        if o:
            L.append(f"* {k}: old rule would read {o['name']} (a_pair {o['a_pair']:.4f} vs tau_a_old {o['tau_a_old']:.4f}; b {o['b']:.4f} vs tau_b_old {o['tau_b_old']:.4f})")
    L += ["", "## Descriptive measures (prereg 1.5) - DESCRIPTIVE ONLY, no confirmatory claim", ""]
    for k, c in res["cells"].items():
        d = c.get("descriptive")
        if d:
            L.append(f"* {k}: " + json.dumps(jsonable({kk: vv for kk, vv in d.items() if kk.startswith(('decomp_seven', 'decomp_place', 'probe_heldout'))}))[:900])
    L += ["", "## Noise calibration summary", ""]
    for k, c in res["cells"].items():
        if "noise_fit" in c:
            L.append(f"* {k}: surrogate d={c['surrogate_dim']}, K={c['K']}/kind, B={c['B']}, noise rank {c['noise_fit']['r']}, thresholds(z3)={jsonable(c['thresholds_z3'])}, layer scales={jsonable(c['layer_scales'])}, timing={c['timing']}")
    open(path, "w").write("\n".join(L) + "\n")


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", help="extraction directory for one model")
    ap.add_argument("--out", help="output dir (results.json, report.md)")
    ap.add_argument("--readouts", default="R2,R1,R3")
    ap.add_argument("--bands", default="early,late")
    ap.add_argument("--K", type=int, default=50, help="null replicates per null kind (17 kinds, h1rule.KINDS_V5); pre-registered value 50. Recorded in meta")
    ap.add_argument("--dev", action="store_true", help="allow values other than the pre-registered ones (K, B, power-K, power-B, max-cal-dim, --K-R1); the results are then marked prereg_conformant=false and the H1 gate refuses them")
    ap.add_argument("--K-R1", type=int, default=None, help="override K for R1 cells (dry-run economy ONLY; needs --dev; makes the run non-conformant)")
    ap.add_argument("--power-K", type=int, default=50, help="simulated reference-log datasets per s_ref (0 = off: then the effect floor is NOT applied)")
    ap.add_argument("--power-refs", default="0.5,0.75,0.9", help="first = primary reference (0.5, VALIDATION_v5 11.1 item 5); further comma-separated values are descriptive")
    ap.add_argument("--power-B", type=int, default=24)
    ap.add_argument("--B", type=int, default=24, help="bootstrap replicates")
    ap.add_argument("--max-cal-dim", type=int, default=2048, help="fixed at 2048 by PREREG 1.4 decision 2")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--std-dims", action="store_true", help="SENSITIVITY ANALYSIS (PREREG 1.4 M4.2): per-dimension standardisation by total variance over all item x context cells before distances. Default off. Use a separate --out dir; compare with --compare")
    ap.add_argument("--boot-strata", default=None, help="SENSITIVITY ANALYSIS (PREREG 1.4 M5.5): json list of one stratum label (carrier family P/U/H) per context slot; the context bootstrap then resamples within strata. Default off. Use a separate --out dir")
    ap.add_argument("--ctx-subset", default=None, help="SENSITIVITY ANALYSIS (PREREG 1.4 sensitivity 3, strata): comma-separated context ids (as in the root's context_ids.json, e.g. P04,U07,H03,H04,H07) and/or slot indices (e.g. 0,1,2) of this extraction root; the whole analysis runs on those slots only. Default off (all slots). Recorded in results meta + cell fingerprint; the H1 gate refuses such results. Use a separate --out dir. R3 is skipped")
    ap.add_argument("--compare", nargs=2, metavar=("DEFAULT_RESULTS", "STD_RESULTS"), help="print per-cell verdicts of the default and --std-dims runs; a cell whose verdict differs is 'representation-scale dependent'")
    ap.add_argument("--no-descriptive", action="store_true")
    ap.add_argument("--save-dists", action="store_true")
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--gate", nargs="*", help="results.json files (primary, confirmatory) -> H1 gate summary")
    return ap


def main():
    a = build_parser().parse_args()
    if a.gate:
        print(json.dumps(h1_gate([json.load(open(p)) for p in a.gate]), indent=1)); return
    if a.compare:
        compare_std(*a.compare); return
    analyse_model(a)


if __name__ == "__main__":
    main()
