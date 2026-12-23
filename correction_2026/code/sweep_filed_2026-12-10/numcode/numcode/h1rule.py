"""Repaired H1 decision pipeline (validation v5): statistics with context-bootstrap draws, extended null thresholds, effect-size floor, verdicts.

Statistics (all on the cross-validated Gram of the data, `ampctl`):
  a_raw   old eps_a (pair strata), kept for comparison
  a_<mode> amplitude-controlled eps_a, modes cov / covg / covgc (see ampctl.eps_a_ctrl)
  b       old carry contrast (eps_b)
  c       round-matched carry contrast (ampctl.eps_c)
"""
from __future__ import annotations
import numpy as np
from . import ampctl as ac
from .matched import get_design, eps_b, mean_pair_d2

A_MODES = ("raw", "fe", "fe2", "cov_u")


def _all_stats(D, s, nums, Mp, Mb, modes, s_raw=None):
    """modes: ampctl modes; a trailing '_u' uses the UNSHRUNK item power s_raw as the covariate (its noise is then shared with D and cancels)."""
    out = {}
    for m in modes:
        if m.endswith("_u"):
            out["a_" + m] = ac.eps_a_ctrl(D, Mp, s_raw, mode=m[:-2])["eps"]
        else:
            out["a_" + m] = ac.eps_a_ctrl(D, Mp, s, mode=m)["eps"]
    out["b"] = eps_b(D, Mb)["eps"]
    out["c"] = ac.eps_c(D, nums)["eps"]
    return out


def h1_stats(cv, nums, B=24, seed=0, modes=A_MODES, shrink_v=None, ci=0.95):
    """Point statistics and context-only bootstrap draws. Returns dict(point={name: v}, boot={name: array}, ci={name: (lo, hi)}, s=item power)."""
    nums = np.asarray(nums)
    Mp, Mb = get_design(nums, 100, "pair"), get_design(nums, 100, "absdelta")
    C = ac.cv_gram(cv)
    v = ac.power_jackknife_var(cv) if shrink_v is None else shrink_v
    s = ac.shrink_power(np.diag(C).copy(), v)
    D = ac.D_from_C(C)
    point = _all_stats(D, s, nums, Mp, Mb, modes, np.diag(C).copy())
    res = dict(point=point, s=s, s_raw=np.diag(C).copy())
    if B:
        rng = np.random.default_rng(seed)
        c = cv.n_ctx
        draws = {k: [] for k in point}
        for _ in range(B):
            m = rng.multinomial(c, np.ones(c) / c).astype(float)
            if (m > 0).sum() < 2:
                continue
            Cb = ac.cv_gram(cv, m)
            sb = ac.shrink_power(np.diag(Cb).copy(), v)
            st = _all_stats(ac.D_from_C(Cb), sb, nums, Mp, Mb, modes, np.diag(Cb).copy())
            for k in st:
                draws[k].append(st[k])
        q = [(1 - ci) / 2 * 100, (1 + ci) / 2 * 100]
        res["boot"] = {k: np.array(vv, float) for k, vv in draws.items()}
        res["ci"] = {k: (float(np.nanpercentile(vv, q[0])), float(np.nanpercentile(vv, q[1]))) for k, vv in res["boot"].items()}
    return res


# ------------------------------------------------------------------ calibration, thresholds, power, verdicts
from . import noisecal as nc          # noqa: E402
from .cvdist import CVDist             # noqa: E402
from . import synth                    # noqa: E402

KINDS_V5 = tuple(dict.fromkeys(nc.A_PLACE + nc.B_NULLS_V5 + nc.C_NULLS_V5))


def own_gain_profile(cv):
    """The data's own cross-validated item power profile as an amplitude profile (mean square 1)."""
    sh = ac.item_power(cv)
    return np.sqrt(sh / sh.mean())


def calibrate_v5(H, nums, K=2, seed=0, labels=None, fit=None, cv=None, modes=("raw", "fe"), log=None):
    """Fit the noise model to H, then K simulated null datasets per kind (independent noise draws per null) at the fitted noise and power.
    Returns (fit, {label: [point-stats dicts]}). Kinds: noisecal.NULL_KINDS_V5 (old kinds + amplitude / roundness nulls; 'own' = the data's own
    item-power profile)."""
    nums = np.asarray(nums)
    fit = nc.fit_noise(H, seed=seed) if fit is None else fit
    cv = CVDist(H, dtype=np.float32) if cv is None else cv
    prof = own_gain_profile(cv)
    labels = list(KINDS_V5) if labels is None else list(labels)
    rng = np.random.default_rng(seed + 991)
    out = {}
    for lab in labels:
        rows = []
        for k in range(K):
            Z = nc.code_signal(lab, nums, fit.d, seed=int(rng.integers(1 << 30)), power=fit.power, profile=prof)
            E = nc.simulate_noise(fit, rng, dtype=np.float32)
            E += Z[:, None, :].astype(np.float32)
            cvn = CVDist(E, dtype=np.float32)
            del E
            rows.append(h1_stats(cvn, nums, B=0, modes=modes)["point"])
        out[lab] = rows
    return fit, out


def _thr(v, rule):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if not len(v):
        return np.nan
    return float(v.max()) if rule == "max" else float(v.mean() + 3 * v.std(ddof=1))


def thresholds_v5(nulls, mode="fe", rule="z3"):
    """tau_a (A_FREE nulls; no place structure in the data), tau_a_place (A_PLACE: adds place codes with a gain; used when the data show place
    structure), tau_b (B_NULLS), tau_c (C_NULLS_V5), and tau_a_old / tau_b_old from the OLD kinds only with the old statistic (pre-v5 rule)."""
    def pool(labs, key):
        return [r[key] for l in labs if l in nulls for r in nulls[l] if key in r]
    return dict(tau_a=_thr(pool(nc.A_FREE, "a_" + mode), rule), tau_a_place=_thr(pool(nc.A_PLACE, "a_" + mode), rule),
                tau_b=_thr(pool(nc.B_NULLS_V5, "b"), rule), tau_c=_thr(pool(nc.C_NULLS_V5, "c"), rule),
                tau_a_old=_thr(pool(nc.A_NULLS, "a_raw"), rule), tau_b_old=_thr(pool(nc.B_NULLS, "b"), rule))


def power_v5(fit, nums, thr, s_ref=0.5, K=50, B=24, seed=0, mode="fe", log=None):
    """Reference compressive code (log_curved, identity share s_ref) at the FITTED noise and the observed signal power. Returns the list of
    per-replicate dicts (point a, CI lower bound of a, b/c not needed). Detection = a > tau_a AND context-bootstrap CI lower bound > 0
    (the floor is applied by the caller, since it depends on the median reference a)."""
    nums = np.asarray(nums)
    rows = []
    for k in range(K):
        rng = np.random.default_rng(seed * 7919 + int(s_ref * 1000) * 131 + k + 424242)
        Z = synth.make_code("log_curved", nums, d=fit.d, n_ctx=1, snr=1.0, seed=int(rng.integers(1 << 30)), floor_far=s_ref, shift=0.0).truth["Z"]
        Z = Z * np.sqrt(fit.power / np.mean((Z ** 2).sum(1)))
        E = nc.simulate_noise(fit, rng, dtype=np.float32)
        E += Z[:, None, :].astype(np.float32)
        cv = CVDist(E, dtype=np.float32)
        del E
        r = h1_stats(cv, nums, B=B, seed=int(rng.integers(1 << 30)), modes=("raw", mode))
        rows.append(dict(a=r["point"]["a_" + mode], a_lo=r["ci"]["a_" + mode][0], a_raw=r["point"]["a_raw"], a_raw_lo=r["ci"]["a_raw"][0]))
    return rows


def power_summary(rows, thr, floor=0.25, min_power=0.8, key="tau_a"):
    """Detection power of the reference code under the full a-rule: a > thr[key] AND CI lower bound > 0 AND a >= floor * a_ref (a_ref = median a of
    the reference replicates). key = 'tau_a' (no place structure in the data) or 'tau_a_place'."""
    a = np.array([r["a"] for r in rows]); lo = np.array([r["a_lo"] for r in rows])
    a_ref = float(np.median(a))
    thr_only = a > thr[key]
    det = thr_only & (lo > 0)
    det_floor = det & (a >= floor * a_ref)
    ar = np.array([r["a_raw"] for r in rows])
    return dict(a_ref=a_ref, a_ref_raw=float(np.median(ar)), power=float(det.mean()), power_floor=float(det_floor.mean()),
                power_thr_only=float(thr_only.mean()), identifiable=bool(det_floor.mean() >= min_power), K=len(rows))


def verdict_v5(pt, ci, thr, a_ref, floor=0.25, mode="fe", p_flip=None, alpha_flip=0.01):
    """Repaired rule.
    place: b AND the round-matched contrast c both above their thresholds with context-bootstrap CI lower bound > 0 (b alone = 'round-number
    distinctness', flagged). a_pos: amplitude-controlled a (item + stratum fixed effects) above tau_a AND CI lower bound > 0 AND a >= floor * a_ref
    (a_ref = controlled a of a reference compressive code with identity share 0.5 at the same fitted noise). When place is positive the threshold is
    tau_a_place (nulls include place codes with an item gain). Significant but below the floor -> flag 'negligible'."""
    a, alo = pt["a_" + mode], ci["a_" + mode][0]
    b_pos = bool(pt["b"] > thr["tau_b"] and ci["b"][0] > 0)
    c_pos = bool(pt["c"] > thr["tau_c"] and ci["c"][0] > 0)
    if p_flip is not None:                       # v6: c additionally needs a sign-flip p-value < alpha_flip (ampctl.signflip_p); None = v5 behaviour
        c_pos = bool(c_pos and p_flip < alpha_flip)
    place = b_pos and c_pos
    ta = thr["tau_a_place"] if place else thr["tau_a"]
    a_sig = bool(np.isfinite(a) and a > ta and alo > 0)
    a_pos = bool(a_sig and a >= floor * a_ref)
    flags = []
    if a_sig and not a_pos:
        flags.append("negligible")
    if b_pos and not c_pos:
        flags.append("round-number distinctness")
    if place and a_pos:
        v = "mixture"
    elif a_pos:
        v = "compressive"
    elif place:
        v = "place"
    else:
        v = "neither"
    return v, flags, place


def verdict_old(pt, ci, thr):
    """The pre-registered (v3/v4) rule: raw a_pair > tau_a (old kinds) AND CI > 0; b > tau_b AND CI > 0."""
    ap = bool(pt["a_raw"] > thr["tau_a_old"] and ci["a_raw"][0] > 0)
    bp = bool(pt["b"] > thr["tau_b_old"] and ci["b"][0] > 0)
    return "mixture" if ap and bp else "compressive" if ap else "place" if bp else "neither"


def stats_from_D(D, nums, s=None, modes=("raw", "fe")):
    """Point statistics from a squared-distance matrix alone (study1-compatible: the item power is recovered from D, see ampctl.power_from_D;
    pass a shrunken s to override)."""
    nums = np.asarray(nums)
    Mp, Mb = get_design(nums, 100, "pair"), get_design(nums, 100, "absdelta")
    s = np.maximum(ac.power_from_D(D), 0.02 * ac.power_from_D(D).mean()) if s is None else s
    return _all_stats(D, s, nums, Mp, Mb, modes)


# ------------------------------------------------------------------ v6: nested, parallel calibration (the k-th draw of a kind never depends on K)
def null_draw(fit, nums, prof, label, k, seed, li, modes=("raw", "fe")):
    """One null dataset of kind `label` (index li in the kind list), draw number k: its own signal and noise seed, a function of (seed, li, k) only, so
    K = 2, 5, 20, 50 are nested prefixes of the same draws. Returns the point-statistics dict."""
    ss = np.random.SeedSequence([int(seed), int(li), int(k)])
    rng = np.random.default_rng(ss)
    Z = nc.code_signal(label, nums, fit.d, seed=int(rng.integers(1 << 30)), power=fit.power, profile=prof)
    E = nc.simulate_noise(fit, rng, dtype=np.float32)
    E += Z[:, None, :].astype(np.float32)
    cvn = CVDist(E, dtype=np.float32)
    del E
    return h1_stats(cvn, nums, B=0, modes=modes)["point"]


def calibrate_v6(H, nums, K=5, seed=0, labels=None, fit=None, cv=None, modes=("raw", "fe"), workers=1, k0=0, prof=None):
    """Like calibrate_v5 but with nested per-draw seeds (`null_draw`) and an optional thread pool (workers; numpy releases the GIL in the heavy
    steps; keep OMP/OpenBLAS threads x workers within the CPU budget). Draws k0..K-1 (k0 > 0 resumes / extends). Returns (fit, {label: [stats]})."""
    nums = np.asarray(nums)
    fit = nc.fit_noise(H, seed=seed) if fit is None else fit
    if prof is None:
        prof = own_gain_profile(CVDist(H, dtype=np.float32) if cv is None else cv)
    labels = list(KINDS_V5) if labels is None else list(labels)
    jobs = [(li, lab, k) for li, lab in enumerate(labels) for k in range(k0, K)]
    def run(j):
        li, lab, k = j
        return null_draw(fit, nums, prof, lab, k, seed, li, modes)
    if workers > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(workers) as ex:
            res = list(ex.map(run, jobs))
    else:
        res = [run(j) for j in jobs]
    out = {lab: [] for lab in labels}
    for (li, lab, k), r in zip(jobs, res):
        out[lab].append(r)
    return fit, out


def power_one(fit, nums, s_ref, B, seed, k, mode="fe", ref_kind="log_curved"):
    """One replicate of power_v5 (identical draws for the same (seed, k)); thread-safe."""
    rng = np.random.default_rng(seed * 7919 + int(s_ref * 1000) * 131 + k + 424242)
    Z = synth.make_code(ref_kind, nums, d=fit.d, n_ctx=1, snr=1.0, seed=int(rng.integers(1 << 30)), floor_far=s_ref, shift=0.0).truth["Z"]
    Z = Z * np.sqrt(fit.power / np.mean((Z ** 2).sum(1)))
    E = nc.simulate_noise(fit, rng, dtype=np.float32)
    E += Z[:, None, :].astype(np.float32)
    cv = CVDist(E, dtype=np.float32)
    del E
    r = h1_stats(cv, nums, B=B, seed=int(rng.integers(1 << 30)), modes=("raw", mode))
    return dict(a=r["point"]["a_" + mode], a_lo=r["ci"]["a_" + mode][0], a_raw=r["point"]["a_raw"], a_raw_lo=r["ci"]["a_raw"][0],
                b=r["point"]["b"], b_lo=r["ci"]["b"][0], c=r["point"]["c"], c_lo=r["ci"]["c"][0])


def power_v6(fit, nums, thr=None, s_ref=0.5, K=50, B=24, seed=0, mode="fe", workers=1):
    """power_v5 with a thread pool; same replicates as power_v5 for the same seed (plus b, c and their CI lower bounds)."""
    nums = np.asarray(nums)
    f = lambda k: power_one(fit, nums, s_ref, B, seed, k, mode)
    if workers > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(workers) as ex:
            return list(ex.map(f, range(K)))
    return [f(k) for k in range(K)]
