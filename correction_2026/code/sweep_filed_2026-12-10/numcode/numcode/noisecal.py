"""Data-driven threshold calibration (v3).

Problem: thresholds for the magnitude-gain and matched-place / carry statistics depend on the noise level and structure, which
are unknown for a real model. Procedure (all from the data under test, nothing from the truth):

  1. `fit_noise(H)`: from the cross-context residuals R_is = H_is - mean_s H_is (per-context item-common shift removed first)
       * per-item noise scale sc_i (heteroscedasticity), from the residual norm;
       * a low-rank anisotropic part: eigen-decomposition of the pooled standardised residual covariance, components above the
         Marchenko-Pastur edge are kept (directions U, excess variances e_k);
       * the context-by-item interaction: the c x c context covariance Gamma of the isotropic remainder, estimated from the item-averaged
         inner products of residual vectors of different contexts (a context x item interaction makes these non-zero, with
         realised context factors). The centring over contexts removes the direction 1 (item-mean of the interaction); it is filled
         with the average remaining eigenvalue (the item-mean part is indistinguishable from signal by construction).
       * the signal power P = mean_i |mu_i - mean mu|^2, from the cross-validated distances of the data themselves.
  2. `simulate_null(fit, Z)`: H = Z + noise drawn from the fitted model (per-item scale x [Gamma^(1/2) W + low-rank part]).
  3. `null_stats(D, nums)`: the statistics under test (gain, gain_tot, eps_a (pair strata), eps_b) on the cross-validated D.
  4. `calibrate(H, nums, K)`: K simulated datasets for each null code (random digit codes, ordinal and compressive place codes,
     identity-only, linear, log + identity mixtures) -> null statistics at the SAME noise and signal power as the data.
  5. `thresholds(stats, rule)`: 'max' (maximum over all null simulations: the size of a single test is about 1/(1+N) for exchangeable
     nulls, less when one null type dominates) or 'z3' (mean + 3 sd).
Limits (see VALIDATION_v3.md): the noise model is Gaussian with the structure of `synth.extra_noise`; real hidden-state noise is
heavier-tailed and may have signal-aligned components; the interaction's item-mean part and any noise aligned with the code are not
identifiable from residuals.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
from .cvdist import CVDist
from .decomp import decompose
from .matched import matched_tests, eps_a, eps_b, get_design, mean_pair_d2
from . import synth


@dataclass
class NoiseFit:
    n: int
    c: int
    d: int
    sc: np.ndarray            # (n,) relative item noise scale (mean square 1)
    U: np.ndarray             # (d, r) low-rank directions
    ex: np.ndarray            # (r,) excess variance along each direction (absolute units)
    bulk: float               # isotropic variance per coordinate (absolute units), = trace(Gamma)/c
    Gamma: np.ndarray         # (c,c) context covariance of the isotropic part, mean diagonal = bulk
    power: float              # mean |Z_i|^2 of the signal (centred over items)
    meta: dict = field(default_factory=dict)


def _mp_edge(d, n_eff):
    return (1 + np.sqrt(d / max(n_eff, 1))) ** 2


def fit_noise(H, max_items=300, seed=0, rank_cap=64, edge_slack=1.15):
    """Estimate the noise model from H (n, c, d). See module doc."""
    H = np.asarray(H)
    n, c, d = H.shape
    H1 = H - H.mean(0, keepdims=True)                     # per-context common shift
    R = H1 - H1.mean(1, keepdims=True)                    # residual from the item mean (variance factor (c-1)/c)
    s2 = (R ** 2).sum((1, 2)) / (d * (c - 1))             # per-item noise variance, unbiased under iid
    sc2 = s2 / s2.mean()
    sc = np.sqrt(sc2)
    Rt = R / sc[:, None, None]
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(n, min(n, max_items), replace=False))
    Y = Rt[idx].reshape(-1, d)
    Nrow = Y.shape[0]
    cov = (Y.T @ Y) / Nrow * (c / (c - 1))                # true-variance scale
    ev, V = np.linalg.eigh(cov)
    ev, V = ev[::-1], V[:, ::-1]
    r0 = min(rank_cap, d // 4)
    bulk0 = (ev.sum() - ev[:r0].sum()) / (d - r0)
    edge = bulk0 * _mp_edge(d, len(idx)) * edge_slack      # n_eff = items: interaction noise is perfectly correlated across the contexts of an item
    r = int((ev[:r0] > edge).sum())
    U = V[:, :r]
    # isotropic remainder: remove the kept directions, then the c x c context covariance
    Rp = Rt if r == 0 else Rt - (Rt @ U) @ U.T
    M = np.einsum("isd,itd->st", Rp, Rp) / (n * (d - r))
    g = np.trace(M) / (c - 1)
    Gam = M + g * np.ones((c, c)) / c
    bulk = float(np.trace(Gam) / c)
    ex = np.maximum(ev[:r] - bulk, 0.0)
    cv = CVDist(H)
    D = cv.D()
    power = float(D.sum() / (n * (n - 1)) * (n - 1) / (2 * n))
    off = Gam[~np.eye(c, dtype=bool)]
    meta = dict(r=r, bulk=bulk, edge=float(edge), bulk0=float(bulk0), ev_top=ev[:min(12, len(ev))].tolist(),
                gamma_offdiag_rms=float(np.sqrt(np.mean(off ** 2)) / bulk), het_sd_log=float(np.std(np.log(sc))),
                total_var=float(s2.mean()))
    return NoiseFit(n=n, c=c, d=d, sc=sc, U=U, ex=ex, bulk=bulk, Gamma=Gam, power=power, meta=meta)


def simulate_noise(fit: NoiseFit, rng, n_ctx=None, dtype=np.float32):
    """Noise (n, c, d) from the fitted model. n_ctx must equal fit.c (the realised context coupling is used)."""
    n, c, d = fit.n, fit.c, fit.d
    ev, Q = np.linalg.eigh((fit.Gamma + fit.Gamma.T) / 2)
    Gs = (Q * np.sqrt(np.maximum(ev, 0))) @ Q.T
    W = rng.standard_normal((n, c, d), dtype=dtype)
    E = np.einsum("st,itd->isd", Gs.astype(dtype), W, optimize=True)
    if fit.U.shape[1]:
        xi = rng.standard_normal((n, c, fit.U.shape[1]), dtype=dtype) * np.sqrt(fit.ex).astype(dtype)
        E += xi @ fit.U.T.astype(dtype)
    E *= fit.sc[:, None, None].astype(dtype)
    return E


NULL_KINDS = {   # label -> ("code", kind, floor_far) | ("mix", parts)
    "equidistant": ("code", "equidistant", None), "digits": ("code", "digits", None), "digits_periodic": ("code", "digits_periodic", None),
    "place_ordinal": ("code", "place_ordinal", None), "place_log": ("code", "place_log", None), "lin_line": ("code", "lin_line", None),
    "log_line": ("code", "log_line", None), "log_curved": ("code", "log_curved", None),
    "mix_curved_f0.6": ("code", "log_curved", 0.6), "mix_lin_f0.5": ("code", "lin_line", 0.5),
}
GAIN_NULLS = ("digits", "digits_periodic", "equidistant")                       # gain gate, place_ordinal excluded (see v2 sec. 2)
A_NULLS = ("lin_line", "place_ordinal", "place_log", "digits", "digits_periodic", "equidistant", "mix_lin_f0.5")
B_NULLS = ("log_line", "log_curved", "mix_curved_f0.6", "lin_line", "mix_lin_f0.5", "equidistant")
B_ORD_NULLS = ("digits", "digits_periodic")
# --- v5: item-gain / roundness nulls. ("gain", base kind, gain spec ('own' = the data's own item-power profile), identity share or None)
NULL_KINDS_V5 = dict(NULL_KINDS)
NULL_KINDS_V5.update({
    "id_own": ("gain", "equidistant", "own", None), "dig_own": ("gain", "digits", "own", None),
    "place_own": ("gain", "place_ordinal", "own", None), "lin_own": ("gain", "lin_line", "own", None),
    "linf0.5_own": ("gain", "lin_line", "own", 0.5),
    "place_p0.1": ("gain", "place_ordinal", "p0.1", None), "lin_p0.1": ("gain", "lin_line", "p0.1", None),
    "id_n-0.07": ("gain", "equidistant", "n-0.07", None), "id_r10x2": ("gain", "equidistant", "r10x2", None),
    "dig_p0.1": ("gain", "digits", "p0.1", None),
})
# a-test null families (v5). A_FREE: codes whose a must be ~0 after the item fixed effects (identity / digit codes with an item gain, incl. the data's own
# power profile). A_PLACE additionally contains place-ordinal codes with a gain (own profile, p^0.1): used INSTEAD of A_FREE when the data show place
# structure (b and c both positive), because a gain on a place code leaks into a_fe (see VALIDATION_v5). Linear codes with a gain (lin_own, lin_p0.1,
# linf0.5_own) are NOT nulls: a line with a frequency gain is a frequency-warped line, i.e. compressive magnitude geometry; kept in NULL_KINDS_V5
# only so that they can be simulated and reported.
A_FREE = A_NULLS + ("id_own", "id_n-0.07", "dig_own")
A_PLACE = A_FREE + ("place_own", "place_p0.1")
A_NULLS_V5 = A_PLACE
B_NULLS_V5 = B_NULLS                                  # carry b: no place structure (round-gain codes excluded; they are what c is for)
C_NULLS_V5 = B_NULLS + ("id_r10x2", "id_own", "lin_own")  # round-matched carry c: no place structure, incl. roundness / own-gain codes
OLD_KINDS = tuple(NULL_KINDS)


def code_signal(label, nums, d, seed, power, profile=None):
    spec = NULL_KINDS_V5[label]
    if spec[0] == "gain":
        from .codes5 import gain_profile
        from .grids import realistic_counts
        rng = np.random.default_rng(seed + 1)
        counts = realistic_counts(np.asarray(nums), rng)
        g = gain_profile(spec[2], nums, counts, profile)
        s = synth.make_code(spec[1], nums, d=d, n_ctx=1, snr=1.0, seed=seed, floor_far=spec[3], shift=0.0, counts=counts, gain=g)
    elif spec[0] == "code":
        s = synth.make_code(spec[1], nums, d=d, n_ctx=1, snr=1.0, seed=seed, floor_far=spec[2], shift=0.0)
    else:
        s = synth.make_mixture(spec[1], nums, d=d, n_ctx=1, snr=1.0, seed=seed, shift=0.0)
    Z = s.truth["Z"]
    return Z * np.sqrt(power / np.mean((Z ** 2).sum(1)))


def null_stats(D, nums, decomp=True):
    """Statistics under test on a cross-validated distance matrix."""
    M = get_design(nums, 100, "pair")
    out = dict(a_pair=eps_a(D, M)["eps"], b=eps_b(D, get_design(nums, 100, "absdelta"))["eps"])
    if decomp:
        r = decompose(D, nums, nonparam=False, nuisance="place")
        out.update(gain=r["mag_gain"], gain_tot=r["mag_gain_tot"], gain_any=r["mag_gain_any"])
    return out


def data_stats(H, nums, B=24, seed=0):
    """Statistics + bootstrap CIs on the data under test."""
    cv = CVDist(H)
    D = cv.D()
    r = matched_tests(cv, nums, B=B, seed=seed, D=D, with_pair=True)
    s = null_stats(D, nums, True)
    s.update(a_ci=r["a_pair"].get("ci"), b_ci=r["b"].get("ci"), n_carry=r["b"].get("n_carry"))
    return s


def calibrate(H, nums, K=3, seed=0, labels=None, fit=None, decomp_labels=GAIN_NULLS, snr_dtype=np.float32):
    """Fit the noise model to H and simulate K null datasets per null code. Returns (fit, {label: [stats dict]})."""
    nums = np.asarray(nums)
    fit = fit_noise(H, seed=seed) if fit is None else fit
    labels = list(NULL_KINDS) if labels is None else labels
    rng = np.random.default_rng(seed + 991)
    out = {}
    for lab in labels:
        rows = []
        for k in range(K):
            Z = code_signal(lab, nums, fit.d, seed=int(rng.integers(1 << 30)), power=fit.power)
            E = simulate_noise(fit, rng, dtype=snr_dtype)
            Hn = Z[:, None, :].astype(snr_dtype) + E
            D = CVDist(Hn).D()
            rows.append(null_stats(D, nums, decomp=lab in decomp_labels))
        out[lab] = rows
    return fit, out


def thresholds(nulls, rule="max"):
    """Thresholds from calibrate() output. Returns dict: gain, gain_tot (digit-type nulls, place_ordinal excluded),
    tau_a (eps_a over A_NULLS), tau_b (eps_b over B_NULLS), tau_b_ord (eps_b over random-digit nulls)."""
    def pool(labs, key):
        return np.array([r[key] for l in labs if l in nulls for r in nulls[l] if key in r], float)

    def thr(v):
        v = v[np.isfinite(v)]
        if not len(v):
            return np.nan
        return float(v.max()) if rule == "max" else float(v.mean() + 3 * v.std(ddof=1))
    return dict(gain=thr(pool(GAIN_NULLS, "gain")), gain_tot=thr(pool(GAIN_NULLS, "gain_tot")),
                tau_a=thr(pool(A_NULLS, "a_pair")), tau_b=thr(pool(B_NULLS, "b")), tau_b_ord=thr(pool(B_ORD_NULLS, "b")))


def verdict(stats, thr):
    """Pre-specified 4-way rule with data-driven thresholds (CI lower bounds must be > 0, as in matched.classify)."""
    ap = np.isfinite(stats["a_pair"]) and stats["a_pair"] > thr["tau_a"] and stats["a_ci"][0] > 0
    bp = np.isfinite(stats["b"]) and stats["b"] > thr["tau_b"] and stats["b_ci"][0] > 0
    if ap and bp:
        return "mixture"
    if ap:
        return "log"
    if bp:
        return "ordinal" if stats["b"] > thr["tau_b_ord"] else "place"
    return "neither"
