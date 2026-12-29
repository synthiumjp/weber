"""Matched-place and carry tests (Task 3): separate decimal PLACE codes from MAGNITUDE codes without a global fit.

(a) WITHIN-PLACE COMPRESSION.  Pairs of the same length that differ in exactly ONE aligned place (units / tens /
    hundreds), e.g. (123,223) vs (823,923); on G26 (10,20) vs (80,90). Strata: place x |digit change| x length
    (strata='absdelta', the pre-specified primary) or place x exact digit pair x length (strata='pair', finer, G999 only).
    Within a stratum the Delta-n (hence any linear code) and the digit change (hence any place-ordinal or random-digit
    additive code) are held fixed, while Delta ln n varies. Slope beta of d2 on Delta ln n with stratum fixed effects.
    STATISTIC  eps_a = beta * sd_within(Delta ln n) / mean_pair_d2   (fraction of the average pair distance gained over one
    within-stratum sd of Delta ln n).  Prediction: log magnitude > 0; linear magnitude, place-ordinal, random-digit = 0.
(b) CARRY CONTRAST. Adjacent pairs (n, n+1) that cross a carry (n ends in 9: 19|20, 199|200) against adjacent non-carry
    pairs at matched magnitude (mean of the 9 pairs on each side, so a smooth magnitude trend cancels).
    STATISTIC  eps_b = [mean d2(carry) - mean d2(matched non-carry)] / mean_pair_d2.
    Prediction: place codes > 0 (ordinal >> random-digit), magnitude codes (log or linear) = 0.
    mode='window' (dense grid, G999): carries with n >= lo (default 100, so the +-9 window is within 9% of n).
    mode='steps' (sparse grid, G26): carry steps (10^p - 10^(p-1), 10^p): (9,10) and (90,100), controls = the two
    preceding steps of the same size ((7,8),(8,9) and (70,80),(80,90)). Only 2 carry pairs exist on G26.
Inference: bootstrap over contexts (cvdist multiplicities). Decision rule is pre-specified in `classify`; thresholds
(tau_a, tau_b) are calibrated on null codes in validation/run_matched.py, never on the data under test.
"""
from __future__ import annotations
import numpy as np
from .decomp import place_digit_matrix

_CACHE = {}


class MatchedDesign:
    def __init__(self, nums, lo=100, strata="absdelta"):
        nums = np.asarray(nums).astype(int)
        order = np.argsort(nums)
        assert np.all(order == np.arange(len(nums))), "nums must be sorted ascending"
        self.nums, self.n = nums, len(nums)
        dig, nd = place_digit_matrix(nums)
        i, j = np.triu_indices(self.n, 1)
        same = nd[i] == nd[j]
        i, j = i[same], j[same]
        ndiff = (dig[i] != dig[j]).sum(1)
        k = ndiff == 1
        i, j = i[k], j[k]
        place = np.argmax(dig[i] != dig[j], axis=1)
        a, b = dig[i, place], dig[j, place]
        self.i, self.j, self.place, self.nd = i, j, place, nd[i]
        self.dd = np.abs(a - b)
        self.dln = np.abs(np.log(nums[i]) - np.log(nums[j]))
        lo_d, hi_d = np.minimum(a, b), np.maximum(a, b)
        if strata == "absdelta":
            key = (place * 10 + self.dd) * 10 + self.nd
        else:
            key = ((place * 10 + lo_d) * 10 + hi_d) * 10 + self.nd
        _, sid = np.unique(key, return_inverse=True)
        cnt = np.bincount(sid)
        keep = cnt[sid] >= 2
        self.keep = keep
        self.sid = np.unique(sid[keep], return_inverse=True)[1]
        self.ns = int(self.sid.max()) + 1 if keep.any() else 0
        self.cnt = np.bincount(self.sid) if keep.any() else np.array([])
        self.dln_k = self.dln[keep]
        self.xt = self.dln_k - (np.bincount(self.sid, self.dln_k) / self.cnt)[self.sid]
        self.sxx = float((self.xt ** 2).sum())
        self.sd_w = float(np.sqrt((self.xt ** 2).mean())) if keep.any() else np.nan
        self.by_place = {int(p): int((place[keep] == p).sum()) for p in np.unique(place[keep])}
        # carries
        idx = {int(v): t for t, v in enumerate(nums)}
        self.mode = "window" if (len(nums) > 500) else "steps"
        self.carry_i, self.ctrl, self.level = [], [], []
        if self.mode == "window":
            for t, v in enumerate(nums):
                v = int(v)
                if v + 1 not in idx or v % 10 != 9 or v < lo:
                    continue
                ctl = [idx[u] for u in list(range(v - 9, v)) + list(range(v + 1, v + 10)) if u in idx and u + 1 in idx and u % 10 != 9]
                self.carry_i.append(t)
                self.ctrl.append(ctl)
                self.level.append(2 if v % 100 == 99 else 1)
        else:
            for p in range(1, 4):
                b = 10 ** p
                s = 10 ** (p - 1)
                if b in idx and b - s in idx and b - 2 * s in idx and b - 3 * s in idx:
                    self.carry_i.append(idx[b - s])
                    self.ctrl.append([idx[b - 2 * s], idx[b - 3 * s]])
                    self.level.append(p)
        self.level = np.array(self.level, int)
        # next-index pairs: adjacent in the GRID. In window mode grid is consecutive integers. In steps mode (G26) the
        # carry pair is (grid[t], grid[t+1]) as constructed above.
        self.carry_i = np.array(self.carry_i, int)

    def summary(self):
        return dict(mode=self.mode, n_matched_pairs=int(self.keep.sum()), n_strata=self.ns, pairs_by_place=self.by_place,
                    n_carry=len(self.carry_i), carry_levels=np.bincount(self.level).tolist() if len(self.level) else [])


def get_design(nums, lo=100, strata="absdelta"):
    key = (tuple(np.asarray(nums).astype(int).tolist()), lo, strata)
    if key not in _CACHE:
        if len(_CACHE) > 8:
            _CACHE.clear()
        _CACHE[key] = MatchedDesign(nums, lo, strata)
    return _CACHE[key]


def mean_pair_d2(D):
    n = len(D)
    return float(D.sum() / (n * (n - 1)))


def eps_a(D, M, ybar=None):
    """Within-place compression statistic (see module doc). Returns dict(eps, beta, sd_w, n_pairs, n_strata)."""
    if M.ns == 0 or M.sxx <= 0:
        return dict(eps=np.nan, beta=np.nan, n_pairs=0, n_strata=0)
    ybar = mean_pair_d2(D) if ybar is None else ybar
    y = D[M.i[M.keep], M.j[M.keep]]
    ym = np.bincount(M.sid, y) / M.cnt
    beta = float((M.xt * (y - ym[M.sid])).sum() / M.sxx)
    return dict(eps=beta * M.sd_w / ybar, beta=beta, sd_w=M.sd_w, n_pairs=int(M.keep.sum()), n_strata=M.ns)


def eps_b(D, M, ybar=None, levels=(1, 2, 3)):
    """Carry contrast statistic: (mean carry d2 - mean matched non-carry d2) / mean pair d2, pooled over carry levels
    in `levels` (window mode: 1 = tens carry, 2 = hundreds carry; steps mode: level = power of ten crossed)."""
    ybar = mean_pair_d2(D) if ybar is None else ybar
    if len(M.carry_i) == 0:
        return dict(eps=np.nan, n_carry=0)
    nxt = M.nums
    # d2 of the pair (t, t+1) in the grid
    ar = np.arange(M.n - 1)
    A = np.full(M.n, np.nan)
    A[ar] = D[ar, ar + 1]
    sel = np.isin(M.level, levels)
    if not sel.any():
        return dict(eps=np.nan, n_carry=0)
    dc = A[M.carry_i[sel]]
    dk = np.array([A[c].mean() for c, s in zip(M.ctrl, sel) if s])
    out = dict(eps=float((dc.mean() - dk.mean()) / ybar), carry=float(dc.mean()), ctrl=float(dk.mean()),
               ratio=float(dc.mean() / dk.mean()) if dk.mean() > 0 else np.nan, n_carry=int(sel.sum()))
    for L in np.unique(M.level):
        m = M.level[sel] == L
        if m.any():
            out[f"eps_L{L}"] = float((dc[m].mean() - dk[m].mean()) / ybar)
    return out


def matched_tests(source, nums, B=40, seed=0, ci=0.95, lo=100, strata="absdelta", D=None, with_pair=False):
    """Point estimates and context-bootstrap percentile CIs for eps_a and eps_b. `source` has .n_ctx and .D(m).
    with_pair=True also returns 'a_pair': eps_a with strata = place x exact digit pair x length (dense grids only). That
    statistic is zero for ANY code that is a function of (place, digit pair) alone, including compressive per-place digit
    codes (place_log), whereas 'a' (strata |digit change|) is positive for those; only genuine dependence on the
    lower/higher digits (i.e. on the number's magnitude) survives."""
    M = get_design(nums, lo, strata)
    D0 = source.D() if D is None else D
    ya = eps_a(D0, M)
    yb = eps_b(D0, M)
    res = dict(a=ya, b=yb, design=M.summary())
    Mp = get_design(nums, lo, "pair") if with_pair else None
    if with_pair:
        res["a_pair"] = eps_a(D0, Mp)
    if B:
        rng = np.random.default_rng(seed)
        c = source.n_ctx
        ra, rb, rp = [], [], []
        for _ in range(B):
            m = rng.multinomial(c, np.ones(c) / c).astype(float)
            if (m > 0).sum() < 2:
                continue
            Db = source.D(m)
            ra.append(eps_a(Db, M)["eps"])
            rb.append(eps_b(Db, M)["eps"])
            if with_pair:
                rp.append(eps_a(Db, Mp)["eps"])
        q = [(1 - ci) / 2 * 100, (1 + ci) / 2 * 100]
        for nm, r in (("a", ra), ("b", rb)) + ((("a_pair", rp),) if with_pair else ()):
            r = np.array(r, float)
            r = r[np.isfinite(r)]
            res[nm]["ci"] = (float(np.percentile(r, q[0])), float(np.percentile(r, q[1]))) if len(r) > 5 else (np.nan, np.nan)
            res[nm]["boot_sd"] = float(r.std()) if len(r) > 5 else np.nan
    return res


def classify(res, tau_a, tau_b, tau_b_ord=None, a_key="a"):
    """Pre-specified decision rule. a_pos: CI lower > 0 and eps_a > tau_a (within-place compression: log-magnitude
    component). b_pos: CI lower > 0 and eps_b > tau_b (carry effect: place/format component; 'ordinal-like' if
    eps_b > tau_b_ord). Returns a verdict string."""
    a, b = res[a_key], res["b"]
    ap = np.isfinite(a["eps"]) and a["eps"] > tau_a and a.get("ci", (np.nan,))[0] > 0
    bp = np.isfinite(b["eps"]) and b["eps"] > tau_b and b.get("ci", (np.nan,))[0] > 0
    if ap and bp:
        return "log+place mixture"
    if ap:
        return "log magnitude, no place effect"
    if bp:
        if tau_b_ord is not None and b["eps"] > tau_b_ord:
            return "place-ordinal-like"
        return "place/format (non-magnitude)"
    return "neither: linear magnitude, or nothing beyond noise"
