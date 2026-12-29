"""Amplitude- and roundness-controlled versions of the H1 tests (validation v5).

Context (REVIEW_fable_prereg M1): the matched-place statistic eps_a reads ANY item gain that falls with n as 'log magnitude', and the carry
statistic eps_b reads round-number distinctness as 'place'. This module adds
  * item power s_i = |mu_i - mean mu|^2 from the cross-validated, double-centred cross-Gram, with jackknife noise variances and an
    empirical-Bayes shrinkage (`item_power`);
  * amplitude-controlled eps_a (`eps_a_ctrl`): the within-stratum slope of d^2 on |d ln n| after partialling out the pair's item power
    s_i + s_j (modes 'cov' common slope, 'covc' slope per place x length class, 'covs' slope per stratum, 'ratio' d^2/(s_i+s_j));
    mode 'raw' is the old statistic;
  * the round-matched carry contrast `eps_c` (d2(r-1,r) - d2(r,r+1), both pairs contain the round number r);
  * per-layer normalisation of band distance matrices (`band_mean_normalised`, study1 compatible).
The old functions in matched.py are unchanged.
"""
from __future__ import annotations
import numpy as np
from .matched import get_design, mean_pair_d2


# ------------------------------------------------------------------ cross-Gram, centred, item power
def cv_gram(cv, m=None):
    """Double-centred cross-validated Gram C (n, n) of a CVDist (E[C_ij] = <mu_i - mean mu, mu_j - mean mu>)."""
    C = cv.cross_gram(m)
    C = C - C.mean(0, keepdims=True)
    C = C - C.mean(1, keepdims=True)
    return C


def D_from_C(C):
    s = np.diag(C)
    D = s[:, None] + s[None, :] - 2 * C
    np.fill_diagonal(D, 0)
    return D


def power_jackknife_var(cv, G=6, seed=0):
    """Delete-a-group jackknife variance of the item power s_i (diag of the item-centred cross-Gram). Only diagonals are formed:
    s_i^(-g) = (|sum_{s not in g} xc_si|^2 - sum_{s not in g} |xc_si|^2) / (m (m - 1)), xc = context-wise item-centred states."""
    c, n, _ = cv.X.shape
    rng = np.random.default_rng(seed)
    gid = np.empty(c, int)
    for k, g in enumerate(np.array_split(rng.permutation(c), G)):
        gid[g] = k
    P = np.zeros(cv.X.shape[1:], np.float64)
    Gs = np.zeros((G,) + cv.X.shape[1:], np.float32)
    q = np.zeros((G, n))
    cnt = np.bincount(gid, minlength=G)
    for s_ in range(c):
        xc = cv.X[s_] - cv.X[s_].mean(0)
        Gs[gid[s_]] += xc
        q[gid[s_]] += np.einsum("ij,ij->i", xc, xc, dtype=np.float64)
    P = Gs.sum(0, dtype=np.float64)
    S = []
    for k in range(G):
        tot = P - Gs[k]
        m = c - cnt[k]
        S.append((np.einsum("ij,ij->i", tot, tot) - (q.sum(0) - q[k])) / (m * (m - 1)))
    S = np.array(S)
    return (G - 1) / G * ((S - S.mean(0)) ** 2).sum(0)


def shrink_power(s, v, floor_frac=0.02):
    """Empirical-Bayes shrinkage of noisy item power toward the grand mean; clipped below at floor_frac * mean."""
    mbar = s.mean()
    tau2 = max(float(s.var() - v.mean()), 1e-12 * mbar ** 2)
    lam = tau2 / (tau2 + v)
    sh = mbar + lam * (s - mbar)
    return np.maximum(sh, floor_frac * mbar)


def item_power(cv, C=None, shrink=True, v=None):
    C = cv_gram(cv) if C is None else C
    s = np.diag(C).copy()
    if not shrink:
        return s
    v = power_jackknife_var(cv) if v is None else v
    return shrink_power(s, v)


# ------------------------------------------------------------------ amplitude-controlled eps_a
class _CtrlCache:
    pass


def _prep(M):
    if getattr(M, "_ctrl", None) is None:
        c = _CtrlCache()
        i, j = M.i[M.keep], M.j[M.keep]
        c.i, c.j = i, j
        c.cls = M.place[M.keep] * 10 + M.nd[M.keep]
        _, c.cls = np.unique(c.cls, return_inverse=True)
        c.ncls = int(c.cls.max()) + 1
        M._ctrl = c
    return M._ctrl


def _grp_mean(v, g, cnt):
    return (np.bincount(g, v) / cnt)[g]


def _resid_on(y, z, g, ng):
    """Residual of y on z with a separate slope per group g (after the caller has group-demeaned both)."""
    zz = np.bincount(g, z * z, minlength=ng)
    zy = np.bincount(g, z * y, minlength=ng)
    b = np.where(zz > 1e-30, zy / np.maximum(zz, 1e-30), 0.0)
    return y - b[g] * z


def _fe_design(M):
    """Item + stratum fixed-effects projection for the kept matched pairs (cached on M): residual of v = v - A (A'A)^+ A' v."""
    c = _prep(M)
    if getattr(c, "fe", None) is None:
        import scipy.sparse as sp
        m = len(c.i)
        rows = np.arange(m)
        A = sp.hstack([sp.csr_matrix((np.ones(m), (rows, c.i)), shape=(m, M.n)) + sp.csr_matrix((np.ones(m), (rows, c.j)), shape=(m, M.n)),
                       sp.csr_matrix((np.ones(m), (rows, M.sid)), shape=(m, M.ns))]).tocsr()
        c.fe = (A, np.linalg.pinv((A.T @ A).toarray(), hermitian=True))
    return c.fe


def _fe_resid(M, v):
    A, Ninv = _fe_design(M)
    return v - A @ (Ninv @ (A.T @ v))


def eps_a_ctrl(D, M, s=None, mode="cov", ybar=None, min_stratum=8):
    """Amplitude-controlled within-place compression statistic. `M` = pair design (strata = place x exact digit pair x length).
    s: item power (shrunken) needed for every mode except 'raw'. Returns dict(eps, beta, ...)."""
    if M.ns == 0 or M.sxx <= 0:
        return dict(eps=np.nan, beta=np.nan)
    c = _prep(M)
    ybar0 = mean_pair_d2(D) if ybar is None else ybar
    y = D[c.i, c.j]
    x = M.xt
    cnt = M.cnt
    sid = M.sid
    if mode == "raw":
        yy = y - _grp_mean(y, sid, cnt)
        beta = float((x * yy).sum() / M.sxx)
        return dict(eps=beta * M.sd_w / ybar0, beta=beta)
    if mode in ("fe", "fe2"):                                  # item (a_i^2 + a_j^2) AND stratum fixed effects; x = |d ln n| (fe) or its square (fe2)
        xx = x if mode == "fe" else M.dln_k ** 2
        yr = _fe_resid(M, y)
        xr = _fe_resid(M, xx)
        sxx = float(xr @ xr)
        if sxx <= 0:
            return dict(eps=np.nan, beta=np.nan)
        beta = float((xr @ yr) / sxx)
        sd = M.sd_w if mode == "fe" else float(np.sqrt(((xx - _grp_mean(xx, sid, cnt)) ** 2).mean()))
        return dict(eps=beta * sd / ybar0, beta=beta)
    zi = s[c.i] + s[c.j]
    if mode == "ratio":
        den = zi
        y = y / den
        ybar0 = float(np.mean(D[np.triu_indices_from(D, 1)] / (s[:, None] + s[None, :])[np.triu_indices_from(D, 1)]))
        yy = y - _grp_mean(y, sid, cnt)
        beta = float((x * yy).sum() / M.sxx)
        return dict(eps=beta * M.sd_w / ybar0, beta=beta)
    yy = y - _grp_mean(y, sid, cnt)
    zz = zi - _grp_mean(zi, sid, cnt)
    if mode == "cov":                                          # one common slope on z
        zz2 = float(zz @ zz)
        yr = yy - zz * (zz @ yy) / zz2
        xr = x - zz * (zz @ x) / zz2
    elif mode == "covc":                                       # slope per place x length class (stratum demeaning first)
        yr = _resid_on(yy, zz, c.cls, c.ncls)
        xr = _resid_on(x, zz, c.cls, c.ncls)
    elif mode == "covs":                                       # slope per stratum (strata with >= min_stratum pairs; others common slope)
        big = cnt[sid] >= min_stratum
        yr = np.where(big, _resid_on(yy, zz, sid, M.ns), 0.0)
        xr = np.where(big, _resid_on(x, zz, sid, M.ns), 0.0)
        sm = ~big
        if sm.any() and (zz[sm] @ zz[sm]) > 0:
            z2 = float(zz[sm] @ zz[sm])
            yr[sm] = yy[sm] - zz[sm] * (zz[sm] @ yy[sm]) / z2
            xr[sm] = x[sm] - zz[sm] * (zz[sm] @ x[sm]) / z2
    elif mode in ("covg", "covgc"):                            # z1 = s_i + s_j common slope; z2 = sqrt(s_i s_j) slope per stratum / per class
        z2 = np.sqrt(np.maximum(s[c.i], 0) * np.maximum(s[c.j], 0))
        z2 = z2 - _grp_mean(z2, sid, cnt)
        # first: common slope on z1 (as in 'cov'), then per-group slope on z2
        zz2 = float(zz @ zz)
        yr0 = yy - zz * (zz @ yy) / zz2
        xr0 = x - zz * (zz @ x) / zz2
        z2r = z2 - zz * (zz @ z2) / zz2
        g, ng = (sid, M.ns) if mode == "covg" else (c.cls, c.ncls)
        big = (cnt[sid] >= min_stratum) if mode == "covg" else np.ones(len(sid), bool)
        yr = np.where(big, _resid_on(yr0, z2r, g, ng), yr0)
        xr = np.where(big, _resid_on(xr0, z2r, g, ng), xr0)
    else:
        raise ValueError(mode)
    sxx = float(xr @ xr)
    if sxx <= 0:
        return dict(eps=np.nan, beta=np.nan)
    beta = float((xr @ yr) / sxx)
    return dict(eps=beta * M.sd_w / ybar0, beta=beta)


# ------------------------------------------------------------------ round-matched carry contrast
def round_pairs(nums, lo=100):
    """Index arrays (a, r, b) of the grid positions of r-1, r, r+1 for round r (r % 10 == 0, r - 1 >= lo) and the carry level
    (1 = tens carry, 2 = hundreds carry). Needs consecutive integers around r (dense grid)."""
    nums = np.asarray(nums).astype(int)
    idx = {int(v): t for t, v in enumerate(nums)}
    A, R, B, L = [], [], [], []
    for r in nums:
        r = int(r)
        if r % 10 or r - 1 < lo or (r - 1) not in idx or (r + 1) not in idx:
            continue
        A.append(idx[r - 1]); R.append(idx[r]); B.append(idx[r + 1]); L.append(2 if r % 100 == 0 else 1)
    return np.array(A, int), np.array(R, int), np.array(B, int), np.array(L, int)


_RP = {}


def eps_c(D, nums, ybar=None, lo=100, levels=(1, 2)):
    """Round-matched carry contrast: mean over round r of [d2(r-1, r) - d2(r, r+1)] / mean pair d2. Both pairs contain r, so a
    round-number gain (extra distinctness of r) cancels; a place code predicts a positive value (the first pair changes two or more
    places), a magnitude code about 0. Reports the pooled value and eps_c_L{level}."""
    key = (tuple(np.asarray(nums).astype(int).tolist()), lo)
    if key not in _RP:
        _RP.clear()
        _RP[key] = round_pairs(nums, lo)
    a, r, b, L = _RP[key]
    ybar = mean_pair_d2(D) if ybar is None else ybar
    sel = np.isin(L, levels)
    if not sel.any():
        return dict(eps=np.nan, n_round=0)
    diff = D[a[sel], r[sel]] - D[r[sel], b[sel]]
    out = dict(eps=float(diff.mean() / ybar), n_round=int(sel.sum()))
    for lv in np.unique(L):
        m = L[sel] == lv
        if m.any():
            out[f"eps_L{lv}"] = float(diff[m].mean() / ybar)
    return out


# ------------------------------------------------------------------ per-layer normalised band mean (M4)
def layer_scale(D, how="mean_d2", s=None):
    """Scale of one layer's distance matrix: 'mean_d2' (mean pair d2; default) or 'median_power' (median item power s_i)."""
    if how == "mean_d2":
        return mean_pair_d2(D)
    if how == "median_power":
        return float(np.median(s))
    raise ValueError(how)


def check_scale(s, layer=None, readout=None):
    """Hard abort if a layer scale cannot be used to normalise (<= 0 or non-finite). PREREG A13: e.g. layer 0 at R2 has a constant readout token,
    so all states are identical, D = 0 and the scale is 0 -> not identifiable. No silent skipping."""
    s = float(s)
    if not np.isfinite(s) or s <= 0:
        where = "layer " + ("?" if layer is None else str(layer)) + (f" at {readout}" if readout else "")
        raise ValueError(f"{where} has zero or non-finite scale ({s!r}; constant readout token?) - this layer is not identifiable; see PREREG A13")
    return s


def band_mean_normalised(Ds, how="mean_d2"):
    """Mean of per-layer distance matrices after dividing each by its layer scale. Returns (D_band, scales). Ds: list of (n, n)."""
    sc = [check_scale(layer_scale(D, how), layer=i) for i, D in enumerate(Ds)]
    return sum(D / s for D, s in zip(Ds, sc)) / len(Ds), np.array(sc)


class BandAccumulator:
    """Streaming per-layer-normalised band mean, drop-in for study1/analyze.py::band_distances (which streams layers and keeps a running sum
    of D and of the B bootstrap matrices). Each layer's D (and its bootstrap matrices) is divided by the layer scale (mean pair d2 of the
    POINT-ESTIMATE D of that layer; the same scale is used for its bootstrap matrices) before it is added, so the band is the mean of
    scale-free layer matrices and no layer dominates because its residual stream is larger.
        acc = BandAccumulator(n, B);  for each layer: acc.add(D_l, Dm_l_or_None);  D_band, Dm_band, scales = acc.result()
    """

    def __init__(self, n, B=0, how="mean_d2"):
        self.how = how
        self.Dsum = np.zeros((n, n))
        self.Dm = np.zeros((B, n, n), np.float32) if B else None
        self.scales, self.L = [], 0

    def add(self, D, Dm=None, layer=None, readout=None):
        s = check_scale(layer_scale(D, self.how, s=power_from_D(D) if self.how == "median_power" else None),
                        layer=self.L if layer is None else layer, readout=readout)
        self.Dsum += D / s
        if self.Dm is not None and Dm is not None:
            self.Dm += (np.asarray(Dm) / s).astype(np.float32)
        self.scales.append(s)
        self.L += 1

    def result(self):
        return self.Dsum / self.L, (self.Dm / self.L if self.Dm is not None else None), np.array(self.scales)


def power_from_D(D):
    """Item power s_i = |mu_i - mean mu|^2 recovered from a squared-distance matrix: rowmean_i(D) - (1/2) mean(D). Exact for Euclidean D
    (also for the cross-validated D, which is a difference of Gram entries), so the band-level power needs no extra pass over the states."""
    return D.mean(1) - 0.5 * D.mean()


# ------------------------------------------------------------------ v6: sign-flip (permutation) test for the round-matched carry contrast
def eps_c_diffs(D, nums, ybar=None, lo=100, levels=(1, 2)):
    """Per-round contrasts delta_r = [d2(r-1, r) - d2(r, r+1)] / mean pair d2 (the terms whose mean is eps_c) and their carry levels."""
    key = (tuple(np.asarray(nums).astype(int).tolist()), lo)
    if key not in _RP:
        _RP.clear()
        _RP[key] = round_pairs(nums, lo)
    a, r, b, L = _RP[key]
    ybar = mean_pair_d2(D) if ybar is None else ybar
    sel = np.isin(L, levels)
    return (D[a[sel], r[sel]] - D[r[sel], b[sel]]) / ybar, L[sel]


def signflip_p(delta, n_flip=2000, seed=0):
    """One-sided sign-flip p-value for mean(delta) > 0 (null: each round-number contrast is symmetric about 0, as for a magnitude code or a
    round-number gain, which enter both pairs): (1 + #{flipped mean >= observed}) / (1 + n_flip). Exact in the limit of independent symmetric terms."""
    delta = np.asarray(delta, float)
    rng = np.random.default_rng(seed)
    S = rng.integers(0, 2, size=(n_flip, len(delta))).astype(np.int8) * 2 - 1
    null = (S @ delta) / len(delta)
    return float((1 + (null >= delta.mean() - 1e-15).sum()) / (1 + n_flip))
