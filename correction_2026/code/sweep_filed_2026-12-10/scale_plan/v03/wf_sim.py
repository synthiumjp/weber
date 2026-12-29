"""Weber-fraction (WF) arm, estimator + injection simulation + real data. All 999 items, 30 carriers, projected states from alpha_extract_dense.py.
WF(n) = sigma(n) / g(n),  sigma(n) = SD over carriers of the axis coordinate, g(n) = d mu / d ln n (mu(n) = carrier mean of the axis coordinate), so SD in number units = n * sigma / g and
WF = (SD in number units) / n.  [Equivalently WF = sigma / (n * d mu / dn).]  Scalar variability <=> WF constant <=> slope of ln WF on ln n is 0.
The axis is a ridge ln-probe trained on carrier-mean states of items OUTSIDE the item's fold (5 interleaved folds), so mu, sigma and g are measured on the same held-out items.
g = G mu with a fixed linear smoother G on the dense ln n grid (pre-registered set below).  Slope = weighted LS (weights 1/n, uniform in ln n) of ln WF on ln n over n >= NMIN; band = mean over the 4 layers.
usage:  wf_sim.py real CASE [R]        wf_sim.py sim CASE THETA NSIM SEED OUT.json [R] [NBOOT]"""
import os, sys, json, time
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from scipy import stats, interpolate
D = os.path.dirname(os.path.abspath(__file__))
LAMBDA = 1e-3; NF = 5
def load(case, R=150):
    z = np.load(f"{D}/alpha_dense/{case}_dense.npz"); Z = z["Zp"][..., :R].astype(np.float32); return Z, z["items"].astype(float)
# ---------------------------------------------------------------- smoothers: linear operators G (999 x 999) mapping mu(ln n) to g = d mu / d ln n
def ll_operator(x, h, deg=1):
    n = len(x); G = np.zeros((n, n))
    for i in range(n):
        dx = x - x[i]; w = np.exp(-0.5 * (dx / h) ** 2); B = np.vstack([dx ** k for k in range(deg + 1)]).T
        A = B.T @ (w[:, None] * B) + 1e-12 * np.eye(deg + 1); coef = np.linalg.solve(A, B.T * w)   # (deg+1, n)
        G[i] = coef[1]
    return G
def spline_operator(x, nk=6):
    t = np.concatenate([[x[0]] * 4, np.quantile(x, np.linspace(0, 1, nk + 2)[1:-1]), [x[-1]] * 4]); k = 3
    nb = len(t) - k - 1; B = np.zeros((len(x), nb)); dB = np.zeros((len(x), nb))
    for j in range(nb):
        c = np.zeros(nb); c[j] = 1; sp = interpolate.BSpline(t, c, k, extrapolate=False); B[:, j] = np.nan_to_num(sp(x)); dB[:, j] = np.nan_to_num(sp.derivative()(x))
    B[-1, -1] = 1.0
    return dB @ np.linalg.solve(B.T @ B + 1e-10 * np.eye(nb), B.T)
def operators(items):
    x = np.log(items); return {"LL0.30": ll_operator(x, 0.30), "LL0.20": ll_operator(x, 0.20), "LL0.50": ll_operator(x, 0.50), "LQ0.50": ll_operator(x, 0.50, 2), "SPL6": spline_operator(x, 6)}
PRIMARY = ("LL0.30", 10); NMINS = (10, 30)
# ---------------------------------------------------------------- estimator
def axis_coords(Z, items, drop=None):
    """Z (n, nc, L, r) -> P (n, nc', L) cross-fitted (over items) ln-probe coordinates. drop = index of a carrier left out (jackknife): the probe is trained on the mean of the other carriers and
    the returned P has that carrier removed. Gram matrices are built once per layer and fold sets are obtained by subtraction."""
    n, nc, L, r = Z.shape; ln = np.log(items); fold = np.arange(n) % NF
    keep = np.array([c for c in range(nc) if c != drop]) if drop is not None else np.arange(nc); P = np.zeros((n, len(keep), L))
    for l in range(L):
        Zl = np.ascontiguousarray(Z[:, :, l, :]); Zk = Zl[:, keep]; Cm = Zk.mean(1).astype(np.float64)                     # (n, r)
        Gall = Cm.T @ Cm; sall = Cm.sum(0); xy_all = Cm.T @ ln; sy_all = ln.sum()
        for f in range(NF):
            te = fold == f; Ct = Cm[te]; nt = n - te.sum()
            Gf = Ct.T @ Ct; sf = Ct.sum(0); G_T = Gall - Gf; s_T = sall - sf; mu = s_T / nt
            A = G_T - nt * np.outer(mu, mu); yT = ln[~te]; xy = (xy_all - Ct.T @ ln[te]) - mu * (sy_all - ln[te].sum())
            lam = LAMBDA * np.trace(A) / A.shape[0]; w = np.linalg.solve(A + lam * np.eye(A.shape[0]), xy); w /= np.linalg.norm(w)
            P[te, :, l] = (Zk[te].astype(np.float64) - mu) @ w
    return P
def slopes_from_P(P, items, ops, cfgs=None):
    """P (n, nc, L) -> dict cfg -> band-mean slope of ln WF on ln n (and diagnostics for the primary)."""
    ln = np.log(items); mu = P.mean(1); sg = P.std(1, ddof=1); out = {}
    for name, G in ops.items():
        g = G @ mu                                       # (n, L)
        for nmin in NMINS:
            m = items >= nmin; sl = []
            for l in range(P.shape[2]):
                ok = m & (g[:, l] > 0.1 * np.median(g[m, l])) & (sg[:, l] > 0)
                x = ln[ok]; y = np.log(sg[ok, l] / g[ok, l]); w = 1.0 / items[ok]; xb = np.sum(w * x) / w.sum(); yb = np.sum(w * y) / w.sum()
                sl.append(np.sum(w * (x - xb) * (y - yb)) / np.sum(w * (x - xb) ** 2))
            out[f"{name}|{nmin}"] = float(np.mean(sl))
    return out
def estimate(Z, items, ops, drop=None):
    return slopes_from_P(axis_coords(Z, items, drop), items, ops)
def jackknife(Z, items, ops):
    nc = Z.shape[1]; th = estimate(Z, items, ops); js = [estimate(Z, items, ops, drop=j) for j in range(nc)]; keys = list(th)
    J = np.array([[j[k] for k in keys] for j in js]); se = np.sqrt((nc - 1) / nc * ((J - J.mean(0)) ** 2).sum(0)); return th, dict(zip(keys, se.tolist()))
def boot(Z, items, ops, B, rng):
    nc = Z.shape[1]; keys = None; V = []
    for _ in range(B):
        e = estimate(Z[:, rng.integers(0, nc, nc)], items, ops); keys = list(e); V.append([e[k] for k in keys])
    return dict(zip(keys, np.std(np.array(V), 0, ddof=1).tolist()))
# ---------------------------------------------------------------- injection
def inject_base(Z, items, ops, theta):
    """Axis-only rescale of the residuals so that sigma(n) = kappa * g_real(n) * (n / nref)^theta, g_real = primary smoother applied to the real mean coordinate. Returns C (n, L, r), R' (n, nc, L, r), W (L, r)."""
    n, nc, L, r = Z.shape; C = Z.mean(1); R = Z - C[:, None]; G = ops[PRIMARY[0]]; ln = np.log(items); m = items >= PRIMARY[1]; Rp = R.copy(); W = np.zeros((L, r))
    for l in range(L):
        X = C[:, l] - C[:, l].mean(0); y = ln - ln.mean(); A = X.T @ X; lam = LAMBDA * np.trace(A) / A.shape[0]; w = np.linalg.solve(A + lam * np.eye(A.shape[0]), X.T @ y); w /= np.linalg.norm(w); W[l] = w
        a = R[:, :, l] @ w; s_real = a.std(1, ddof=1); g = G @ (X @ w); tgt = np.maximum(g, 1e-9) * (items / 27.0) ** theta; tgt = tgt * (s_real[m].mean() / tgt[m].mean()); f = tgt / s_real
        Rp[:, :, l] = R[:, :, l] + ((f[:, None] - 1) * a)[..., None] * w[None, None]
    return C, Rp, W
def remix_shared(Rp, rng):
    nc = Rp.shape[1]; g = rng.standard_normal((nc, nc)); Y = np.einsum("ij,njlk->nilk", g, Rp) / np.sqrt(nc - 1.0); return Y - Y.mean(1, keepdims=True)
if __name__ == "__main__":
    mode = sys.argv[1]; case = sys.argv[2]
    if mode == "real":
        R = int(sys.argv[3]) if len(sys.argv) > 3 else 150; Z, items = load(case, R); ops = operators(items); rng = np.random.default_rng(1)
        t0 = time.time(); th, se = jackknife(Z, items, ops); sb = boot(Z, items, ops, 100, rng)
        print(case, "R", R, "primary", round(th["LL0.30|10"], 4), "jack", round(se["LL0.30|10"], 4), "boot", round(sb["LL0.30|10"], 4), round(time.time() - t0), "s", flush=True)
        json.dump(dict(case=case, R=R, est=th, jack=se, boot=sb), open(f"{D}/out/wf_real_{case}_R{R}.json", "w"), indent=1)
    else:
        theta = float(sys.argv[3]); nsim = int(sys.argv[4]); seed = int(sys.argv[5]); outp = sys.argv[6]; R = int(sys.argv[7]) if len(sys.argv) > 7 else 150; NB = int(sys.argv[8]) if len(sys.argv) > 8 else 0
        Z, items = load(case, R); ops = operators(items); C, Rp, W = inject_base(Z, items, ops, theta); rng = np.random.default_rng(seed); res = []; t0 = time.time()
        for s in range(nsim):
            Y = C[:, None] + remix_shared(Rp, rng); th, se = jackknife(Y, items, ops); row = dict(est=th, jack=se)
            if s < NB: row["boot"] = boot(Y, items, ops, 30, rng)
            res.append(row)
        json.dump(dict(case=case, theta=theta, nsim=nsim, seed=seed, R=R, secs=time.time() - t0, rows=res), open(outp, "w")); print(case, theta, "done", round(time.time() - t0), flush=True)
