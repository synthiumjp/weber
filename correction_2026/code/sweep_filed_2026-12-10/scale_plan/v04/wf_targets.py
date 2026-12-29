"""v0.4 REGISTERED descriptive WF arm (descriptive; no equivalence claim). Derived from review_v03/wf_target.py (sha256 adbed6bf...), changes only: sys.path is relative to this file;
the held-out r2 floor R2_FLOOR = 0.90 is applied per target (cell x target with band-mean held-out r2 below the floor is flagged reported=False and not reported); the decoder-free total-residual slope now also gets a delete-one-carrier jackknife SE and a carrier-bootstrap SE.
Original docstring: WF estimator of scale_plan/v03/wf_sim.py with ONLY the probe target changed (ln n -> sqrt n, n).
Everything else (folds, ridge, rank, smoothers, WLS weights, n>=10, g filter, jackknife, bootstrap) is imported unchanged.
usage: wf_target.py NPZ TAG OUT.json [R=100] [NBOOT=100]"""
import os, sys, json, time
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "v03"))
R2_FLOOR = 0.90  # registered: band-mean held-out r2 of the axis mean against its probe target; below it the cell x target is "no axis" and is not reported
import wf_sim as W
TARGETS = {"ln": np.log, "sqrt": np.sqrt, "lin": lambda x: x}
def axis_coords_t(Z, items, tfun, drop=None):
    # copy of wf_sim.axis_coords with ln replaced by tfun(items); nothing else changed
    n, nc, L, r = Z.shape; ln = tfun(items); fold = np.arange(n) % W.NF
    keep = np.array([c for c in range(nc) if c != drop]) if drop is not None else np.arange(nc); P = np.zeros((n, len(keep), L))
    for l in range(L):
        Zl = np.ascontiguousarray(Z[:, :, l, :]); Zk = Zl[:, keep]; Cm = Zk.mean(1).astype(np.float64)
        Gall = Cm.T @ Cm; sall = Cm.sum(0); xy_all = Cm.T @ ln; sy_all = ln.sum()
        for f in range(W.NF):
            te = fold == f; Ct = Cm[te]; nt = n - te.sum()
            Gf = Ct.T @ Ct; sf = Ct.sum(0); G_T = Gall - Gf; s_T = sall - sf; mu = s_T / nt
            A = G_T - nt * np.outer(mu, mu); xy = (xy_all - Ct.T @ ln[te]) - mu * (sy_all - ln[te].sum())
            lam = W.LAMBDA * np.trace(A) / A.shape[0]; w = np.linalg.solve(A + lam * np.eye(A.shape[0]), xy); w /= np.linalg.norm(w)
            P[te, :, l] = (Zk[te].astype(np.float64) - mu) @ w
    return P
def wls(x, y, w):
    xb = np.sum(w * x) / w.sum(); yb = np.sum(w * y) / w.sum(); return np.sum(w * (x - xb) * (y - yb)) / np.sum(w * (x - xb) ** 2)
def diag(P, items, ops, tfun):
    """decomposition for the primary config: slope of ln sigma, slope of ln g, dropped share, held-out r2 of mu vs target; also slope without the relative g filter (g>0 only)."""
    ln = np.log(items); mu = P.mean(1); sg = P.std(1, ddof=1); G = ops["LL0.30"]; g = G @ mu; m = items >= 10; o = dict(s_sig=[], s_g=[], drop=[], r2=[], wf_nofilt=[], neg=[])
    for l in range(P.shape[2]):
        ok = m & (g[:, l] > 0.1 * np.median(g[m, l])) & (sg[:, l] > 0); w = 1 / items[ok]
        o["s_sig"].append(wls(ln[ok], np.log(sg[ok, l]), w)); o["s_g"].append(wls(ln[ok], np.log(g[ok, l]), w)); o["drop"].append(1 - ok.sum() / m.sum())
        o["r2"].append(np.corrcoef(mu[:, l], tfun(items))[0, 1] ** 2)
        ok2 = m & (g[:, l] > 0) & (sg[:, l] > 0); o["neg"].append(1 - ok2.sum() / m.sum()); o["wf_nofilt"].append(wls(ln[ok2], np.log(sg[ok2, l] / g[ok2, l]), 1 / items[ok2]))
    return {k: float(np.mean(v)) for k, v in o.items()}
if __name__ == "__main__":
    npz, tag, outp = sys.argv[1:4]; R = int(sys.argv[4]) if len(sys.argv) > 4 else 100; NB = int(sys.argv[5]) if len(sys.argv) > 5 else 100
    z = np.load(npz); Z = z["Zp"][..., :R].astype(np.float32); items = z["items"].astype(float); ops = W.operators(items); res = dict(tag=tag, R=R, shape=list(Z.shape))
    # full-space (projected, R dims) residual dispersion vs n: decoder-free homoscedasticity check
    ln = np.log(items); m = items >= 10
    def tot_slope(ZZ):  # band-mean slope of ln(total across-carrier residual SD) on ln n; no probe, no target
        tt = []
        for l in range(ZZ.shape[2]):
            Rr = ZZ[:, :, l] - ZZ[:, :, l].mean(1, keepdims=True); s = np.sqrt((Rr.astype(np.float64) ** 2).sum((1, 2)) / (ZZ.shape[1] - 1)); tt.append(wls(ln[m], np.log(s[m]), 1 / items[m]))
        return float(np.mean(tt))
    nc0 = Z.shape[1]; res["slope_ln_total_resid_sd"] = tot_slope(Z)
    jt = np.array([tot_slope(Z[:, [c for c in range(nc0) if c != j]]) for j in range(nc0)]); res["total_resid_jack_se"] = float(np.sqrt((nc0 - 1) / nc0 * ((jt - jt.mean()) ** 2).sum()))
    rngt = np.random.default_rng(2); bt = np.array([tot_slope(Z[:, rngt.integers(0, nc0, nc0)]) for _ in range(NB)]) if NB else np.array([np.nan, np.nan]); res["total_resid_boot_se"] = float(bt.std(ddof=1))
    print(tag, "decoder-free total-residual slope %.4f jack SE %.4f boot SE %.4f" % (res["slope_ln_total_resid_sd"], res["total_resid_jack_se"], res["total_resid_boot_se"]), flush=True)
    for tn, tf in TARGETS.items():
        t0 = time.time(); nc = Z.shape[1]
        est = lambda ZZ, drop=None: W.slopes_from_P(axis_coords_t(ZZ, items, tf, drop), items, ops)
        P = axis_coords_t(Z, items, tf); th = W.slopes_from_P(P, items, ops); dg = diag(P, items, ops, tf)
        js = [est(Z, j) for j in range(nc)]; keys = list(th); J = np.array([[j[k] for k in keys] for j in js]); jse = dict(zip(keys, np.sqrt((nc - 1) / nc * ((J - J.mean(0)) ** 2).sum(0)).tolist()))
        rng = np.random.default_rng(1); V = np.array([[est(Z[:, rng.integers(0, nc, nc)])[k] for k in keys] for _ in range(NB)]); bse = dict(zip(keys, V.std(0, ddof=1).tolist())) if NB else {}
        dg["reported"] = bool(dg["r2"] >= R2_FLOOR); res[tn] = dict(est=th, jack=jse, boot=bse, diag=dg)
        print(tag, tn, "primary %.3f jack %.3f boot %.3f | n>=30 %.3f | s_sig %.3f s_g %.3f drop %.2f r2 %.3f nofilt %.3f | %ds" % (th["LL0.30|10"], jse["LL0.30|10"], bse.get("LL0.30|10", float("nan")), th["LL0.30|30"], dg["s_sig"], dg["s_g"], dg["drop"], dg["r2"], dg["wf_nofilt"], time.time() - t0), flush=True)
    json.dump(res, open(outp, "w"), indent=1)
