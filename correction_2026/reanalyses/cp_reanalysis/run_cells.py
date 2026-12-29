"""Per (condition, model) cell analysis: A replication, C cv distances, D regression, E contrasts.
One npz loaded at a time. Usage: run_cells.py [cond model] ; default = all."""
import sys, json, time
sys.path.insert(0, "<CONSOLIDATED>/reviews/cp_reanalysis")
import numpy as np
from scipy import stats
from scipy.spatial.distance import pdist, squareform
import common as C

NPERM = 2000
SEED = 20260327


def spearman(x, y):
    return float(stats.spearmanr(x, y)[0])


# ---------------------------------------------------------------- A
def stored_rhos(cond, model):
    try:
        if cond in ("decade_10", "control_15"):
            d = json.load(open(C.RES / model / f"m3_results_{model}.json"))[cond]["rsa_results"]
            return {"layers": {k: d[k]["rho"] for k in ("continuous", "cp_additive") if k in d}}
        if cond.startswith("nonce"):
            d = json.load(open(C.RES / model / f"m3_nonce_analysis_{cond}_{model}.json"))["rsa_results"]
            return {"layers": {k: d[k]["rho"] for k in ("continuous", "cp_additive") if k in d}}
        fn = "analysis_100_boundary_summary.json" if cond in ("decade_100", "control_150") else "analysis_temperature_summary.json"
        for r in json.load(open(C.RES / fn)):
            if r["model"] == model and r["condition"] == cond:
                return {"adv": r["cp_advantage"], "wins": r["cp_wins"], "n_primary": r["n_primary"]}
    except Exception as e:
        return {"error": str(e)}
    return {"error": "no stored result"}


def rsa_layers(rdms, theo, iu):
    cont = theo["continuous"][iu]; cp = theo["cp_additive"][iu]
    rc = [spearman(r[iu], cont) for r in rdms]
    rp = [spearman(r[iu], cp) for r in rdms]
    return np.array(rc), np.array(rp)


# ---------------------------------------------------------------- D
def build_design(cond, feats, theo):
    n = len(feats["values"]); iu = C.pair_idx(n)
    v = np.array(feats["values"], dtype=float)
    cols = {}; notes = []
    if cond in C.NUMERIC_BUILD:
        cols["dlog"] = theo["continuous"][iu]
    elif cond.startswith("temp"):
        cols["dlog"] = theo["continuous_log"][iu]
    cols["dcat"] = theo["categorical"][iu]
    if not feats["is_nonce"]:
        nd = feats["ndigits"]
        lenpair = (nd[:, None] != nd[None, :]).astype(float)[iu]
        if lenpair.std() > 0:
            if np.array_equal(lenpair, cols["dcat"]):
                notes.append("digit-length RDM identical to category RDM (length predictor not entered separately)")
            else:
                cols["dlen"] = lenpair
        ld = feats["lastdigit"]
        cols["dlast"] = (ld[:, None] != ld[None, :]).astype(float)[iu]
        r = feats["round"]
        cols["round_n"] = (r[:, None] + r[None, :]).astype(float)[iu]
    cols["dlin"] = np.abs(v[:, None] - v[None, :])[iu]
    names = list(cols)
    return names, np.column_stack([cols[k] for k in names]), notes


def zs(X):
    s = X.std(0).copy(); s[s == 0] = 1
    return (X - X.mean(0)) / s


def ols(Z, y):
    A = np.column_stack([np.ones(len(y)), Z])
    beta = np.linalg.lstsq(A, y, rcond=None)[0]
    res = y - A @ beta
    return beta, float(res @ res)


def fit_stats(Z, y, names):
    sst = float(((y - y.mean()) ** 2).sum())
    beta, sse = ols(Z, y)
    part = {}; uniq = {}
    for k, nm in enumerate(names):
        Zr = np.delete(Z, k, axis=1)
        sser = ols(Zr, y)[1] if Zr.shape[1] else sst
        part[nm] = (sser - sse) / sser if sser > 0 else float("nan")
        uniq[nm] = (sser - sse) / sst
    return beta[1:], 1 - sse / sst, part, uniq


def vif(Z):
    out = []
    for k in range(Z.shape[1]):
        o = np.delete(Z, k, axis=1)
        if o.shape[1] == 0: out.append(1.0); continue
        A = np.column_stack([np.ones(len(Z)), o])
        b = np.linalg.lstsq(A, Z[:, k], rcond=None)[0]
        res = Z[:, k] - A @ b
        r2 = 1 - (res @ res) / ((Z[:, k] - Z[:, k].mean()) ** 2).sum()
        out.append(float(1 / (1 - r2)) if r2 < 1 - 1e-10 else float("inf"))
    return out


def alias_check(Z, names):
    A = np.column_stack([np.ones(len(Z)), Z])
    u, s, vt = np.linalg.svd(A, full_matrices=False)
    tol = s.max() * max(A.shape) * np.finfo(float).eps * 100
    rank = int((s > tol).sum())
    alias = []
    for kk in range(rank, A.shape[1]):
        alias.append({nm: round(float(w), 3) for nm, w in zip(["intercept"] + names, vt[kk]) if abs(w) > 0.1})
    return rank, A.shape[1], alias


def fit_fast(Z, y, ci):
    A = np.column_stack([np.ones(len(y)), Z])
    beta = np.linalg.lstsq(A, y, rcond=None)[0]
    res = y - A @ beta; sse = res @ res
    sst = ((y - y.mean()) ** 2).sum()
    Ar = np.delete(A, ci + 1, axis=1)
    br = np.linalg.lstsq(Ar, y, rcond=None)[0]; rr = y - Ar @ br
    return beta[ci + 1], 1 - sse / sst, (rr @ rr - sse) / sst


def regress_block(y, X, names, iu, n, rng, cat_item, nperm=NPERM):
    const = [k for k in range(X.shape[1]) if X[:, k].std() == 0]
    out = {"constant_dropped": [names[k] for k in const]}
    X = np.delete(X, const, axis=1); names = [nm for k, nm in enumerate(names) if k not in const]
    Z = zs(X)
    rank, ncol, alias = alias_check(Z, names)
    out.update({"names": names, "rank": rank, "ncol": ncol, "alias": alias})
    if alias:
        keep = list(range(len(names)))
        while True:
            r, nc, _ = alias_check(Z[:, keep], [names[k] for k in keep])
            if r == nc: break
            keep.pop(-1 if names[keep[-1]] != "dcat" else -2)
        out["dropped_due_to_alias"] = [names[k] for k in range(len(names)) if k not in keep]
        names = [names[k] for k in keep]; Z = Z[:, keep]
    out["vif"] = dict(zip(names, vif(Z)))
    beta, r2, part, uniq = fit_stats(Z, y, names)
    out.update({"fit_names": names, "beta": dict(zip(names, map(float, beta))), "r2": float(r2),
                "partial_r2": {k: float(x) for k, x in part.items()}, "unique_r2": {k: float(x) for k, x in uniq.items()}})
    ci = names.index("dcat")
    obs_cb, obs_cu = beta[ci], uniq["dcat"]
    Y = np.zeros((n, n)); Y[iu] = y; Y = Y + Y.T
    cnt = np.zeros(3)
    for _ in range(nperm):
        p = rng.permutation(n)
        b_, r2p, up = fit_fast(Z, Y[np.ix_(p, p)][iu], ci)
        cnt += [r2p >= r2, b_ >= obs_cb, up >= obs_cu]
    out["perm_response"] = {"p_r2": float((cnt[0] + 1) / (nperm + 1)), "p_catbeta_ge": float((cnt[1] + 1) / (nperm + 1)),
                            "p_cat_unique_ge": float((cnt[2] + 1) / (nperm + 1)), "nperm": nperm}
    c1 = c2 = 0
    for _ in range(nperm):
        p = rng.permutation(n); cp_ = cat_item[p]
        col = (cp_[:, None] != cp_[None, :]).astype(float)[iu]
        if col.std() == 0:
            continue
        Zp = Z.copy(); Zp[:, ci] = (col - col.mean()) / col.std()
        b_, _, up = fit_fast(Zp, y, ci)
        c1 += up >= obs_cu; c2 += b_ >= obs_cb
    out["perm_catlabel"] = {"p_cat_unique_ge": float((c1 + 1) / (nperm + 1)), "p_catbeta_ge": float((c2 + 1) / (nperm + 1))}
    return out, Z, names


# ---------------------------------------------------------------- E
def contrasts(cond, vals, D, Da, Db):
    ix = {int(v): i for i, v in enumerate(vals)}
    out = {}
    def add(a, b):
        if a in ix and b in ix:
            out[f"{a}-{b}"] = {"cv": D[:, ix[a], ix[b]], "a": Da[:, ix[a], ix[b]], "b": Db[:, ix[a], ix[b]]}
    if cond == "decade_100":
        for a, b in [(98, 99), (99, 100), (100, 101), (101, 102), (99, 101), (98, 100), (100, 102)]: add(a, b)
    elif cond == "decade_10":
        for a in range(4, 20): add(a, a + 1)
    elif cond == "control_15":
        for a in range(11, 19): add(a, a + 1)
    elif cond == "control_150":
        for a in range(130, 170, 5): add(a, a + 5)
    return out


def run_cell(cond, model):
    t0 = time.time()
    a, b, vals = C.load_cell(cond, model)
    n, L, d = a.shape
    iu = C.pair_idx(n)
    theo, v2, bd = C.theo_rdms(cond)
    assert list(v2) == [int(x) for x in vals], (cond, model)
    lo, hi = C.PRIMARY[model]; hi = min(hi, L)
    prim = list(range(lo, hi))
    feats = C.item_features(cond, model)
    res = {"cond": cond, "model": model, "n": n, "L": L, "primary": [lo, hi], "values": [int(x) for x in vals]}

    cosR = np.stack([squareform(pdist(a[:, l, :], "cosine")) for l in range(L)])
    rc, rp = rsa_layers(cosR, theo, iu)
    res["A"] = {"rho_cont": rc.tolist(), "rho_cp": rp.tolist(), "mean_cont": float(rc[prim].mean()),
                "mean_cp": float(rp[prim].mean()), "cp_adv": float((rp - rc)[prim].mean()),
                "cp_wins": int(((rp - rc)[prim] > 0).sum()), "stored": stored_rhos(cond, model)}
    cosB = np.stack([squareform(pdist(b[:, l, :], "cosine")) for l in range(L)])
    rel_cos = [spearman(cosR[l][iu], cosB[l][iu]) for l in range(L)]
    D = np.zeros((L, n, n)); Da = np.zeros((L, n, n)); Db = np.zeros((L, n, n))
    for l in range(L):
        A_, B_ = a[:, l, :], b[:, l, :]
        D[l] = C.d2_from(A_, B_); Da[l] = C.d2_from(A_, A_); Db[l] = C.d2_from(B_, B_)
    rel_d2 = [spearman(Da[l][iu], Db[l][iu]) for l in range(L)]
    mD = np.array([D[l][iu].mean() for l in range(L)])
    res["nonpos_mean_layers"] = [int(l) for l in range(L) if mD[l] <= 0]
    safe = np.where(mD > 0, mD, np.nan)
    Dn = D / safe[:, None, None]
    Dan = Da / np.array([Da[l][iu].mean() for l in range(L)])[:, None, None]
    Dbn = Db / np.array([Db[l][iu].mean() for l in range(L)])[:, None, None]
    cc, cp_ = rsa_layers(D, theo, iu)   # Spearman invariant to positive per-layer scale
    # cosine-like normalised version is a per-layer positive rescale -> identical rho by construction
    res["C"] = {"rho_cont": cc.tolist(), "rho_cp": cp_.tolist(), "mean_cont": float(cc[prim].mean()),
                "mean_cp": float(cp_[prim].mean()), "cp_adv": float((cp_ - cc)[prim].mean()),
                "cp_wins": int(((cp_ - cc)[prim] > 0).sum()), "rel_cos": rel_cos, "rel_d2": rel_d2,
                "rel_cos_primary": float(np.mean(np.array(rel_cos)[prim])),
                "rel_d2_primary": float(np.mean(np.array(rel_d2)[prim])),
                "mean_d2cv_by_layer": mD.tolist()}
    res["ab_centroid_cos_item0"] = float(np.mean([np.dot(a[0, l], b[0, l]) / (np.linalg.norm(a[0, l]) * np.linalg.norm(b[0, l]) + 1e-12) for l in prim]))

    rng = np.random.default_rng(SEED)
    names, X, notes = build_design(cond, feats, theo)
    y = np.nanmean(Dn[prim], axis=0)[iu]
    res["D"], Z, fn = regress_block(y, X, names, iu, n, rng, feats["cat"])
    res["D"]["design_notes"] = notes
    ci = fn.index("dcat")
    pb, pu = [], []
    for l in prim:
        bt, _, un = fit_fast(Z, np.nan_to_num(Dn[l][iu]), ci)
        pb.append(float(bt)); pu.append(float(un))
    res["D"].update({"perlayer_catbeta_mean": float(np.mean(pb)), "perlayer_catuniq_mean": float(np.mean(pu)),
                     "perlayer_catbeta_pos_frac": float(np.mean(np.array(pb) > 0))})
    con = contrasts(cond, vals, Dn, Dan, Dbn)
    res["E"] = {k: {kk: vv.tolist() for kk, vv in d_.items()} for k, d_ in con.items()}
    res["time_s"] = time.time() - t0
    json.dump(res, open(C.OUT / "cells" / f"{cond}__{model}.json", "w"))
    return res


if __name__ == "__main__":
    cells = [(sys.argv[1], sys.argv[2])] if len(sys.argv) == 3 else [(c, m) for c in C.CONDITIONS for m in C.MODELS]
    for c, m in cells:
        r = run_cell(c, m)
        print(c, m, f"A adv={r['A']['cp_adv']:+.4f} stored={r['A']['stored'].get('adv', 'layers')} C adv={r['C']['cp_adv']:+.4f} "
              f"rel={r['C']['rel_d2_primary']:.2f} catb={r['D']['beta'].get('dcat', float('nan')):+.3f} t={r['time_s']:.0f}s", flush=True)
