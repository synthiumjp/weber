#!/usr/bin/env python
"""Zero-padded numerals ("001".."099"), plan 7.2: DESCRIPTIVE probe for Llama-3 / Olmo / Granite (single-token padded numerals; checked per tokenizer, abort otherwise).
No direction is pre-stated and no outcome is interpreted as evidence about notation vs magnitude (that stays unresolved, registered as such).

  python -I padded_probe.py extract --model DIR --tag LAYER_TABLE_TAG --contexts primary_contexts.jsonl --out OUT_DIR [--bands early,late] [--mlx-dtype float32]   (Studio, MLX)
  python -I padded_probe.py analyze --states OUT_DIR --out RESULT_DIR [--B 200] [--seed 0]                                                                       (CPU)

Items: plain numerals 1..120, plain 200..800 step 10, padded "001".."099" (keys p:<n>, z:<nnn>); the 30 primary carriers (templates of primary_contexts.jsonl); readout R2 (first token after
the numeral, offset 1), the filed early band layers of the model (and late with --bands). Prompts are cut after R2 (causal).
Statistics (cross-validated, as the pipeline: carrier-mean removal per context, per-layer normalisation by the mean pair distance, band mean over layers):
  d2(i,j) = (a_i - a_j) . (b_i - b_j), a / b = item means over the even / odd contexts. Context bootstrap: contexts resampled WITHIN each half (no leakage), B draws, percentile 95% CI.
1. Manipulation check: ridge probe for ln n trained on plain items 20..80 (step 1) and 200..800 (step 10), 5 interleaved folds for the plain held-out r2, then applied to the padded items 020..099:
   r2 (1 - SSE/SST against ln n) and Spearman correlation with ln n. If the band-mean r2 is below 0.5 the result is "padded tokens do not carry the plain-numeral axis" and the comparisons
   below are reported as NOT INTERPRETED (they are still computed and listed).
2. Four comparisons, all with the same step statistic R_w(r) = mean cross d2 / mean within d2 (lag 3, window 8; cross pairs (r-3,r), (r-2,r+1), (r-1,r+2); within pairs (a, a+3) for a = r-8..r-4 and
   a = r..r+4), reported as ln R with a context-bootstrap CI and no threshold:
   (1) pad 009|010 on the padded sequence 001..099 (zero count 2 -> 1), r = 010;
   (2) pad 099 | plain 100 on the mixed sequence 001..099 (padded) then 100.. (plain) (zero count 1 -> 0, string length constant), r = 100;
   (3) the same boundary as (2) with the within-pair baseline taken from the padded left side only (a = r-8..r-4; the right side is a different format), r = 100;
   (4) plain 99|100 on the plain sequence 1..120, r = 100 (the Study 1 / H-S3 statistic).
   Comparisons (2) and (3) cross from padded to ordinary tokens, so a token-format change and a boundary effect are not separable in them; there is no padded "100", so this is the only available reading of "099/100".
3. 2-digit vs 3-digit direction: ridge-regression direction separating plain 20..80 from plain 200..800 (labels -1 / +1; cross-fitted accuracy on plain), then the score of every item;
   reported: mean score of plain 2-digit, plain 3-digit and padded 0xx items, and the share of padded items on the 3-digit side."""
import os
for _v in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"): os.environ.pop(_v, None)       # no token and no Hub access in any entry point
os.environ.update(HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
import argparse, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "study1"))
PLAIN = list(range(1, 121)) + list(range(200, 801, 10)); PADDED = list(range(1, 100))
def keys():
    return [f"p:{n}" for n in PLAIN] + [f"z:{n:03d}" for n in PADDED]
def text_of(k):
    return k[2:]

# ------------------------------------------------------------------ extraction (MLX)
def extract(a):
    import extract_sweep as XS, extract_mlx as EM, layer_table
    e = layer_table.entry(a.tag); layers = list(e["early"]) + (list(e["late"]) if "late" in a.bands.split(",") else [])
    be = XS.SweepMLXBackend(a.model, dtype=a.mlx_dtype); print("selfcheck max|dlogit| =", be.selfcheck())
    rows = [json.loads(l) for l in open(a.contexts) if l.strip()]; slots = sorted({r["slot"] for r in rows}); tpl = {}
    for r in rows:
        tpl.setdefault(r["slot"], r["text"])
    ks = keys(); bos = be.encode("")
    num_id = {}
    for k in ks:
        ids = be.encode(text_of(k)); ids = ids[len(bos):] if ids[:len(bos)] == bos else ids
        if len(ids) != 1: raise SystemExit(f"ABORT: {k} is not a single token under this tokenizer: {ids}")
        num_id[k] = ids[0]
    if len({v for k, v in num_id.items() if k.startswith("z:")}) != len(PADDED): raise SystemExit("ABORT: two padded numerals share a token")
    C = len(slots); X = np.zeros((len(ks), C, len(layers), be.d), np.float16); pos = np.zeros((len(ks), C, 2), np.int16)
    for i, k in enumerate(ks):
        batch_ids, batch_pos = [], []
        for s in range(C):
            ids, pn, pr = EM.locate(be, tpl[slots[s]], text_of(k), num_id[k], None, 1)
            batch_ids.append(ids[:pr + 1]); batch_pos.append([pr]); pos[i, s] = (pn, pr)
        for b0 in range(0, C, 16):
            H, _ = be.forward(batch_ids[b0:b0 + 16], batch_pos[b0:b0 + 16], layers)
            X[i, b0:b0 + 16] = H[:, 0].astype(np.float16)
        if i % 40 == 0: print("item", i, "/", len(ks), flush=True)
    os.makedirs(a.out, exist_ok=False)
    np.save(os.path.join(a.out, "R2.npy"), X); np.save(os.path.join(a.out, "positions.npy"), pos)
    json.dump(dict(keys=ks, layers=layers, tag=a.tag, bands=a.bands, n_ctx=C, d=be.d, model_id=a.model, slots=slots, selfcheck=be._selfcheck, token_ids={k: int(v) for k, v in num_id.items()}), open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    print("wrote", a.out)

# ------------------------------------------------------------------ analysis (numpy)
def centred(X):
    return X - X.mean(0, keepdims=True)            # carrier-mean removal: per context, mean over items
def halves(C): return np.arange(0, C, 2), np.arange(1, C, 2)

def band_D(X, wA, wB):
    """X (n, C, L, d) float32; wA, wB weights over the even / odd contexts. Returns band-mean cross-validated d2 (n, n), per-layer normalised."""
    n, C, L, d = X.shape; ia, ib = halves(C); Dsum = np.zeros((n, n))
    for l in range(L):
        Xl = centred(X[:, :, l, :].astype(np.float32))
        a = np.tensordot(Xl[:, ia], wA / wA.sum(), axes=([1], [0])); b = np.tensordot(Xl[:, ib], wB / wB.sum(), axes=([1], [0]))
        G = a @ b.T; g = np.diag(G); D = g[:, None] + g[None, :] - G - G.T; m = (D.sum() - np.trace(D)) / (n * (n - 1)); Dsum += D / m
    return Dsum / L

def R_stat(D, idx, r_pos, left_only=False):
    """idx: row indices of the sequence in order; r_pos: position in idx of the first item after the boundary. lag 3, window 8."""
    a = lambda p: idx[p]; P = r_pos
    if P - 8 < 0 or P + 7 >= len(idx): return float("nan")
    cross = np.mean([D[a(P - 3 + k), a(P + k)] for k in range(3)])
    left = [D[a(q), a(q + 3)] for q in range(P - 8, P - 3)]; right = [D[a(q), a(q + 3)] for q in range(P, P + 5)]
    within = np.mean(left) if left_only else (np.sum(left) + np.sum(right)) / 10
    return float(np.log(cross / within))

def ridge(Xtr, y, lam=1e-2):
    mu = Xtr.mean(0); Xc = Xtr - mu; A = Xc.T @ Xc; lam = lam * np.trace(A) / A.shape[0]
    w = np.linalg.solve(A + lam * np.eye(A.shape[0]), Xc.T @ (y - y.mean())); return w, mu, y.mean()

def analyze(a):
    meta = json.load(open(os.path.join(a.states, "meta.json"))); X = np.load(os.path.join(a.states, "R2.npy")).astype(np.float32); ks = meta["keys"]; kix = {k: i for i, k in enumerate(ks)}
    n, C, L, d = X.shape; ia, ib = halves(C); rng = np.random.default_rng(a.seed)
    seqs = dict(padded=[kix[f"z:{v:03d}"] for v in range(1, 100)], mixed=[kix[f"z:{v:03d}"] for v in range(1, 100)] + [kix[f"p:{v}"] for v in range(100, 121)], plain=[kix[f"p:{v}"] for v in range(1, 121)])
    comps = [("(1) pad 009|010", "padded", 9, False), ("(2) pad 099 | plain 100", "mixed", 99, False), ("(3) pad 099 | plain 100, padded-left baseline", "mixed", 99, True), ("(4) plain 99|100", "plain", 99, False)]
    def stats(wA, wB):
        D = band_D(X, wA, wB); return [R_stat(D, seqs[s], pos, lo) for _, s, pos, lo in comps], D
    pt, D0 = stats(np.ones(len(ia)), np.ones(len(ib)))
    boots = []
    for b in range(a.B):
        wA = rng.multinomial(len(ia), np.ones(len(ia)) / len(ia)).astype(float); wB = rng.multinomial(len(ib), np.ones(len(ib)) / len(ib)).astype(float)
        boots.append(stats(wA, wB)[0])
    boots = np.array(boots); out = dict(meta=dict(tag=meta["tag"], layers=meta["layers"], n_items=n, n_ctx=C, B=a.B, seed=a.seed, definition="padded_probe.py docstring, plan 7.2 (descriptive)"), comparisons=[])
    for j, (name, s, pos, lo) in enumerate(comps):
        out["comparisons"].append(dict(name=name, lnR=pt[j], ci=[float(np.nanpercentile(boots[:, j], 2.5)), float(np.nanpercentile(boots[:, j], 97.5))], R=float(np.exp(pt[j]))))
    # 1. manipulation check on band-mean item embeddings per layer
    ln = lambda v: np.log(np.array(v, float))
    tr_keys = [f"p:{v}" for v in list(range(20, 81)) + list(range(200, 801, 10))]; tr = [kix[k] for k in tr_keys]; ytr = ln([int(k[2:]) for k in tr_keys])
    pad_keys = [f"z:{v:03d}" for v in range(20, 100)]; pd = [kix[k] for k in pad_keys]; ypd = ln(range(20, 100)); r2s, rhos, r2plain = [], [], []
    from scipy.stats import spearmanr
    for l in range(L):
        M = centred(X[:, :, l, :]).mean(1)                                      # (n, d) item means over all contexts
        fold = np.arange(len(tr)) % 5; pred = np.zeros(len(tr))
        for f in range(5):
            w, mu, ym = ridge(M[np.array(tr)[fold != f]], ytr[fold != f]); pred[fold == f] = (M[np.array(tr)[fold == f]] - mu) @ w + ym
        r2plain.append(1 - ((pred - ytr) ** 2).sum() / ((ytr - ytr.mean()) ** 2).sum())
        w, mu, ym = ridge(M[tr], ytr); pp = (M[pd] - mu) @ w + ym
        r2s.append(1 - ((pp - ypd) ** 2).sum() / ((ypd - ypd.mean()) ** 2).sum()); rhos.append(spearmanr(pp, ypd)[0])
    mc = dict(plain_heldout_r2=float(np.mean(r2plain)), padded_r2=float(np.mean(r2s)), padded_spearman=float(np.mean(rhos)), per_layer_padded_r2=[float(x) for x in r2s])
    mc["carries_axis"] = bool(mc["padded_r2"] >= 0.5); out["manipulation_check"] = mc
    for c in out["comparisons"]: c["interpreted"] = mc["carries_axis"]
    # 3. direction probe
    two = [kix[f"p:{v}"] for v in range(20, 81)]; three = [kix[f"p:{v}"] for v in range(200, 801, 10)]; idx = np.array(two + three); lab = np.r_[-np.ones(len(two)), np.ones(len(three))]
    sc_all, acc = [], []
    for l in range(L):
        M = centred(X[:, :, l, :]).mean(1); fold = np.arange(len(idx)) % 5; ok = 0
        for f in range(5):
            w, mu, ym = ridge(M[idx[fold != f]], lab[fold != f]); ok += int(np.sum(np.sign((M[idx[fold == f]] - mu) @ w + ym) == lab[fold == f]))
        acc.append(ok / len(idx)); w, mu, ym = ridge(M[idx], lab); sc_all.append((M - mu) @ w + ym)
    S = np.mean(sc_all, 0); pad_all = [kix[f"z:{v:03d}" ] for v in range(1, 100)]
    out["direction_probe"] = dict(plain_cv_accuracy=float(np.mean(acc)), mean_score_plain_2digit=float(S[two].mean()), mean_score_plain_3digit=float(S[three].mean()), mean_score_padded=float(S[pad_all].mean()),
                                  share_padded_on_3digit_side=float(np.mean(S[pad_all] > 0)), note="score < 0: 2-digit side, > 0: 3-digit side; descriptive")
    os.makedirs(a.out, exist_ok=True); json.dump(out, open(os.path.join(a.out, "padded_probe.json"), "w"), indent=1)
    L_ = ["# Zero-padded numerals (descriptive; plan 7.2)", "", f"Manipulation check: padded r2 {mc['padded_r2']:.3f} (plain held-out {mc['plain_heldout_r2']:.3f}), Spearman {mc['padded_spearman']:.3f}: " + ("axis carried" if mc["carries_axis"] else "**padded tokens do not carry the plain-numeral axis; nothing below is interpreted**"), "",
          "| comparison | R | ln R [95% context CI] |", "|---|---|---|"] + [f"| {c['name']} | {c['R']:.2f} | {c['lnR']:+.3f} [{c['ci'][0]:+.3f}, {c['ci'][1]:+.3f}] |" for c in out["comparisons"]] + ["", "Direction probe: " + json.dumps(out["direction_probe"])]
    open(os.path.join(a.out, "padded_probe.md"), "w").write("\n".join(L_) + "\n"); print("\n".join(L_)); return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    e = sp.add_parser("extract"); e.add_argument("--model", required=True); e.add_argument("--tag", required=True); e.add_argument("--contexts", required=True); e.add_argument("--out", required=True)
    e.add_argument("--bands", default="early"); e.add_argument("--mlx-dtype", default="float32")
    z = sp.add_parser("analyze"); z.add_argument("--states", required=True); z.add_argument("--out", required=True); z.add_argument("--B", type=int, default=200); z.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(); extract(a) if a.cmd == "extract" else analyze(a)
