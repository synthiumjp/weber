#!/usr/bin/env python
"""DESCRIPTIVE (PREREG 1.5): no inference. Digit-count boundary step (prereg 1.5; POSTFILING_DECISIONS D1, D2; definitions version "D1/D2 2026-12-07").

Statistics on the per-layer-normalised band-mean cross-validated squared distance D (the same D as the H1 cells of analyze.py):
  (i)  c_r     = d2(r-1, r) - d2(r, r+1)
  (ii) ratio_r = mean(d2(r-2, r+1), d2(r-1, r+2)) / mean(d2(r-5, r-2), d2(r+2, r+5))
Boundaries r = 10, 100. Reference rounds: (i) r in 20..90 and 200..900; (ii) r in 200..900. Items are looked up by their actual n.
Call "digit-count step at 100": ratio_100 > max_{r in 200..900} ratio_r in BOTH carrier halves (half A = even slots, half B = odd slots, 0-based in the
root's slot order; distances recomputed within each half). r = 10: (ii) reported, not used for any call.
Number-word condition (D2): --words-root + --numeral-root; (i) at r = 10, 100 on the same 32 items / carriers / per-layer normalisation (R2 only); no call, no (ii).

  boundary_step.py --root ROOT --readouts R2,R1 --bands early,late --out DIR
  boundary_step.py --words-root WROOT --numeral-root PROOT --out DIR
"""
from __future__ import annotations
import argparse, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyze                                   # read-only use: band_distances, remove_carrier_mean, ampctl, CVDist
from analyze import s1io, ampctl, CVDist

VERSION = "D1/D2 2026-12-07"
LABEL = "DESCRIPTIVE (PREREG 1.5): no inference"
REF_I_LOW = list(range(20, 100, 10))
REF_HIGH = list(range(200, 1000, 100))
WORD_ITEMS = list(range(1, 21)) + list(range(30, 100, 10)) + [99, 100, 101, 110, 200]   # 20 + 7 + 5 = 32 items
WORD_ITEMS = sorted(set(WORD_ITEMS))


class Missing(Exception):
    pass


class Dlook:
    """d2(a, b) by actual item value n; raises Missing (with the n's) if an item is absent."""
    def __init__(self, D, nums):
        self.D = np.asarray(D, float)
        self.ix = {int(n): i for i, n in enumerate(np.asarray(nums).tolist())}

    def __call__(self, a, b):
        miss = [x for x in (a, b) if x not in self.ix]
        if miss:
            raise Missing(f"item(s) n={miss} not in the root's item list")
        return float(self.D[self.ix[a], self.ix[b]])


def stat_i(d, r):
    return d(r - 1, r) - d(r, r + 1)


def stat_ii(d, r):
    num = 0.5 * (d(r - 2, r + 1) + d(r - 1, r + 2))
    den = 0.5 * (d(r - 5, r - 2) + d(r + 2, r + 5))
    return num / den if den != 0 else float("nan")


def _try(f, d, r):
    try:
        v = f(d, r)
        return dict(value=None if not np.isfinite(v) else float(v), reason=None if np.isfinite(v) else "non-finite (zero denominator)")
    except Missing as e:
        return dict(value=None, reason=str(e))


def boundary_stats(D, nums):
    """All statistics for one D. Returns dict; any statistic whose items are absent is {value: None, reason}."""
    d = Dlook(D, nums)
    out = dict(i={}, ii={})
    for r in [10, 100] + REF_I_LOW + REF_HIGH:
        out["i"][str(r)] = _try(stat_i, d, r)
    for r in [10, 100] + REF_HIGH:
        out["ii"][str(r)] = _try(stat_ii, d, r)
    return out


def call_step(stats_half):
    """ratio_100 > max over r in 200..900 of ratio_r, within ONE half. Returns (bool|None, reason, ref_max)."""
    b = stats_half["ii"]["100"]["value"]
    refs = [stats_half["ii"][str(r)] for r in REF_HIGH]
    if b is None:
        return None, "ratio_100 unavailable: " + str(stats_half["ii"]["100"]["reason"]), None
    if any(x["value"] is None for x in refs):
        bad = [r for r, x in zip(REF_HIGH, refs) if x["value"] is None]
        return None, f"reference ratios unavailable at r={bad}; no substitution", None
    m = max(x["value"] for x in refs)
    return bool(b > m), None, float(m)


def call_both(stats_by_half):
    ca, ra, ma = call_step(stats_by_half["A"])
    cb, rb, mb = call_step(stats_by_half["B"])
    if ca is None or cb is None:
        return dict(step_at_100=None, reason="; ".join(x for x in (ra and "A: " + ra, rb and "B: " + rb) if x), A=ca, B=cb, ref_max=dict(A=ma, B=mb))
    return dict(step_at_100=bool(ca and cb), A=ca, B=cb, ref_max=dict(A=ma, B=mb), reason=None)


# ------------------------------------------------------------------ distances
def band_D_full(root, meta, readout, layers, carrier, ctx_idx=None):
    """The H1-cell distance: analyze.band_distances, no bootstrap (ms has zero rows), no surrogate; D_band is the full-sample point estimate."""
    sub = None if ctx_idx is None else list(ctx_idx)
    m = dict(meta) if sub is None else dict(meta, n_ctx=len(sub))
    car = carrier if sub is None else carrier[:, sub]
    ms = np.zeros((0, m["n_ctx"]))
    out = analyze.band_distances(root, m, readout, layers, car, ms, 2048, want_surrogate=False, ctx_idx=sub)
    return np.asarray(out[0], float), np.asarray(out[6], float)          # D_band, per-layer scales


def band_D_items(root, readout, layers, carrier, item_idx, ctx_idx=None):
    """Same computation as analyze.band_distances (load_layer -> remove_carrier_mean -> CVDist.D -> per-layer-normalised mean via ampctl.BandAccumulator),
    on a read-only SLICE of the items (carrier-mean removal and the per-layer scale are computed on the sliced item set)."""
    item_idx = np.asarray(item_idx)
    car = carrier[item_idx] if ctx_idx is None else carrier[item_idx][:, list(ctx_idx)]
    acc = ampctl.BandAccumulator(len(item_idx), 0)
    for l in layers:
        mm = s1io.open_layer(root, readout, l)
        H = np.array(mm[item_idx] if ctx_idx is None else mm[item_idx][:, list(ctx_idx), :], dtype=np.float32)
        H = analyze.remove_carrier_mean(H, car)
        D = CVDist(H, dtype=np.float32).D()
        acc.add(D, None, layer=l, readout=readout)
        ampctl.check_scale(acc.scales[-1], layer=l, readout=readout)
        del H
    D_band, _, scales = acc.result()
    return np.asarray(D_band, float), np.asarray(scales, float)


def halves(n_ctx):
    return dict(A=list(range(0, n_ctx, 2)), B=list(range(1, n_ctx, 2)))


# ------------------------------------------------------------------ modes
def run_root(root, readouts, bands, log=print):
    meta = s1io.load_meta(root)
    nums = np.load(os.path.join(root, "items.npy"))
    carrier = np.load(os.path.join(root, "carrier_ids.npy"))
    hv = halves(meta["n_ctx"])
    res = dict(label=LABEL, definitions_version=VERSION, root=os.path.abspath(root), model_id=meta.get("model_id"), model_sha=meta.get("model_sha"),
               n_items=int(len(nums)), n_ctx=int(meta["n_ctx"]), items_min=int(nums.min()), items_max=int(nums.max()),
               halves=dict(A="even context slots " + str(hv["A"]), B="odd context slots " + str(hv["B"])), cells={})
    for ro in readouts:
        for band in bands:
            layers = meta["bands"][band]
            cell = dict(readout=ro, band=band, layers=layers, items_used=int(len(nums)))
            if not layers:
                cell["skipped"] = "no sampled layers in band"; res["cells"][f"{ro}/{band}"] = cell; continue
            D, sc = band_D_full(root, meta, ro, layers, carrier)
            cell["layer_scales"] = dict(zip(map(str, layers), sc.tolist()))
            cell["full"] = boundary_stats(D, nums)
            hs = {}
            for h, idx in hv.items():
                Dh, sch = band_D_full(root, meta, ro, layers, carrier, ctx_idx=idx)
                hs[h] = boundary_stats(Dh, nums); hs[h]["n_ctx"] = len(idx); hs[h]["layer_scales"] = dict(zip(map(str, layers), sch.tolist()))
            cell["half"] = hs
            cell["call"] = call_both(hs)
            cell["call_full_set_descriptive"] = call_step(cell["full"])[0]
            res["cells"][f"{ro}/{band}"] = cell
            log(f"{ro}/{band}: call={cell['call']['step_at_100']}")
    return res


def run_words(words_root, numeral_root, band_list=("early", "late"), log=print):
    wm, pm = s1io.load_meta(words_root), s1io.load_meta(numeral_root)
    wn, pn = np.load(os.path.join(words_root, "items.npy")), np.load(os.path.join(numeral_root, "items.npy"))
    wc, pc = np.load(os.path.join(words_root, "carrier_ids.npy")), np.load(os.path.join(numeral_root, "carrier_ids.npy"))
    items = WORD_ITEMS
    if sorted(wn.tolist()) != items:
        raise SystemExit(f"words root items are not the 32-item word set: {sorted(wn.tolist())}")
    pix = {int(n): i for i, n in enumerate(pn.tolist())}
    wix = {int(n): i for i, n in enumerate(wn.tolist())}
    miss = [n for n in items if n not in pix]
    if miss:
        raise SystemExit(f"numeral root lacks word-set items {miss}")
    widx = np.array([wix[n] for n in items]); pidx = np.array([pix[n] for n in items])
    if wm["n_ctx"] != pm["n_ctx"] or not np.array_equal(wc[widx], pc[pidx]):
        raise SystemExit("words and numeral roots do not have the same carriers (carrier_ids differ on the 32 items / slots)")
    res = dict(label=LABEL, definitions_version=VERSION, items=items, n_items=len(items), n_ctx=int(wm["n_ctx"]), readout="R2",
               words=dict(root=os.path.abspath(words_root), model_id=wm.get("model_id"), model_sha=wm.get("model_sha")),
               numerals=dict(root=os.path.abspath(numeral_root), model_id=pm.get("model_id"), model_sha=pm.get("model_sha")),
               model_match=bool(wm.get("model_sha") == pm.get("model_sha") and wm.get("model_id") == pm.get("model_id")),
               note="(i) only, at r = 10 and 100; no (ii), no call, no reference rounds for words", cells={})
    for band in band_list:
        layers = wm["bands"][band]
        if layers != pm["bands"][band]:
            raise SystemExit(f"band {band}: layers differ between roots ({layers} vs {pm['bands'][band]})")
        cell = dict(band=band, layers=layers)
        for kind, root, ix, car in (("words", words_root, widx, wc), ("numerals", numeral_root, pidx, pc)):
            D, sc = band_D_items(root, "R2", layers, car, ix)
            d = Dlook(D, items)
            cell[kind] = dict(i={str(r): _try(stat_i, d, r) for r in (10, 100)}, layer_scales=dict(zip(map(str, layers), sc.tolist())))
        res["cells"][f"R2/{band}"] = cell
        log(f"R2/{band} done")
    return res


# ------------------------------------------------------------------ output
def _f(x):
    return "null" if x is None else f"{x:.4f}"


def md_root(res):
    L = [f"# Digit-count boundary step ({res['definitions_version']})", "", f"**{LABEL}**", "",
         f"model {res['model_id']} sha {str(res['model_sha'])[:12]}; {res['n_items']} items (n {res['items_min']}..{res['items_max']}); C = {res['n_ctx']}; "
         f"half A = even slots, half B = odd slots (distances recomputed within each half). Call = ratio_100 > max ratio over r in 200..900 in BOTH halves; r = 10 is not used for any call.", ""]
    for k, c in res["cells"].items():
        if "skipped" in c:
            L += [f"## {k}: skipped ({c['skipped']})", ""]; continue
        cl = c["call"]
        L += [f"## {k} (layers {c['layers']})", f"digit-count step at 100: **{cl['step_at_100']}** (A {cl['A']}, B {cl['B']}; ref max ratio A {_f(cl['ref_max']['A'])}, B {_f(cl['ref_max']['B'])})" + (f"; reason: {cl['reason']}" if cl.get("reason") else ""), "",
              "| statistic | r | full | half A | half B |", "|---|---|---|---|---|"]
        for nm, key, rs in (("(i) c_r", "i", [10, 100] + REF_I_LOW + REF_HIGH), ("(ii) ratio_r", "ii", [10, 100] + REF_HIGH)):
            for r in rs:
                g = lambda s: _f(s[key][str(r)]["value"])
                tag = "boundary" if r in (10, 100) else "ref"
                L.append(f"| {nm} {tag} | {r} | {g(c['full'])} | {g(c['half']['A'])} | {g(c['half']['B'])} |")
        L.append("")
    return "\n".join(L)


def md_words(res):
    L = [f"# Boundary step, number-word condition ({res['definitions_version']})", "", f"**{LABEL}**", "",
         f"R2 only; {res['n_items']} items {res['items']}; C = {res['n_ctx']}; same carriers; per-layer normalisation on the 32-item set for each. (i) c_r = d2(r-1,r) - d2(r,r+1). No (ii), no call. Same model: {res['model_match']}.", "",
         "| band | r | numerals (i) | words (i) |", "|---|---|---|---|"]
    for k, c in res["cells"].items():
        for r in ("10", "100"):
            L.append(f"| {c['band']} | {r} | {_f(c['numerals']['i'][r]['value'])} | {_f(c['words']['i'][r]['value'])} |")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=LABEL)
    ap.add_argument("--root"); ap.add_argument("--readouts", default="R2,R1"); ap.add_argument("--bands", default="early,late")
    ap.add_argument("--words-root"); ap.add_argument("--numeral-root"); ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    lg = lambda *x: print(*x, file=sys.stderr, flush=True)
    if a.words_root or a.numeral_root:
        if not (a.words_root and a.numeral_root) or a.root:
            raise SystemExit("words mode needs --words-root and --numeral-root (and not --root)")
        res = run_words(a.words_root, a.numeral_root, a.bands.split(","), lg)
        stem, md = "boundary_step_words", md_words(res)
    else:
        if not a.root:
            raise SystemExit("give --root, or --words-root with --numeral-root")
        res = run_root(a.root, a.readouts.split(","), a.bands.split(","), lg)
        stem, md = "boundary_step", md_root(res)
    json.dump(analyze.jsonable(res), open(os.path.join(a.out, stem + ".json"), "w"), indent=1)
    open(os.path.join(a.out, stem + ".md"), "w").write(md)
    return res


if __name__ == "__main__":
    main()
