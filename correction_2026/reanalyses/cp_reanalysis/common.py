"""Shared loaders/feature builders for the CP re-analysis. READ-ONLY on <REPO_ROOT>."""
import json, collections
from pathlib import Path
import numpy as np
from scipy.spatial.distance import pdist, squareform

ROOT = Path("<REPO_ROOT>/m3_pilot")
EXT = ROOT / "extractions"
STIM = ROOT / "stimuli"
RES = ROOT / "results"
OUT = Path("<CONSOLIDATED>/reviews/cp_reanalysis")

CONDITIONS = ["decade_10", "control_15", "decade_100", "control_150",
              "nonce_ordered", "nonce_no_order", "temp_hotcold", "temp_control"]
MODELS = ["gemma2-9b-it", "llama3-8b-base", "llama3-8b-instruct",
          "mistral-7b-instruct", "phi35-mini-instruct", "qwen25-7b-instruct"]
# primary layers (half-open range(lo,hi)), copied from MODEL_CFG in m3_run_analysis*.py
PRIMARY = {"llama3-8b-instruct": (8, 25), "mistral-7b-instruct": (8, 25),
           "gemma2-9b-it": (11, 34), "qwen25-7b-instruct": (7, 22),
           "phi35-mini-instruct": (8, 25), "llama3-8b-base": (8, 25)}
LLAMA = {"llama3-8b-base", "llama3-8b-instruct"}
NUMERIC_BUILD = {"decade_10", "control_15", "decade_100", "control_150"}  # build_theoretical_rdms path


def load_stim(cond):
    return json.load(open(STIM / f"m3_stimuli_{cond}.json"))


def stim_values_boundary(cond, s=None):
    s = s or load_stim(cond)
    b = s["boundary"] if "boundary" in s else s["metadata"]["boundary"]
    return np.array(s["probing_values"]), b


def theo_rdms(cond):
    """Paper's theoretical RDMs. Numeric conditions: faithful copy of build_theoretical_rdms
    (lambda=1, category = value>=boundary). Temp/nonce: pre-computed RDMs in the stimulus file
    (as m3_run_temp.py / m3_run_nonce_analysis.py do)."""
    s = load_stim(cond)
    v, b = stim_values_boundary(cond, s)
    if cond in NUMERIC_BUILD:
        lv = np.log(v.astype(float))
        cont = np.abs(lv[:, None] - lv[None, :])
        c = (v >= b).astype(int)
        cat = (c[:, None] != c[None, :]).astype(float)
        return {"continuous": cont, "categorical": cat, "cp_additive": cont + cat,
                "linear": np.abs(v[:, None] - v[None, :]).astype(float)}, v, b
    R = {k: np.array(x) for k, x in s["theoretical_rdms"].items() if isinstance(x, list)}
    return R, v, b


def category_vector(cond):
    R, v, b = theo_rdms(cond)
    cat = R["categorical"]
    # item category from categorical RDM: group of item 0 vs others
    return (cat[0] != 0).astype(int)  # 0 = same category as item 0


def condensed(M):
    return squareform(M, checks=False)


def load_positions(cond, model):
    p = json.load(open(EXT / f"m3_positions_{cond}_{model}.json"))
    return p["records"], p["n_mismatches"]


def token_info(cond, model):
    """per-value: decoded last token, relative token count (vs reference value, same sentence)."""
    recs, nm = load_positions(cond, model)
    pos = collections.defaultdict(dict); dec = collections.defaultdict(set)
    for r in recs:
        pos[r["value"]][r["sentence_idx"]] = r["token_position"]
        dec[r["value"]].add(r["decoded_token"])
    vals = list(dict.fromkeys(r["value"] for r in recs))
    ref = vals[0]
    rel = {}
    const = True
    for v in vals:
        d = {pos[v][s] - pos[ref][s] for s in pos[v] if s in pos[ref]}
        if len(d) != 1: const = False
        rel[v] = float(np.mean(list(d)))
    return {"values": vals, "decoded": {v: sorted(dec[v]) for v in vals}, "rel_tokens": rel,
            "ref": ref, "rel_const": const, "n_mismatch": nm}


def item_features(cond, model):
    """Item-level properties for one condition/model. Items ordered as probing_values."""
    R, v, b = theo_rdms(cond)
    cat = category_vector(cond)
    ti = token_info(cond, model)
    vals = [int(x) for x in v]
    f = {"values": vals, "cat": cat, "boundary": b}
    is_nonce = cond.startswith("nonce")
    f["is_nonce"] = is_nonce
    rel = np.array([ti["rel_tokens"][x] for x in vals])
    f["rel_tokens"] = rel
    if not is_nonce:
        absv = np.abs(v)
        f["ndigits"] = np.array([len(str(int(a))) for a in absv])
        f["lastdigit"] = np.array([int(str(int(a))[-1]) for a in absv])
        f["round"] = (np.abs(v) % 10 == 0).astype(int)
        # last token decoded (digit-split models: single digit char; Llama: whole number)
        f["lasttok"] = [ti["decoded"][x][0] if len(ti["decoded"][x]) == 1 else "|".join(ti["decoded"][x]) for x in vals]
        f["logv"] = np.log(v.astype(float)) if (v > 0).all() else None
    f["token_info"] = ti
    return f


def pair_idx(n):
    return np.triu_indices(n, 1)


def d2_from(A, B):
    """squared-distance-like matrix (A_i-A_j).(B_i-B_j) for centroids A,B [n,d]."""
    G = A @ B.T
    g = np.diag(G)
    return g[:, None] + g[None, :] - G - G.T


def load_cell(cond, model):
    z = np.load(EXT / f"m3_centroids_{cond}_{model}.npz")
    return z["rsa_centroids"], z["b0_centroids"], z["values"]
