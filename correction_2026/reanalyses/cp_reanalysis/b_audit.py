"""B: design-level confound audit. No centroids used (positions/meta + stimuli only)."""
import sys, csv, json
sys.path.insert(0, "<CONSOLIDATED>/reviews/cp_reanalysis")
import numpy as np
import common as C

def phi(x, y):
    if np.std(x) == 0 or np.std(y) == 0: return float("nan")
    return float(np.corrcoef(x, y)[0, 1])

rows, corr = [], []
for cond in C.CONDITIONS:
    for m in C.MODELS:
        f = C.item_features(cond, m)
        n = len(f["values"]); iu = C.pair_idx(n)
        cat = f["cat"]; catp = (cat[:, None] != cat[None, :]).astype(float)[iu]
        rt = f["rel_tokens"]; ntp = (rt[:, None] != rt[None, :]).astype(float)[iu]
        r = {"cond": cond, "model": m, "n_items": n, "n_pairs": len(catp), "n_diff_cat_pairs": int(catp.sum()),
             "phi_cat_vs_tokcount_diff": phi(catp, ntp), "identical_cat_tokcount": bool(np.array_equal(catp, ntp)),
             "positions_mismatches": f["token_info"]["n_mismatch"]}
        if not f["is_nonce"]:
            nd = f["ndigits"]; lp = (nd[:, None] != nd[None, :]).astype(float)[iu]
            r["phi_cat_vs_digitlen_diff"] = phi(catp, lp); r["identical_cat_digitlen"] = bool(np.array_equal(catp, lp))
            lt = np.array(f["lasttok"]); sametok = (lt[:, None] == lt[None, :]).astype(float)[iu]
            ld = f["lastdigit"]; sameld = (ld[:, None] == ld[None, :]).astype(float)[iu]
            r["phi_cat_vs_same_lasttoken"] = phi(catp, sametok)
            r["phi_cat_vs_same_lastdigit_str"] = phi(catp, sameld)
            r["lasttok_equals_lastdigit_char_all"] = bool(all(str(a) == str(b) for a, b in zip(f["lasttok"], ld)))
            rn = (f["round"][:, None] + f["round"][None, :]).astype(float)[iu]
            r["phi_cat_vs_round_count"] = phi(catp, rn)
            v = np.array(f["values"], float)
            r["phi_cat_vs_absdlin"] = phi(catp, np.abs(v[:, None] - v[None, :])[iu])
            if (v > 0).all():
                lv = np.log(v); r["phi_cat_vs_absdlog"] = phi(catp, np.abs(lv[:, None] - lv[None, :])[iu])
            r["digit_split_model"] = m not in C.LLAMA
            # tokenisation check
            exp = np.where(np.array(f["values"]) < 0, np.nan, nd - nd[0])
            if m in C.LLAMA:
                r["tokenisation_check"] = "one token per number (rel offsets all 0)" if np.all(rt == 0) and all(len(f['token_info']['decoded'][v_]) == 1 and f['token_info']['decoded'][v_][0].strip() == str(abs(v_)) for v_ in f['values']) else "UNEXPECTED"
            else:
                ok = np.all((rt == exp)[~np.isnan(exp)])
                r["tokenisation_check"] = "digit-split: rel token offset == digit-count difference" if ok else "UNEXPECTED (see item table)"
        corr.append(r)
        for i, v in enumerate(f["values"]):
            row = {"cond": cond, "model": m, "value": v, "category": int(cat[i]), "rel_token_offset_vs_first_item": rt[i]}
            if not f["is_nonce"]:
                row.update({"digits": int(f["ndigits"][i]), "last_token_read": f["lasttok"][i], "last_digit": int(f["lastdigit"][i]),
                            "round_mult10": int(f["round"][i]), "log_value": (float(np.log(v)) if v > 0 else "")})
            rows.append(row)
keys = ["cond", "model", "value", "category", "digits", "rel_token_offset_vs_first_item", "last_token_read", "last_digit", "round_mult10", "log_value"]
with open(C.OUT / "B_item_table.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, keys, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
ck = sorted({k for r in corr for k in r}, key=lambda k: ["cond", "model"].index(k) if k in ("cond", "model") else 99)
with open(C.OUT / "B_rdm_correlations.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, ck); w.writeheader(); w.writerows(corr)
json.dump(corr, open(C.OUT / "B_rdm_correlations.json", "w"), indent=1)
for r in corr:
    if r["cond"] in ("decade_10", "decade_100", "control_15", "nonce_ordered", "temp_hotcold") and r["model"] in ("gemma2-9b-it", "llama3-8b-base"):
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
