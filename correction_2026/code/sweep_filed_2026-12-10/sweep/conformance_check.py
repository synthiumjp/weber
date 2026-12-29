#!/usr/bin/env python
"""Conformance check of the sweep with audit fix F4 (study1/audit_20261208/AUDIT.md F4: `analyze.prereg_conformant` and the gate fingerprint check compare K, B, power_K,
power_B, max_cal_dim and power_refs, but NOT the seed or the sampled layers). analyze.py is FINAL and is not edited; this script adds the missing comparisons.

  python -I conformance_check.py --tag LAYER_TABLE_TAG --root EXTRACTION_ROOT --results RESULTS.json [--seed 0] [--readouts R2,R1] [--m555]
  python -I conformance_check.py --tag TAG --root ROOT --randinit ARCH [--results RESULTS.json]          (random-init run: seed and config against randinit_filed_table.json)
Checks (all must hold; exit 1 otherwise, one line per failure):
  1. meta['layers'] of the extraction root == the filed layer table entry for TAG (all-layer extractions: the filed layers must be contained, and the ANALYSIS root,
     made by make_analysis_root.py, must carry exactly the filed layers);
  2. results.json: meta.seed == 0 (A11), meta.prereg_conformant, meta.dev false, K/B/power_K/power_B/max_cal_dim/power_refs == analyze.PREREG_VALUES, no std_dims,
     boot_strata or ctx_subset;
  3. every analysed cell: fingerprint seed == 0, fingerprint layers == cell layers == the filed early / late layers, no layer 0, K/B/... as in 2;
  4. random-init runs: meta.random_init.seed in the filed seed list of the architecture, scheme, initializer_range, config_sha256 and pad handling as filed.
`check_meta_randinit(meta, arch_key, expect_layers)` is also used by check_randinit_sweep.py (arch_key None = only internal consistency)."""
import argparse, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "study1"))
import layer_table

PREREG = dict(K=50, B=24, power_B=24, power_K=50, max_cal_dim=2048, power_refs="0.5,0.75,0.9")      # = analyze.PREREG_VALUES, compared with the live value below when importable
SEED = 0

def prereg_values():
    try:
        import analyze
        return dict(analyze.PREREG_VALUES)
    except Exception:
        return dict(PREREG)

def check_layers_meta(meta, tag, allow_all_layer=True):
    e = layer_table.entry(tag); P = []; filed = e["layers"]; got = list(meta["layers"])
    if got == filed: return P
    if allow_all_layer and e["all_layer"] and set(filed) <= set(got) and got == list(range(1, e["L"] + 1)): return P
    return [f"meta layers {got} != filed table {filed} for {tag}"]

def check_results(res, tag, seed=SEED, readouts=("R2", "R1")):
    P = []; e = layer_table.entry(tag); pv = prereg_values(); m = res.get("meta") or {}
    if m.get("seed") != seed: P.append(f"results meta.seed = {m.get('seed')!r}, registered {seed}")
    if m.get("prereg_conformant") is not True: P.append("results meta.prereg_conformant is not true")
    if m.get("dev"): P.append("results were produced with --dev")
    for k in ("K", "B", "power_B", "power_K", "max_cal_dim", "power_refs"):
        if m.get(k) != pv[k]: P.append(f"results meta.{k} = {m.get(k)!r}, registered {pv[k]!r}")
    for k in ("std_dims", "boot_strata", "ctx_subset"):
        if m.get(k): P.append(f"results meta.{k} = {m.get(k)!r} (non-registered variant)")
    for key, c in (res.get("cells") or {}).items():
        ro, band = key.split("/")
        if ro not in readouts or band not in ("early", "late"): continue
        want = e[band]; fp = c.get("fingerprint") or {}
        if not fp: P.append(f"{key}: no fingerprint"); continue
        if fp.get("seed") != seed: P.append(f"{key}: fingerprint seed {fp.get('seed')!r} != {seed}")
        if list(c.get("layers") or []) != want: P.append(f"{key}: cell layers {c.get('layers')} != filed {want}")
        if list(fp.get("layers") or []) != want: P.append(f"{key}: fingerprint layers {fp.get('layers')} != filed {want}")
        if 0 in (c.get("layers") or []): P.append(f"{key}: layer 0 analysed")
        for k in ("K", "B", "power_B", "power_K", "max_cal_dim", "power_refs"):
            if fp.get(k) != pv[k]: P.append(f"{key}: fingerprint {k} = {fp.get(k)!r}, registered {pv[k]!r}")
        for k in ("std_dims", "boot_strata", "ctx_subset"):
            if fp.get(k): P.append(f"{key}: fingerprint {k} set")
    if not (res.get("cells") or {}): P.append("results have no cells")
    return P

def check_meta_randinit(meta, arch_key=None, expect_layers=None):
    P = []; ri = meta.get("random_init")
    if not ri: raise AssertionError("meta has no random_init block")
    if not str(meta.get("model_id", "")).endswith(f"#randinit-s{ri['seed']}"): P.append("model_id does not end with #randinit-s<seed>")
    if meta.get("weights_hashed") is not False: P.append("weights_hashed must be false for a random-init run")
    if ri["scheme"] not in ("hf_llama_init_weights", "hf_pretrained_init_weights_v2"): P.append(f"unknown scheme {ri['scheme']}")
    if expect_layers is not None and list(meta["layers"]) != list(expect_layers): P.append(f"meta layers {meta['layers']} != {list(expect_layers)}")
    if arch_key is not None:
        t = json.load(open(os.path.join(HERE, "randinit_filed_table.json")))[arch_key]
        if ri["seed"] not in t["seeds"]: P.append(f"seed {ri['seed']} not in the filed seeds {t['seeds']}")
        if t.get("config_sha256") and ri["config_sha256"] != t["config_sha256"]: P.append("config_sha256 differs from the filed table")
        if abs(ri["initializer_range"] - t["initializer_range"]) > 0: P.append("initializer_range differs from the filed table")
        if bool(ri["tie_word_embeddings"]) != t["tie_word_embeddings"]: P.append("tie_word_embeddings differs from the filed table")
        if ri.get("pad_row", {}).get("pad_token_id") != t.get("pad_token_id"): P.append("pad_token_id handling differs from the filed table")
        if "layer_table_tag" in t: P += check_layers_meta(meta, t["layer_table_tag"])
    else:
        if ri["seed"] not in (0, 1, 2): P.append(f"seed {ri['seed']} not in {{0,1,2}}")
    if P: raise AssertionError("; ".join(P))
    return dict(seed=ri["seed"], scheme=ri["scheme"], layers=meta["layers"], ok=True)

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True); ap.add_argument("--root"); ap.add_argument("--results"); ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--readouts", default="R2,R1"); ap.add_argument("--randinit", default=None, help="architecture key of randinit_filed_table.json")
    a = ap.parse_args(argv); P = []
    if a.root:
        meta = json.load(open(os.path.join(a.root, "meta.json")))
        P += check_layers_meta(meta, a.tag)
        if a.randinit:
            try: check_meta_randinit(meta, a.randinit)
            except AssertionError as ex: P.append(str(ex))
    if a.results: P += check_results(json.load(open(a.results)), a.tag, a.seed, tuple(a.readouts.split(",")))
    print("CONFORMANT" if not P else "NOT CONFORMANT:\n" + "\n".join(" - " + x for x in P)); return 1 if P else 0

if __name__ == "__main__":
    sys.exit(main())
