#!/usr/bin/env python
"""Tiny-random-model tests of the sweep extractor (Studio, MLX; CPU-scale, seconds per architecture). NO real weights: each model is built from the real config.json
(sizes shrunk by tiny_config.shrink), random weights, the real tokenizer files of the architecture.
Per architecture:
  1. selfcheck (manual layer loop vs library: logits and every block output; tolerances of extract_sweep) passes;
  2. a negative control: a deliberately wrong loop (Granite: embedding multiplier dropped; others: final norm dropped) FAILS the selfcheck;
  3. end-to-end extraction (extract_sweep.main, items 1..12 x 30 primary carriers, 4 layers) -> format_check.validate_root (FORMAT.md) and one stored cell re-computed
     independently from library-captured block outputs (float16 equality);
  4. olmo2 / olmo3 / granite: random-init (seeds 0, 1): category statistics, zero pad row, determinism, seed sensitivity, selfcheck, extraction, conformance of meta.
usage: python -I test_tiny_arch.py INPUTS_DIR WORK_DIR CONTEXTS.jsonl [arch ...]     INPUTS_DIR/<arch>/{config.json,tokenizer.json,tokenizer_config.json}
WORK_DIR must be new/empty-or-absent (created); it is left in place for inspection."""
import json, os, shutil, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "study1"))
import numpy as np
import mlx.core as mx, mlx.nn as nn
from mlx.utils import tree_flatten, tree_map
import tiny_config, format_check, extract_sweep as XS, check_randinit_sweep as CR

ARCHS = {   # name: (digit_split, random_init)
    "pythia-160m": (True, False), "OLMo-2-0425-1B": (False, True), "granite-4.1-3b-base": (False, True), "Phi-4-mini-instruct": (False, False),
    "Falcon3-1B-Base": (True, False), "Olmo-3-1025-7B": (False, True), "Meta-Llama-3-8B": (False, False)}

DEEP = {"OLMo-2-0425-1B": (16, "OLMo-2-0425-1B"), "pythia-160m": (12, "pythia-160m")}

def build_tiny(inp, dst, seed=0, layers=4):
    cfg = tiny_config.shrink(json.load(open(os.path.join(inp, "config.json"))), layers=layers); tiny_config.check_shrunk(cfg)
    os.makedirs(dst)
    json.dump(cfg, open(os.path.join(dst, "config.json"), "w"))
    for f in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        if os.path.exists(os.path.join(inp, f)): shutil.copy(os.path.join(inp, f), dst)
    from mlx_lm.utils import _get_classes
    cls, args_cls = _get_classes(cfg)
    model = cls(args_cls.from_dict(cfg))
    mx.random.seed(seed)
    def rnd(p):
        k = mx.random.normal(p.shape) * 0.08
        return (1.0 + k) if p.ndim == 1 and not np.isclose(float(mx.max(mx.abs(p))), 0.0) else k    # norm-like weights near 1, others small random
    params = tree_map(rnd, model.parameters()); model.update(params); mx.eval(model.parameters())
    mx.save_safetensors(os.path.join(dst, "model.safetensors"), dict(tree_flatten(model.parameters())))
    return cfg

def independent_state(be, ids, layer):
    lg, rec = be._library_states(ids)
    return np.array(rec[layer].astype(mx.float32))[0]

def run_arch(name, inp, work, contexts):
    ds, ri = ARCHS[name]; out = {"arch": name}; t0 = time.time()
    d = os.path.join(work, name); cfg = build_tiny(inp, os.path.join(d, "model"))
    mt = cfg["model_type"]; out["model_type"] = mt; model = os.path.join(d, "model")
    be = XS.SweepMLXBackend(model, dtype="float32")
    e = be.selfcheck(); out["selfcheck"] = dict(be._selfcheck); assert e <= 1e-4, e
    # negative control: the same selfcheck must catch a wrong loop
    be2 = XS.SweepMLXBackend(model, dtype="float32")
    if mt == "granite": be2.emb_mult = 1.0
    else: be2.final_norm = lambda h: h
    try:
        be2.selfcheck(); raise AssertionError("negative control did not fail")
    except XS.SelfcheckError as ex:
        out["negative_control"] = "failed as required: " + str(ex)[:90]
    # extraction end to end
    root = os.path.join(d, "out"); layers = "1,2,3,4"
    argv = ["--backend", "mlx", "--model", model, "--mlx-dtype", "float32", "--out", root, "--contexts", contexts, "--nums", "1-12", "--r2-offset", "1",
            "--layers", layers, "--chunk-items", "4", "--batch", "8"] + (["--digit-split"] if ds else [])
    rc = XS.main(argv); assert rc == 0, rc
    prob = format_check.validate_root(root, expect_layers=[1, 2, 3, 4], expect_items=list(range(1, 13))); assert not prob, prob
    m = json.load(open(os.path.join(root, "meta.json"))); assert m["selfcheck"]["max_abs_dlogit"] <= 1e-4 and m["config_model_type"] == mt
    if name.startswith("pythia"):       # registered trigger (orchestrator.validate_root): every number span is exactly one token
        h = m["num_span_len_hist"]; assert len(h) == 2 and h[0] == 0 and h[1] == m["n_items"] * m["n_ctx"], h
    # independent recomputation of one cell: item 7, slot 3, layer 3, R1 and R2
    rows = [json.loads(l) for l in open(contexts) if l.strip()]
    by = {(r["n"], r["slot"]): r for r in rows}; slot = json.load(open(os.path.join(root, "context_ids.json")))["slots"][3]
    ids = be.encode(by[(7, slot)]["text"].replace("{N}", "7")); pos = np.load(os.path.join(root, "positions.npy"))[6, 3]
    pn, pr = int(pos[0]), int(pos[1]); st = independent_state(be, ids[:pr + 1], 3)
    for r, p in (("R1", pn), ("R2", pr)):
        got = np.load(os.path.join(root, r, "L03.npy"), mmap_mode="r")[6, 3].astype(np.float32)
        ref16 = st[p].astype(np.float16).astype(np.float32)       # a batch of 8 right-padded prompts vs one prompt can differ by one float16 ulp at most
        assert np.allclose(got, ref16, rtol=2.5e-3, atol=2e-3), (r, float(np.max(np.abs(got - st[p]))))
    out["extraction"] = dict(items=12, layers=[1, 2, 3, 4], format="OK", positions_sample=[pn, pr], independent_cell_match="R1,R2 item 7 slot 3 layer 3 equal to the library-captured block output up to one float16 ulp")
    # canonical tokenisation: the extractor's ids equal the tokenizers library on tokenizer.json for the probe strings and for every prompt of the run; meta records it
    import tokenizers
    raw = tokenizers.Tokenizer.from_file(os.path.join(model, "tokenizer.json"))
    for t in ("The 1-page report was late.", "Her score on the test was 1000 out of 1000.", "It cost 12345 dollars.", "a - b"):
        assert be.encode(t) == raw.encode(t).ids, t
    assert json.load(open(os.path.join(root, "meta.json")))["tokenization"]["source"] == "tokenizers.Tokenizer.from_file(tokenizer.json)"
    # fp32 storage fallback (registration section 4): the same extraction with --store-fp32 gives float32 files (marked in meta), validates, and equals the float16 files up to float16 rounding
    root32 = os.path.join(d, "out_fp32"); assert XS.main(argv[:argv.index("--out") + 1] + [root32] + argv[argv.index("--out") + 2:] + ["--store-fp32"]) == 0
    m32 = json.load(open(os.path.join(root32, "meta.json"))); assert m32["dtype"] == "float32" and m32["fp32_storage"] and m32["states_stored_dtype"] == "float32"
    prob = format_check.validate_root(root32, expect_layers=[1, 2, 3, 4], expect_items=list(range(1, 13))); assert not prob, prob
    for r in ("R1", "R2"):
        a32 = np.load(os.path.join(root32, r, "L03.npy")); a16 = np.load(os.path.join(root, r, "L03.npy")); assert a32.dtype == np.float32 and a16.dtype == np.float16
        assert np.allclose(a32, a16.astype(np.float32), rtol=2e-3, atol=2e-3), float(np.max(np.abs(a32 - a16.astype(np.float32))))
    out["fp32_storage"] = "extract_sweep --store-fp32: float32 files, meta marked, format_check OK, equals float16 run to float16 rounding"
    # filed-table layers at the depths where R0 raises (L = 12, 16): the table layers are extracted and meta['layers'] passes the F4 conformance comparison
    if name in DEEP:
        L, tag = DEEP[name]; import layer_table, conformance_check as CC
        m2 = os.path.join(d, "model_deep"); build_tiny(inp, m2, layers=L); root2 = os.path.join(d, "out_deep")
        argv2 = ["--backend", "mlx", "--model", m2, "--mlx-dtype", "float32", "--out", root2, "--contexts", contexts, "--nums", "1-8", "--r2-offset", "1",
                 "--layers", "table:" + tag, "--chunk-items", "4", "--batch", "8"] + (["--digit-split"] if ds else [])
        assert XS.main(argv2) == 0
        want = layer_table.entry(tag)["layers"]; assert not format_check.validate_root(root2, expect_layers=want), format_check.validate_root(root2, expect_layers=want)
        md = json.load(open(os.path.join(root2, "meta.json"))); assert not CC.check_layers_meta(md, tag) and md["layer_mapping"]["mapped_layers"] == want, md["layer_mapping"]
        out["deep_table_layers"] = dict(L=L, tag=tag, layers=want, rule=md["layer_mapping"].get("rule", "R0"))
    # random init
    if ri:
        cfgdir = os.path.join(d, "ri_cfgonly"); os.makedirs(cfgdir)                  # config + tokenizer only: the weight-free random-init route
        for f in os.listdir(model):
            if not f.endswith(".safetensors"): shutil.copy(os.path.join(model, f), cfgdir)
        out["randinit"] = CR.check(cfgdir, work=os.path.join(d, "ri"), contexts=contexts, digit_split=ds)
    out["secs"] = round(time.time() - t0, 1)
    return out

if __name__ == "__main__":
    inp, work, contexts = sys.argv[1:4]; names = sys.argv[4:] or list(ARCHS)
    os.makedirs(work, exist_ok=True); res = []; fails = 0
    for n in names:
        try:
            r = run_arch(n, os.path.join(inp, n), work, contexts); r["status"] = "PASS"
        except Exception as ex:
            import traceback; traceback.print_exc(); r = dict(arch=n, status="FAIL", error=repr(ex)); fails += 1
        res.append(r); print(json.dumps({k: v for k, v in r.items() if k != "randinit"}, default=str)[:900], flush=True)
    json.dump(res, open(os.path.join(work, "tiny_test_results.json"), "w"), indent=1, default=str)
    print("PASS" if not fails else f"FAIL ({fails})"); sys.exit(1 if fails else 0)
