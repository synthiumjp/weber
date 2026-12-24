#!/usr/bin/env python
"""Cheap Mac-side check of the random-init plan for the new architectures (pattern of study1/check_randinit_mlx.py), no extraction unless --contexts is given.
  python -I check_randinit_sweep.py MODEL_DIR            (real config dir or tiny dir; the weights are replaced anyway)
Checks, for seed 0 (float32): per-category empirical mean/std vs initializer_range (done inside the plan), RMSNorm weights all 1, the embedding row pad_token_id all 0 and
the other rows not, lm_head differs from the embedding when untied, seed 0 twice identical, seed 1 different, selfcheck passes after each init, provenance (model_id
`#randinit-s<seed>`, scheme, config_sha256 = sha256 of config.json), and, if contexts are given, a short extraction with --random-init whose meta passes `conformance_check.check_meta_randinit`."""
import os
for _v in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"): os.environ.pop(_v, None)       # no token and no Hub access in any entry point
os.environ.update(HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
import json, os, sys, hashlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "study1"))
import numpy as np

def _snap(be):
    inner = be.inner; blk = be.blocks[0]
    out = {"q0": np.array(blk.self_attn.q_proj.weight), "emb": np.array(be.embed.weight), "norm0": np.array(blk.post_attention_layernorm.weight if hasattr(blk, "post_attention_layernorm") else blk.input_layernorm.weight)}
    if hasattr(be.model, "lm_head"): out["head"] = np.array(be.model.lm_head.weight)
    return out

def check(path, work=None, contexts=None, digit_split=False):
    import extract_sweep as XS, conformance_check as CC
    cfg = json.load(open(os.path.join(path, "config.json"))); std = float(cfg["initializer_range"]); pad = cfg.get("pad_token_id")
    be = XS.SweepMLXBackend(path, dtype="float32", random_init=0)
    res = dict(model_type=cfg["model_type"], initializer_range=std, pad_token_id=pad, summary={k: {kk: vv for kk, vv in v.items()} for k, v in be.random_init["summary"].items()})
    res["selfcheck_seed0"] = be.selfcheck(); a = _snap(be)
    assert np.all(a["norm0"] == 1.0), "RMSNorm weight is not 1"
    assert abs(a["q0"].std() / std - 1) < 0.05, a["q0"].std()
    if pad is not None:
        assert np.all(a["emb"][pad] == 0.0) and np.all(np.any(a["emb"][:min(64, pad)] != 0, axis=1)), "pad row not exactly the zero row"
    be.apply_random_init(0); b = _snap(be); assert all(np.array_equal(a[k], b[k]) for k in a), "seed 0 twice: not identical"
    be.apply_random_init(1); c = _snap(be); assert not np.array_equal(a["q0"], c["q0"]) and not np.array_equal(a["emb"], c["emb"]), "seed 0 vs 1 identical"
    if "head" in a: assert not np.array_equal(c["head"][:64], c["emb"][:64]), "lm_head equals embedding although untied"
    else: assert cfg.get("tie_word_embeddings"), "no lm_head but config says untied"
    res["selfcheck_seed1"] = be.selfcheck(); prov = be.provenance()
    assert prov["model_id"].endswith("#randinit-s1") and prov["random_init"]["seed"] == 1 and prov["random_init"]["scheme"] == "hf_pretrained_init_weights_v2"
    assert prov["random_init"]["config_sha256"] == hashlib.sha256(open(os.path.join(path, "config.json"), "rb").read()).hexdigest()
    res["model_sha_seed1"] = prov["model_sha"]
    if contexts:
        import time
        os.makedirs(work, exist_ok=True); root = os.path.join(work, "out_s1")
        argv = ["--backend", "mlx", "--model", path, "--mlx-dtype", "float32", "--random-init", "1", "--out", root, "--contexts", contexts, "--nums", "1-8", "--r2-offset", "1",
                "--layers", "1,2,3,4", "--chunk-items", "4", "--batch", "8"] + (["--digit-split"] if digit_split else [])
        assert XS.main(argv) == 0
        m = json.load(open(os.path.join(root, "meta.json")))
        res["conformance_meta"] = CC.check_meta_randinit(m, arch_key=None, expect_layers=[1, 2, 3, 4])
        key = {"olmo2": "OLMo-2", "olmo3": "Olmo-3", "granite": "Granite"}.get(cfg["model_type"])
        if key:          # the orchestrator's check with the FILED arch key (regression: pad_row must reach meta.json); config hash and layers are patched to the filed values so only the pad comparison is live
            import copy, layer_table
            t = json.load(open(os.path.join(HERE, "randinit_filed_table.json")))[key]; m2 = copy.deepcopy(m)
            m2["random_init"]["config_sha256"] = t["config_sha256"]; m2["layers"] = layer_table.entry(t["layer_table_tag"])["layers"]
            res["conformance_with_arch_key"] = CC.check_meta_randinit(m2, arch_key=key)
            m3 = copy.deepcopy(m2); m3["random_init"].pop("pad_row"); 
            try: CC.check_meta_randinit(m3, arch_key=key); raise AssertionError("a meta without pad_row passed the filed-table check")
            except AssertionError as ex: assert "pad_token_id" in str(ex), ex
    res["OK"] = True
    return res

if __name__ == "__main__":
    print(json.dumps(check(sys.argv[1]), indent=1, default=str)); print("OK: random-init checks passed")
