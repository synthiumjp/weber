#!/usr/bin/env python
"""Reference check, step 1 (WSL, torch + transformers; runs on tiny RANDOM models only, no real weights, no remote code): for each architecture build the tiny model from the REAL config.json
(sweep/tiny_config.shrink, 4 blocks, hidden 64 (Phi-3 128)) with transformers, a fixed seed and random weights (linears and embeddings N(0, 0.08^2), norm weights 1 + 0.1 N(0,1), biases 0.02 N(0,1)),
save_pretrained as safetensors, then restore the shrunk REAL-style config.json next to the weights (transformers 5 rewrites some config fields; the extractor must be tested on the real config format)
and copy the real tokenizer files. Output: OUT/<arch>/ (a directory transformers and mlx_lm both load).
  python -I refcheck_build.py INPUTS_DIR OUT_DIR [arch ...]        INPUTS_DIR = sweep/_tiny_inputs (config.json + tokenizer files of the real models)"""
import hashlib, json, os, shutil, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."))
import torch
import tiny_config
ARCHS = ["pythia-160m", "OLMo-2-0425-1B", "Olmo-3-1025-7B", "granite-4.1-3b-base", "Phi-4-mini-instruct", "Falcon3-1B-Base", "Meta-Llama-3-8B"]
def build(inp, dst, seed=0):
    from transformers import AutoConfig, AutoModelForCausalLM
    cfg = tiny_config.shrink(json.load(open(os.path.join(inp, "config.json"))), layers=4); tiny_config.check_shrunk(cfg)
    os.makedirs(dst); json.dump(cfg, open(os.path.join(dst, "config.json"), "w"), indent=1)
    hc = AutoConfig.from_pretrained(dst, trust_remote_code=False)
    torch.manual_seed(seed); model = AutoModelForCausalLM.from_config(hc, trust_remote_code=False, dtype=torch.float32)
    g = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():
        for n, p in sorted(model.named_parameters()):
            r = torch.randn(p.shape, generator=g)
            if p.ndim == 1 and n.endswith("weight") and ("norm" in n or "layernorm" in n): p.copy_(1.0 + 0.1 * r)
            elif n.endswith("bias"): p.copy_(0.02 * r)
            else: p.copy_(0.08 * r)
    model.save_pretrained(dst, safe_serialization=True)
    json.dump(cfg, open(os.path.join(dst, "config.json"), "w"), indent=1)                 # restore the real-style config (save_pretrained rewrote it)
    for f in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "generation_config.json"):
        if os.path.exists(os.path.join(inp, f)) and f != "generation_config.json": shutil.copy(os.path.join(inp, f), dst)
    sha = {f: hashlib.sha256(open(os.path.join(dst, f), "rb").read()).hexdigest() for f in sorted(os.listdir(dst))}
    json.dump(dict(seed=seed, torch=torch.__version__, files_sha256=sha), open(os.path.join(dst, "build_info.json"), "w"), indent=1)
    return cfg["model_type"]
if __name__ == "__main__":
    inp, out = sys.argv[1:3]; os.makedirs(out, exist_ok=True)
    for a in (sys.argv[3:] or ARCHS): print(a, build(os.path.join(inp, a), os.path.join(out, a)))
