#!/usr/bin/env python
"""Reference check, step 3 (WSL CPU, torch + transformers fp32): compare the sweep extractor's (mlx_lm) stored hidden states with the transformers forward pass of the SAME checkpoint on the SAME token ids.
  python -I refcheck_compare.py --model HF_DIR --run OUT_DIR_OF_refcheck_extract [--max-layers N] [--tol 1e-4] --json RESULT.json
Convention: h[l] = residual stream after block l, before the final norm (captured by a forward hook on block l; the last entry of transformers' own `hidden_states` is AFTER the final norm and is not used for
l = L; for l < L the hook output is asserted equal to hidden_states[l]). R1 = the state at the stored number position, R2 = at the position after it. Per layer and readout: max abs error, max relative error
(L2 norm of the difference over the L2 norm of the reference, per vector, maximum over all prompts). If --max-layers is not given and the model has all its blocks stored, the final logits at the R2 position of
3 prompts are compared too (final norm, head, tying, Granite logits scaling). With --max-layers N < L (real-weights gate: the model is loaded with its first N blocks only, so memory stays inside the cap) only block outputs are compared.
Tokenisation: the HF tokenizer's ids for the same text are compared with the extractor's ids (BOS and any other difference is reported, not hidden).
PASS = every layer / readout max relative error <= TOL, logits max relative error <= TOL, and the extractor's token ids equal both the transformers tokenizer's and the tokenizers library's encoding of tokenizer.json for every prompt (the extractor now uses the latter). TOL = 1e-4 relative in fp32: machine epsilon is 1.2e-7, MLX and torch differ only in kernel summation order, so
agreement is expected near 1e-6; a structural error (missing multiplier, wrong norm, wrong residual) gives >= 1e-2; 1e-4 leaves a factor of about 100 over the expected noise and a factor of about 100 under the smallest bug.
REAL-WEIGHTS PRE-EXTRACTION GATE (registered; ENFORCED by sweep_orchestrate.py: no extraction of an architecture without sweep/refcheck/real_gate/<arch>.json from this script with --real, PASS, on the pinned gate model; needs the author's approval to run models, after filing): for the gate model of each architecture (real_gate_models.json), (1) on the Studio
`python -I refcheck_extract.py --model REALDIR --layers 6 --out OUT --contexts primary_contexts.jsonl [--digit-split]` (6 blocks stored, items 1..12), (2) the pinned checkpoint files (config, safetensors) are
read on WSL CPU and `python -I refcheck_compare.py --model REALDIR --run OUT --max-layers 6 --real ARCH --gate-repo REPO --gate-revision PINNED_SHA --json real_gate/ARCH.json`; the first extraction of that architecture starts only if it PASSES (<= 11 GB: the first 6 blocks and
the embedding in fp32). A mismatch stops the sweep for that architecture until a dated amendment fixes it."""
import argparse, json, os, sys
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--run", required=True); ap.add_argument("--max-layers", type=int, default=None)
ap.add_argument("--tol", type=float, default=1e-4); ap.add_argument("--json", default=None)
ap.add_argument("--real", metavar="ARCH", default=None, help="real-weights gate: architecture group (key of real_gate_models.json); requires --gate-repo and --gate-revision; the result is written with real_weights = true")
ap.add_argument("--gate-repo", default=None); ap.add_argument("--gate-revision", default=None); a = ap.parse_args()
if a.real and not (a.gate_repo and a.gate_revision and a.max_layers and a.json): sys.exit("--real needs --gate-repo, --gate-revision, --max-layers and --json")
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
torch.set_num_threads(4)
meta = json.load(open(os.path.join(a.run, "ids.json"))); recs = meta["prompts"]; root = os.path.join(a.run, "states"); sm = json.load(open(os.path.join(root, "meta.json")))
assert sm["dtype"] == "float32" and sm.get("fp32_storage"), "the states must be stored as float32 (refcheck_extract uses --store-fp32)"
cfg = AutoConfig.from_pretrained(a.model, trust_remote_code=False); L = cfg.num_hidden_layers; NL = a.max_layers or L
if NL < L:
    cfg.num_hidden_layers = NL
    if getattr(cfg, "layer_types", None): cfg.layer_types = cfg.layer_types[:NL]
full = NL == L
model = AutoModelForCausalLM.from_pretrained(a.model, config=cfg, dtype=torch.float32, trust_remote_code=False).eval()
blocks = model.model.layers if hasattr(model, "model") and hasattr(model.model, "layers") else model.gpt_neox.layers
cap = {}
for l, b in enumerate(blocks, 1): b.register_forward_hook(lambda m, i, o, l=l: cap.__setitem__(l, (o[0] if isinstance(o, (tuple, list)) else o).detach()))
states = {(r, l): np.load(os.path.join(root, r, f"L{l:02d}.npy"), mmap_mode="r") for r in ("R1", "R2") for l in range(1, NL + 1)}
err = {f"{r}/L{l}": dict(max_abs=0.0, max_rel=0.0, max_ref=0.0) for r in ("R1", "R2") for l in range(1, NL + 1)}; hs_check = 0.0
for k, rc in enumerate(recs):
    ids = torch.tensor([rc["ids"][:rc["pr"] + 1]])
    with torch.no_grad(): out = model(ids, output_hidden_states=True)
    for l in range(1, NL + 1):
        if l < NL or not full: hs_check = max(hs_check, float((out.hidden_states[l] - cap[l]).abs().max()))
        for r, p in (("R1", rc["pn"]), ("R2", rc["pr"])):
            ref = cap[l][0, p].numpy().astype(np.float64); got = np.asarray(states[(r, l)][rc["i"], rc["s"]], np.float64)
            e = err[f"{r}/L{l}"]; d = np.abs(got - ref); e["max_abs"] = max(e["max_abs"], float(d.max())); e["max_ref"] = max(e["max_ref"], float(np.abs(ref).max()))
            e["max_rel"] = max(e["max_rel"], float(np.linalg.norm(got - ref) / max(np.linalg.norm(ref), 1e-30)))
assert hs_check < 1e-5, f"transformers' own hidden_states and the hook capture disagree ({hs_check})"
logit = None
if full and os.path.exists(os.path.join(a.run, "logits.npy")):
    LG = np.load(os.path.join(a.run, "logits.npy")); worst = 0.0; worst_abs = 0.0
    for q, k in enumerate(meta["logits_prompts"]):
        rc = recs[k]
        with torch.no_grad(): ref = model(torch.tensor([rc["ids"][:rc["pr"] + 1]])).logits[0, -1].numpy().astype(np.float64)
        worst = max(worst, float(np.linalg.norm(LG[q] - ref) / np.linalg.norm(ref))); worst_abs = max(worst_abs, float(np.abs(LG[q] - ref).max()))
    logit = dict(max_rel=worst, max_abs=worst_abs, n_prompts=len(meta["logits_prompts"]))
tok = None
try:
    from tokenizers import Tokenizer as _RT
    _raw = _RT.from_file(os.path.join(a.model, "tokenizer.json")); raw_diff = sum(1 for rc in recs if _raw.encode(rc["text"]).ids != rc["ids"])
except Exception as ex: raw_diff = f"error {ex!r}"
try:
    t = AutoTokenizer.from_pretrained(a.model, trust_remote_code=False); diff = 0; kinds = {}
    for rc in recs:
        h = t(rc["text"])["input_ids"]
        if list(h) != rc["ids"]:
            diff += 1; k_ = "BOS only" if (h[1:] == rc["ids"] or rc["ids"][1:] == list(h)) else "other"; kinds[k_] = kinds.get(k_, 0) + 1
    tok = dict(n_prompts=len(recs), n_different=diff, n_different_from_tokenizers_lib=raw_diff, kinds=kinds, bos_first_extractor=meta["bos_first"], note="ids fed to the reference are the EXTRACTOR's; this compares them with the transformers tokenizer's default")
except Exception as ex: tok = dict(error=repr(ex))
worst = max(v["max_rel"] for v in err.values()); ok = worst <= a.tol and (logit is None or logit["max_rel"] <= a.tol) and tok is not None and tok.get("n_different") == 0 and raw_diff == 0
res = dict(model=os.path.basename(a.model.rstrip("/")), model_type=cfg.model_type, n_blocks_compared=NL, n_blocks=L, n_prompts=len(recs), tol_rel=a.tol, worst_rel=worst, worst_abs=max(v["max_abs"] for v in err.values()),
           per_layer=err, logits=logit, tokenisation=tok, torch=torch.__version__, transformers=__import__("transformers").__version__, PASS=bool(ok))
if a.real: res.update(real_weights=True, arch=a.real, gate_repo=a.gate_repo, gate_revision=a.gate_revision)
if a.json: json.dump(res, open(a.json, "w"), indent=1)
print(f"{res['model']}: {'PASS' if ok else 'FAIL'}  worst rel {worst:.2e}  worst abs {res['worst_abs']:.2e}  logits {logit}  tokenisation {tok}")
sys.exit(0 if ok else 1)
