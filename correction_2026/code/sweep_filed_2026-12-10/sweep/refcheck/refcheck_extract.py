#!/usr/bin/env python
"""Reference check, step 2 (Studio, MLX; the model directory is a tiny random model from refcheck_build.py, or, at the pre-extraction gate, a REAL model): run the sweep extractor (extract_sweep.py, fp32 compute AND
fp32 storage via --store-fp32, items 1..12, the 30 primary carriers, hidden-state indices 1..NL) and dump what the reference needs: the token ids of every prompt as the extractor tokenises it (the canonical tokenizers-library encoding of tokenizer.json,
BOS as the extractor does), the stored read positions, and the library's final logits at the R2 position for a few prompts.
  python -I refcheck_extract.py --model DIR --out OUT_DIR --contexts primary_contexts.jsonl [--digit-split] [--layers 4]
OUT_DIR/states (extraction root, float32), OUT_DIR/ids.json, OUT_DIR/logits.npy (+ logits_prompts in ids.json)."""
import argparse, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."))
import numpy as np
import extract_sweep as XS
ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--out", required=True); ap.add_argument("--contexts", required=True)
ap.add_argument("--digit-split", action="store_true"); ap.add_argument("--layers", type=int, default=4); ap.add_argument("--nums", default="1-12"); a = ap.parse_args()
root = os.path.join(a.out, "states"); layers = ",".join(str(i) for i in range(1, a.layers + 1))
argv = ["--backend", "mlx", "--model", a.model, "--mlx-dtype", "float32", "--out", root, "--contexts", a.contexts, "--nums", a.nums, "--r2-offset", "1", "--layers", layers, "--chunk-items", "4", "--batch", "8", "--store-fp32"] + (["--digit-split"] if a.digit_split else [])
rc = XS.main(argv); assert rc == 0, rc
import mlx.core as mx
be = XS.SweepMLXBackend(a.model, dtype="float32")
rows = [json.loads(l) for l in open(a.contexts) if l.strip()]; by = {(r["n"], r["slot"]): r for r in rows}
slots = json.load(open(os.path.join(root, "context_ids.json")))["slots"]; items = np.load(os.path.join(root, "items.npy")).tolist(); pos = np.load(os.path.join(root, "positions.npy"))
recs = []; lp = []
for i, n in enumerate(items):
    for s in range(len(slots)):
        ids = be.encode(by[(n, slots[s])]["text"].replace("{N}", str(n))); pn, pr = int(pos[i, s, 0]), int(pos[i, s, 1])
        recs.append(dict(i=i, s=s, n=n, text=by[(n, slots[s])]["text"].replace("{N}", str(n)), ids=[int(x) for x in ids], pn=pn, pr=pr))
        if (i, s) in ((0, 0), (6, 3), (11, 29)): lp.append(len(recs) - 1)
L = np.stack([np.array(be.model(mx.array([recs[k]["ids"][:recs[k]["pr"] + 1]])).astype(mx.float32))[0, -1] for k in lp]); np.save(os.path.join(a.out, "logits.npy"), L)
json.dump(dict(prompts=recs, logits_prompts=lp, n_blocks=be.n_blocks, model_type=be.model_type, bos_first=bool(len(be.encode("")) > 0)), open(os.path.join(a.out, "ids.json"), "w"))
print("refcheck_extract done", a.model, len(recs), "prompts")
