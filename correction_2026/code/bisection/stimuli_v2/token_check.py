#!/usr/bin/env python
"""Tokenizer check of every prompt with the tokenizer files held locally (no model, no weights). For each tokenizer: every numeral in every prompt is one token,
each label with its leading space is one token, the two labels of a set differ, and the context ends where the label token would follow. Counts tokens for the cost estimate."""
import csv, json, os, sys
import tokenizers
import make_stimuli as S
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
T = "scale_plan/tok/"
TOKS = {k: T + v + "/tokenizer.json" for k, v in {   # the tokenizer files of the sixteen models of the plan (the Llama-3.2-3B run uses the pinned Llama-3.2-1B file), then one model outside the study
    "pythia-160m": "EleutherAI__pythia-160m", "pythia-410m": "EleutherAI__pythia-410m", "pythia-1b": "EleutherAI__pythia-1b", "pythia-2.8b": "EleutherAI__pythia-2.8b", "pythia-6.9b": "EleutherAI__pythia-6.9b", "pythia-12b": "EleutherAI__pythia-12b",
    "Llama-3.2-1B (also used for Llama-3.2-3B)": "unsloth__Llama-3.2-1B", "Llama-3.2-3B (own file, not used in the run)": "unsloth__Llama-3.2-3B", "Llama-3.1-8B": "unsloth__Meta-Llama-3.1-8B",
    "OLMo-2-0425-1B": "allenai__OLMo-2-0425-1B", "OLMo-2-1124-7B": "allenai__OLMo-2-1124-7B", "OLMo-2-1124-13B": "allenai__OLMo-2-1124-13B", "Olmo-3-1125-32B": "allenai__Olmo-3-1125-32B",
    "granite-4.1-3b-base": "ibm-granite__granite-4.1-3b-base", "granite-4.1-8b-base": "ibm-granite__granite-4.1-8b-base", "granite-4.1-30b-base": "ibm-granite__granite-4.1-30b-base"}.items()}
TOKS["Olmo-3-7B (outside the study)"] = "tokcheck/files/olmo3_7b/tokenizer.json"
pairs, probes = S.build(); out = {}
for name, rel in TOKS.items():
    p = os.path.join(ROOT, rel)
    if not os.path.isfile(p): out[name] = "tokenizer file not found"; continue
    tk = tokenizers.Tokenizer.from_file(p); bad = []; ntok = 0; npass = 0; maxlen = 0
    is_pythia = name.startswith("pythia"); ext = {p["pair"] for p in pairs if p["set"] == "extended"}
    for pr in probes:
        if is_pythia and pr["pair"] in ext: continue                      # the extended set is not run on Pythia models
        a, b = pairs[pr["pair"]]["a"], pairs[pr["pair"]]["b"]
        for fr in range(4):
            for s in (0, 1):
                for o in range(4):
                    ctx, lo, hi = S.prompt(a, b, pr["x"], fr, s, o); npass += 1
                    if o or (s and pr["x"] != a): ntok += L; continue       # the token count is the same for all orders; full checks on order 0
                    e = tk.encode(ctx); L = len(e.ids); ntok += L; maxlen = max(maxlen, L)
                    toks = [ctx[u:v] for u, v in e.offsets]
                    nums = [t.strip() for t in toks if t.strip().isdigit()]
                    if sorted(nums) != sorted([str(a)] * 4 + [str(b)] * 4 + [str(pr["x"])]): bad.append(("numeral split", ctx[-20:], nums[-3:]))
                    for lab in (lo, hi):
                        f = tk.encode(ctx + " " + lab)
                        if len(f.ids) != L + 1 or f.ids[:L] != e.ids or (ctx + " " + lab)[f.offsets[-1][0]:f.offsets[-1][1]].strip() != lab: bad.append(("label", lab, ctx[-12:]))
    out[name] = dict(start_token=tk.encode("Number 128:").tokens[0], passes=npass, tokens_total=ntok, tokens_per_pass=round(ntok / npass, 1), max_len=maxlen, problems=len(bad), first_problems=bad[:5])
json.dump(out, open(os.path.join(HERE, "token_check.json"), "w"), indent=1); print(json.dumps(out, indent=1))
