"""Filed layer table (registered rule R0 wherever it runs, fallback RD only where R0 raises: L = 12, 16), as JSON, for every model of the sweep.
Same functions as scale_plan/v02/layer_map_v02.py (checked to reproduce layer_map_v02.md row for row by test_sweep_logic.py); adds Falcon3 (v0.5).
  python -I layer_table.py            -> writes layer_table.json beside this file
`entry(tag)` -> dict(L, d, layers=[8 hidden-state indices], early, late, rule, all_layer, reduction); used by extract_sweep.py (--layers table:TAG),
conformance_check.py (F4) and sweep_summary.py."""
import json, math, os
HERE = os.path.dirname(os.path.abspath(__file__))
REF = [1, 3, 5, 8, 16, 21, 27, 32]
def rhu(x): return int(math.floor(x + 0.5))
def r0(L):
    out = []
    for l in REF:
        m = L if l == 32 else int(round(l * L / 32))
        if m < 1 or m in out: return None
        out.append(m)
    return out
def rd(L):
    E = L // 4; S = -(-L // 2); ce = list(range(1, E + 1)); cl = list(range(S, L + 1))
    def pick(c, refs):
        if len(c) <= 4: return c
        out = []
        for l in refs:
            m = L if l == 32 else rhu(l * L / 32); m = min(max(m, c[0]), c[-1])
            while m in out and m < c[-1]: m += 1
            out.append(m)
        return out
    return pick(ce, REF[:4]) + pick(cl, REF[4:])
# (tag, L, d, all_layer extraction?)
MODELS = [("Llama-3.2-1B", 16, 2048, 1), ("Llama-3.2-3B", 28, 3072, 1), ("Llama-3.1-8B", 32, 4096, 0), ("Meta-Llama-3-8B", 32, 4096, 0), ("Meta-Llama-3-8B-Instruct", 32, 4096, 0),
          ("Llama-3.1-70B", 80, 8192, 0), ("OLMo-2-0425-1B", 16, 2048, 1), ("OLMo-2-1124-7B", 32, 4096, 0), ("OLMo-2-1124-13B", 40, 5120, 0), ("Olmo-3-1025-7B", 32, 4096, 0),
          ("Olmo-3-7B-Instruct", 32, 4096, 0), ("Olmo-3-1125-32B", 64, 5120, 0),
          ("pythia-160m", 12, 768, 1), ("pythia-410m", 24, 1024, 1), ("pythia-1b", 16, 2048, 1), ("pythia-2.8b", 32, 2560, 1), ("pythia-6.9b", 32, 4096, 0), ("pythia-12b", 36, 5120, 0),
          ("granite-4.1-3b-base", 40, 2560, 0), ("granite-4.1-8b-base", 40, 4096, 0), ("granite-4.1-30b-base", 64, 4096, 0), ("Phi-4-mini-instruct", 32, 3072, 0), ("phi-4", 40, 5120, 0),
          ("Qwen2.5-0.5B", 24, 896, 1), ("Qwen2.5-1.5B", 28, 1536, 1), ("Qwen2.5-3B", 36, 2048, 1), ("Qwen2.5-7B", 28, 3584, 0), ("Qwen2.5-7B-Instruct", 28, 3584, 0),
          ("Qwen2.5-14B", 48, 5120, 0), ("Qwen2.5-32B", 64, 5120, 0),
          ("Falcon3-1B-Base", 18, 2048, 1), ("Falcon3-3B-Base", 22, 3072, 0), ("Falcon3-7B-Base", 28, 3072, 0), ("Falcon3-10B-Base", 40, 3072, 0)]
def build():
    out = {}
    for tag, L, d, al in MODELS:
        r = r0(L)
        if r: rule, lay = "R0", r
        else:
            x = rd(L); lay = [v for v in x if v <= L // 4] + [v for v in x if v >= -(-L // 2)]; rule = "RD"
        out[tag] = dict(L=L, d=d, rule=rule, layers=lay, early=lay[:len(lay) - 4] if rule == "RD" and L == 12 else lay[:4], late=lay[-4:], all_layer=bool(al), reduction=round(d / 512, 1))
    return out
def load():
    return json.load(open(os.path.join(HERE, "layer_table.json")))
def entry(tag):
    t = load()
    if tag not in t: raise KeyError(f"{tag!r} is not in the filed layer table ({sorted(t)})")
    return t[tag]
if __name__ == "__main__":
    t = build(); json.dump(t, open(os.path.join(HERE, "layer_table.json"), "w"), indent=1, sort_keys=True)
    for k, v in t.items(): print(k, v["L"], v["rule"], v["early"], v["late"])
