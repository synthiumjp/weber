"""Layer table v0.2: registered rule R0 (s1io.default_layers) wherever it runs; fallback RD only where R0 raises (L = 12, 16). python -I layer_map_v02.py > layer_map_v02.md"""
import math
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
M = [("Llama-3.2-1B", 16, 2048), ("Llama-3.2-3B", 28, 3072), ("Llama-3.1-8B / Llama-3-8B (seen) / Llama-3-8B-Instruct", 32, 4096), ("Llama-3.1-70B", 80, 8192),
     ("OLMo-2-1B", 16, 2048), ("OLMo-2-7B", 32, 4096), ("OLMo-2-13B", 40, 5120), ("Olmo-3-7B (seen) / Olmo-3-7B-Instruct", 32, 4096), ("Olmo-3-32B", 64, 5120),
     ("pythia-160m", 12, 768), ("pythia-410m", 24, 1024), ("pythia-1b", 16, 2048), ("pythia-2.8b", 32, 2560), ("pythia-6.9b", 32, 4096), ("pythia-12b", 36, 5120),
     ("Granite-4.1-3B", 40, 2560), ("Granite-4.1-8B", 40, 4096), ("Granite-4.1-30B", 64, 4096), ("Phi-4-mini", 32, 3072), ("Phi-4", 40, 5120),
     ("Qwen2.5-0.5B", 24, 896), ("Qwen2.5-1.5B", 28, 1536), ("Qwen2.5-3B", 36, 2048), ("Qwen2.5-7B (seen; D4 layers kept)", 28, 3584), ("Qwen2.5-14B", 48, 5120), ("Qwen2.5-32B", 64, 5120)]
ALL = {"Llama-3.2-1B","Llama-3.2-3B","OLMo-2-1B","pythia-160m","pythia-410m","pythia-1b","pythia-2.8b","Qwen2.5-0.5B","Qwen2.5-1.5B","Qwen2.5-3B"}   # models of at most 3B parameters
print("| model | L | d | rule used | layers (early / late) | calibration surrogate reduction d/512 | all-layer extraction |\n|---|---|---|---|---|---|---|")
for tag, L, d in M:
    r = r0(L)
    if r: rule, lay = "R0 (registered)", f"{r[:4]} / {r[4:]}"
    else:
        x = rd(L); e = [v for v in x if v <= L // 4]; la = [v for v in x if v >= -(-L // 2)]; rule, lay = "RD fallback (R0 raises)", f"{e} / {la}"
    print(f"| {tag} | {L} | {d} | {rule} | {lay} | {d/512:.1f} | {'yes' if tag.split(' ')[0] in ALL else 'no'} |")
