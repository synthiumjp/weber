"""Writes sweep_models.json: the model registry shared by sweep_orchestrate.py and sweep_summary.py (python -I make_registry.py).
Fields: key (= layer_table tag), repo (the Hub repo the files come from), official (the repo cited), family, group (generation group, H-S2), params_B (as in hs2_power.py / the plan),
role, seen, flag_D, grid (grid of the confirmatory analysis), mode (extractor mode), order (position in the registered extraction order of plan section 10; None = after the list),
pair (instruct partner), digit_split_family (H-S6)."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
M = []
# commit shas (40 characters) of the registered revisions: scale_plan/v04/licence_src/COMMITS.txt (read 2026-12-09; equal to falcon3_meta.json for Falcon3); step-0 branches are resolved once by --resolve-pins and read back from pins.json
COMMITS = dict(l.split() for l in open(os.path.join(HERE, "..", "scale_plan", "v04", "licence_src", "COMMITS.txt")) if l.strip())
PINS = json.load(open(os.path.join(HERE, "pins.json"))) if os.path.exists(os.path.join(HERE, "pins.json")) else {}
def add(key, repo, family, group, params, role, order=None, **kw):
    d = dict(key=key, repo=repo, official=kw.pop("official", repo), family=family, group=group, params_B=params, role=role, seen=kw.pop("seen", False), flag_D=kw.pop("flag_D", False),
             grid=kw.pop("grid", "G999"), mode=kw.pop("mode", "single"), order=order, hf_mirror=kw.pop("hf_mirror", False)); d.update(kw)
    rk = repo.replace("/", "__")
    if d.get("revision"): d["rev"] = (PINS.get(f"{repo}@{d['revision']}") or {}).get("sha")        # branch (step0): sha after --resolve-pins, None before
    else: d["rev"] = COMMITS[rk]
    if d["hf_mirror"]: d["official_rev"] = COMMITS[d["official"].replace("/", "__")]
    M.append(d)
# Llama (mirrors: NousResearch, byte-identical to meta-llama; 3.2-3B special assembly, plan 2.3)
add("Llama-3.2-1B", "NousResearch/Llama-3.2-1B", "Llama", "L3.2", 1.236, "T1", 2, official="meta-llama/Llama-3.2-1B", flag_D=True, hf_mirror=True)
add("Llama-3.2-3B", "unsloth/Llama-3.2-3B", "Llama", "L3.2", 3.213, "T1", 8, official="meta-llama/Llama-3.2-3B", flag_D=True, hf_mirror=True, special="llama32_3b_mirror")
add("Llama-3.1-8B", "NousResearch/Meta-Llama-3.1-8B", "Llama", "L3.1", 8.03, "T1", 10, official="meta-llama/Llama-3.1-8B", hf_mirror=True)
add("Llama-3.1-70B", "NousResearch/Meta-Llama-3.1-70B", "Llama", "L3.1", 70.55, "T1", 17, official="meta-llama/Llama-3.1-70B", hf_mirror=True, window="declared")
add("Meta-Llama-3-8B", "NousResearch/Meta-Llama-3-8B", "Llama", "L3.0", 8.03, "seen", None, official="meta-llama/Meta-Llama-3-8B", seen=True, hf_mirror=True)
add("Meta-Llama-3-8B-Instruct", "NousResearch/Meta-Llama-3-8B-Instruct", "Llama", "L3.0", 8.03, "pair_inst", 18, official="meta-llama/Meta-Llama-3-8B-Instruct", pair="Meta-Llama-3-8B", hf_mirror=True)
# OLMo
add("OLMo-2-0425-1B", "allenai/OLMo-2-0425-1B", "OLMo", "O2", 1.485, "T1", 3)
add("OLMo-2-1124-7B", "allenai/OLMo-2-1124-7B", "OLMo", "O2", 7.30, "T1", 6)
add("OLMo-2-1124-13B", "allenai/OLMo-2-1124-13B", "OLMo", "O2", 13.72, "T1", 14)
add("Olmo-3-1125-32B", "allenai/Olmo-3-1125-32B", "OLMo", "O3", 32.23, "T1", 16, window="declared")
add("Olmo-3-1025-7B", "allenai/Olmo-3-1025-7B", "OLMo", "O3", 7.30, "seen", None, seen=True)
add("Olmo-3-7B-Instruct", "allenai/Olmo-3-7B-Instruct", "OLMo", "O3", 7.30, "pair_inst", 19, pair="Olmo-3-1025-7B")
# Pythia (M555 only; digit-split mode with merged space; no BOS)
for i, (s, p, o) in enumerate((("160m", 0.213, 1), ("410m", 0.506, 7), ("1b", 1.079, 5), ("2.8b", 2.909, 9), ("6.9b", 6.99, 12), ("12b", 12.0, 15))):
    add(f"pythia-{s}", f"EleutherAI/pythia-{s}", "Pythia", "P", p, "T1", o, grid="M555", mode="digit_split_m555")
# Pythia step-0 (the actual initialisation of the trained model = the GPT-NeoX random-init baseline, plan 2.4/7.1); safetensors only, never pickle
for s_, o in (("160m", 1.1), ("410m", 7.1), ("1b", 5.1), ("2.8b", 9.1), ("6.9b", 12.1), ("12b", 15.1)):
    add(f"pythia-{s_}@step0", f"EleutherAI/pythia-{s_}", "Pythia", "RI", None, "step0", o, grid="M555", mode="digit_split_m555", revision="step0", layer_tag=f"pythia-{s_}", note="random-init baseline for GPT-NeoX", arch="GPT-NeoX", ri_reference=f"pythia-{s_}")
# Granite 4.1
for s, p, o in (("3b", 3.4, 4), ("8b", 8.4, 11), ("30b", 28.9, 15.5)):
    add(f"granite-4.1-{s}-base", f"ibm-granite/granite-4.1-{s}-base", "Granite", "G", p, "T1", o)
# descriptive
add("Phi-4-mini-instruct", "microsoft/Phi-4-mini-instruct", "Phi-4", "P4", 3.84, "descr_single", 20, note="instruct-only, own tokenizer")
add("phi-4", "microsoft/phi-4", "Phi-4", "P4", 14.66, "descr_single", 21, note="instruct-only, own tokenizer")
for s, p in (("0.5B", 0.49), ("1.5B", 1.54), ("3B", 3.09), ("7B", 7.62), ("14B", 14.77), ("32B", 32.76)):
    add(f"Qwen2.5-{s}", f"Qwen/Qwen2.5-{s}", "Qwen", "Q", p, "descr_digit" if s != "7B" else "descr_digit_seen", 22, mode="digit_split", seen=(s == "7B"), digit_split_family="Qwen")
add("Qwen2.5-7B-Instruct", "Qwen/Qwen2.5-7B-Instruct", "Qwen", "Q", 7.62, "pair_inst", 23, mode="digit_split", pair="Qwen2.5-7B", digit_split_family="Qwen")
# Falcon3 (v0.5): DESCRIPTIVE second digit-split family for H-S6; not in H-S1/H-S3 tallies, not in H-S2; ladder derived from the 7B (see plan 2.3c)
for s, p, o, pr in (("1B", 1.669, 24, "pruned+distilled (card: from 3B, and 3B/7B)"), ("3B", 3.228, 25, "pruned+distilled from 7B"), ("7B", 7.456, 26, "pretrained 14T"), ("10B", 10.306, 27, "depth-upscaled from 7B + 2T")):
    add(f"Falcon3-{s}-Base", f"tiiuae/Falcon3-{s}-Base", "Falcon3", "F3", p, "descr_digit", o, mode="digit_split", digit_split_family="Falcon3", provenance=pr)
# random-init (config + tokenizer only; arch key of randinit_filed_table.json); Pythia uses step0 branches (no entry here)
for arch, tag, repo in (("OLMo-2", "OLMo-2-0425-1B", "allenai/OLMo-2-0425-1B"), ("Olmo-3", "Olmo-3-1025-7B", "allenai/Olmo-3-1025-7B"), ("Granite", "granite-4.1-3b-base", "ibm-granite/granite-4.1-3b-base"),
                        ("Llama", "Meta-Llama-3-8B", "NousResearch/Meta-Llama-3-8B")):
    for s in (0, 1, 2):
        add(f"randinit:{arch}:s{s}", repo, {"OLMo-2": "OLMo", "Olmo-3": "OLMo", "Granite": "Granite", "Llama": "Llama"}[arch], "RI", None, "randinit", arch=arch, seed=s, layer_tag=tag, seen=(arch == "Llama"),
            ri_reference=tag, mode="randinit", config_only=True, order={"OLMo-2": 3.1, "Olmo-3": 6.1, "Granite": 4.1, "Llama": None}[arch] if s == 0 else {"OLMo-2": 3.2, "Olmo-3": 6.2, "Granite": 4.2, "Llama": None}[arch] if s == 1 else {"OLMo-2": 3.3, "Olmo-3": 6.3, "Granite": 4.3, "Llama": None}[arch])
import layer_table
for m in M:
    e = layer_table.entry(m.get("layer_tag", m["key"])); m["d"], m["L"] = e["d"], e["L"]
if __name__ == "__main__":
    json.dump(M, open(os.path.join(HERE, "sweep_models.json"), "w"), indent=1)
    n_t1 = [m for m in M if m["role"] == "T1"]; print(len(M), "entries;", len(n_t1), "T1 new")
    from collections import Counter; print(Counter(m["family"] for m in n_t1))
