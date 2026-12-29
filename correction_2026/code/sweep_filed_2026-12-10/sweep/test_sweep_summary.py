"""Tests of sweep_summary.py (WSL CPU, seconds). python -I test_sweep_summary.py [WORKDIR]
A. STORED SEEN-MODEL DATA (Study 1 / plan v0.4 outputs, linked into a data dir): the summary must reproduce the plan's numbers:
   Llama-3-8B and Olmo-3-7B R2/early a_fe/a_ref on M555 2.17 [1.98, 2.31] and 1.52 [1.39, 1.61]; on G999 1.08 and 0.94; H-S3 t_H 3.64 / 3.14 / 9.08 (Qwen), p_N clean 0.001, present;
   random-init seeds 0-2 not present (upper bound 0.63); WF arm -0.009 / -0.517 / -0.852 (Llama R2/early), r2 floor; k(4/4/6/3) = 15; H-S2 leverage 0.53 / 0.71 / 2.28 (total 3.52) with
   Pythia share 65% (74% without the 70B) for this 16-model set and 58% (65%) for the registered 19-model design and SE(b) = 0.533 sigma for the S1 set.
B. SYNTHETIC SWEEP (all 17 new + 2 seen models built from the stored templates with injected values): claim logic of H-S1, H-S2 slope recovery, tally, pairs, per-layer, forest."""
import copy, json, math, os, shutil, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import numpy as np
import sweep_summary as SS

work = sys.argv[1] if len(sys.argv) > 1 else "/tmp/sweep_summary_test"; shutil.rmtree(work, ignore_errors=True); os.makedirs(work)
S1 = os.path.join(ROOT, "study1"); V = os.path.join(ROOT, "scale_plan")
def link(dst_dir, name, src):
    os.makedirs(dst_dir, exist_ok=True); os.symlink(src, os.path.join(dst_dir, name))
reg = json.load(open(os.path.join(HERE, "sweep_models.json"))); ok = 0
def check(cond, msg):
    global ok
    assert cond, "FAILED: " + msg
    ok += 1; print("ok  ", msg)

# ---------------- A. stored seen-model data
A = os.path.join(work, "A_data")
for key, m555, g999, hs3, wfk in (("Meta-Llama-3-8B", "matched557/Meta-Llama-3-8B", "results_20261207/Meta-Llama-3-8B", "hs3_llama_g999.json", "llama"),
                                  ("Olmo-3-1025-7B", "matched557/Olmo-3-1025-7B", "results_20261207/Olmo-3-1025-7B", "hs3_olmo_g999.json", "olmo")):
    d = os.path.join(A, key)
    link(d, "results_m555.json", f"{V}/v02/{m555}/results.json"); link(d, "results_g999.json", f"{S1}/{g999}/results.json"); link(d, "hs3_g999.json", f"{V}/v03/hs3_data/{hs3}")
    link(d, "wf_R2_early.json", f"{V}/v04/wf_review_json/wf_target_{wfk}_R2_early.json"); link(d, "wf_R2_late.json", f"{V}/v04/wf_review_json/wf_target_{wfk}_R2_late.json")
d = os.path.join(A, "Qwen2.5-7B"); link(d, "results_g999.json", f"{S1}/results_descr_20261207/Qwen2.5-7B/primary/results.json"); link(d, "hs3_g999.json", f"{V}/v03/hs3_data/hs3_qwen_g999.json")
for s in (0, 1, 2):
    d = os.path.join(A, f"randinit_Llama_s{s}"); link(d, "results_g999.json", f"{S1}/results_randinit_20261207/s{s}/results.json"); link(d, "hs3_g999.json", f"{V}/v03/hs3_data/hs3_ri_s{s}_g999.json")
regA = [m for m in reg if m["key"] in ("Meta-Llama-3-8B", "Olmo-3-1025-7B", "Qwen2.5-7B") or m["key"].startswith("randinit:Llama")]
json.dump(regA, open(os.path.join(work, "regA.json"), "w"))
SA = SS.run(os.path.join(work, "regA.json"), A, os.path.join(work, "A_out"))
rows = {r["key"]: r for r in SA["hs1"]["rows"]}
L8, O7 = rows["Meta-Llama-3-8B"], rows["Olmo-3-1025-7B"]
check(abs(L8["ratio"] - 2.17) < 0.01 and abs(L8["ci"][0] - 1.98) < 0.01 and abs(L8["ci"][1] - 2.31) < 0.01, f"Llama-3-8B M555 a_fe/a_ref {L8['ratio']:.3f} [{L8['ci'][0]:.2f}, {L8['ci'][1]:.2f}] = 2.17 [1.98, 2.31]")
check(abs(O7["ratio"] - 1.52) < 0.01 and abs(O7["ci"][0] - 1.39) < 0.01 and abs(O7["ci"][1] - 1.61) < 0.01, f"Olmo-3-7B M555 a_fe/a_ref {O7['ratio']:.3f} [{O7['ci'][0]:.2f}, {O7['ci'][1]:.2f}] = 1.52 [1.39, 1.61]")
check(L8["status"] == "compressive" and O7["status"] == "compressive" and L8["seen"] and SA["hs1"]["N"] == 0, "both seen R2/early verdicts compressive; seen models are not in N")
g = lambda key, f: SS.cell_ratio(json.load(open(os.path.join(A, key, "results_g999.json"))), "R2/early")["ratio"]
check(abs(g("Meta-Llama-3-8B", 0) - 1.08) < 0.005 and abs(g("Olmo-3-1025-7B", 0) - 0.94) < 0.005, "G999 ratios 1.08 / 0.94")
check(abs(SS.r2e(json.load(open(os.path.join(A, "Meta-Llama-3-8B", "results_g999.json"))))["share_mag"] - 0.466) < 0.001 and 0.40 < L8["share_mag"] < 0.50, f"Llama share_mag G999 0.466 (stored), M555 {L8['share_mag']:.2f} (plan 5.0 a2: 0.46)")
H = SA["hs3"]
check(abs(H["Meta-Llama-3-8B"]["tH"] - 3.64) < 0.01 and H["Meta-Llama-3-8B"]["df"] == 7 and H["Meta-Llama-3-8B"]["present"], "H-S3 Llama t_H 3.64 (df 7), present")
check(abs(H["Olmo-3-1025-7B"]["tH"] - 3.14) < 0.01 and H["Olmo-3-1025-7B"]["present"], "H-S3 Olmo t_H 3.14, present")
check(abs(H["Qwen2.5-7B"]["tH"] - 9.08) < 0.01, "H-S3 Qwen t_H 9.08")
check(abs(H["Meta-Llama-3-8B"]["pN"] - 0.001) < 0.0006 or H["Meta-Llama-3-8B"]["pN"] < 0.002, f"clean-N p_N {H['Meta-Llama-3-8B']['pN']:.4f} ~ 0.001 (|N| {H['Meta-Llama-3-8B']['nN']})")
check(H["Meta-Llama-3-8B"]["nN"] == 675, "|N| clean = 675 on G999")
ri = SA["randinit"]["Llama"]
check(ri["K"] == 3 and ri["n_present"] == 0 and abs(ri["upper95"] - 0.632) < 0.002, f"random-init Llama: 0 of 3 present, upper bound {ri['upper95']:.3f} = 0.63")
check([round(h["tH"], 2) for h in (SS.hs3_cell(json.load(open(os.path.join(A, f"randinit_Llama_s{s}", "hs3_g999.json")))) for s in range(3))] == [0.10, 1.83, 0.77], "random-init t_H 0.10 / 1.83 / 0.77")
wf = SA["wf"]["Meta-Llama-3-8B|R2_early"]
check(abs(wf["ln"]["wf"] + 0.009) < 0.0015 and abs(wf["sqrt"]["wf"] + 0.517) < 0.002 and abs(wf["lin"]["wf"] + 0.852) < 0.002, f"WF Llama R2/early {wf['ln']['wf']:+.3f} / {wf['sqrt']['wf']:+.3f} / {wf['lin']['wf']:+.3f}")
check(abs(wf["decoder_free"]["slope"] - 0.0027) < 0.0002 and all(wf[t]["reported"] for t in ("ln", "sqrt", "lin")), "decoder-free slope +0.0027; r2 >= 0.90 so all reported")
wfo = SA["wf"]["Olmo-3-1025-7B|R2_early"]; check(abs(wfo["ln"]["wf"] - 0.040) < 0.002 and abs(wfo["lin"]["wf"] + 0.726) < 0.002, "WF Olmo R2/early +0.040 (ln) and -0.726 (n)")
check(set(SA["per_layer"]) >= {"Meta-Llama-3-8B|R2/early", "Olmo-3-1025-7B|R2/late"} and sorted(SA["per_layer"]["Meta-Llama-3-8B|R2/early"]) == [1, 3, 5, 8], "per-layer profile layers [1, 3, 5, 8]")
import count_rules_v04 as CR
check(CR.k_cal((4, 6, 4, 3)) == 15 and CR.k_cal((3, 4, 6, 3)) == 14 and CR.k_cal((4, 4, 6, 2)) == 15 and CR.k_cal((4, 4, 6, 0)) == 13, "k(N): 4/4/6/3 -> 15, 3/4/6/3 -> 14, 4/4/6/2 -> 15, 4/4/6/0 -> 13 (registered table)")
# H-S2 design leverage and SE(b): the S1 set of hs2_power.py (14 new + Llama-3-8B + Olmo-3-7B seen)
byk = {m["key"]: m for m in reg}
S1set = [m for m in reg if (m["role"] == "T1") or m["key"] in ("Meta-Llama-3-8B", "Olmo-3-1025-7B")]; S1set = [m for m in S1set if m["family"] != "Granite"]
lv = SS.leverage(S1set)
check(len(S1set) == 16 and abs(lv["ss"]["Llama"] - 0.53) < 0.01 and abs(lv["ss"]["OLMo"] - 0.71) < 0.01 and abs(lv["ss"]["Pythia"] - 2.28) < 0.01 and abs(lv["total"] - 3.52) < 0.02, f"leverage S1: {({k: round(v, 2) for k, v in lv['ss'].items()})}, total {lv['total']:.2f} = 0.53 / 0.71 / 2.28 / 3.52")
check(abs(lv["share"]["Pythia"] - 0.65) < 0.01, f"Pythia share with the 70B {lv['share']['Pythia']:.2f} = 65%")
lv2 = SS.leverage([m for m in S1set if m["key"] != "Llama-3.1-70B"]); check(abs(lv2["share"]["Pythia"] - 0.74) < 0.01 and abs(lv2["total"] - 3.08) < 0.02, f"Pythia share without the 70B {lv2['share']['Pythia']:.2f} = 74%, total {lv2['total']:.2f}")
l19 = SS.leverage([m for m in reg if m["role"] == "T1" or m["key"] in ("Meta-Llama-3-8B", "Olmo-3-1025-7B")]); l19b = SS.leverage([m for m in reg if (m["role"] == "T1" or m["key"] in ("Meta-Llama-3-8B", "Olmo-3-1025-7B")) and m["key"] != "Llama-3.1-70B"])
check(abs(l19["share"]["Pythia"] - 0.58) < 0.005 and abs(l19b["share"]["Pythia"] - 0.65) < 0.005, f"19-model design (registered): Pythia share {l19['share']['Pythia']:.3f} = 58%, without the 70B {l19b['share']['Pythia']:.3f} = 65%")
rr = SS.ols_b(S1set, np.random.default_rng(1).normal(1, 0.1, 16)); check(rr["rank"] == 7 and rr["df"] == 9 and abs(rr["se_unit"] - 0.533) < 0.002, f"S1: rank {rr['rank']}, df {rr['df']}, SE(b)/sigma {rr['se_unit']:.3f} = 0.533")
S3set = [m for m in reg if m["role"] == "T1" or m["key"] in ("Meta-Llama-3-8B", "Olmo-3-1025-7B")]; r3 = SS.ols_b(S3set, np.random.default_rng(2).normal(1, 0.1, len(S3set)))
check(len(S3set) == 19 and r3["rank"] == 8 and r3["df"] == 11 and abs(r3["se_unit"] - 0.503) < 0.002, f"S3 (with Granite): N 19, rank {r3['rank']}, df {r3['df']}, SE(b)/sigma {r3['se_unit']:.3f} = 0.503")

# ---------------- B. synthetic sweep
B = os.path.join(work, "B_data"); rng = np.random.default_rng(7)
tmpl_res = json.load(open(f"{V}/v02/matched557/Meta-Llama-3-8B/results.json")); tmpl_g = json.load(open(f"{V}/v03/hs3_data/hs3_llama_g999.json")); tmpl_p = json.load(open(f"{V}/v03/hs3_data/hs3_llama_g557.json"))
absent_g = json.load(open(f"{V}/v03/hs3_data/hs3_ri_s0_g999.json")); absent_p = json.load(open(f"{V}/v03/hs3_data/hs3_ri_s0_g557.json"))
def mk_res(ratio, compressive=True, ident=True, se=0.05, layers=None, share=0.4):
    r = copy.deepcopy(tmpl_res); c = r["cells"]["R2/early"]; x = c["verdict"]["ctx"]; ar = x["a_ref"]
    x["a_over_a_ref"] = ratio; x["a_fe"] = ratio * ar; x["a_fe_ci"] = [(ratio - 1.96 * se) * ar, (ratio + 1.96 * se) * ar]
    x["raw"] = "compressive" if compressive else "neither"; x["verdict"] = "compressive magnitude" if compressive else "linear-or-nothing"; x["power_at_s_ref"] = 1.0 if ident else 0.3; x["identifiable"] = ident
    c["descriptive"]["decomp_seven"]["share_mag"] = share; return r
BETA = 0.3                          # injected slope of the ratio per decade of parameters
compr = {k: True for k in byk if byk[k]["role"] in ("T1", "seen")}
def build(root, compr, beta=BETA, unident=()):
    shutil.rmtree(root, ignore_errors=True)
    for m in reg:
        if m["role"] not in ("T1", "seen", "pair_inst") or m["family"] not in ("Llama", "OLMo", "Pythia", "Granite"): continue
        d = os.path.join(root, m["key"]); os.makedirs(d)
        base = {"Llama": 1.5, "OLMo": 1.2, "Pythia": 1.8, "Granite": 1.0}[m["family"]] + (0.1 if m["group"] in ("L3.2", "O3") else 0)
        ratio = base + beta * (math.log10(m["params_B"]) - 0.5) if m["role"] != "pair_inst" else byk[m["pair"]]["params_B"] * 0 + 1.4
        ok_ = compr.get(m["key"], True); res = mk_res(ratio, compressive=ok_ or False, ident=(m["key"] not in unident), share=0.3 + 0.02 * math.log10(m["params_B"]))
        if m["key"] in unident: res["cells"]["R2/early"]["verdict"]["ctx"]["raw"] = "neither"
        json.dump(res, open(os.path.join(d, "results_m555.json"), "w"))
        if m["family"] != "Pythia": json.dump(tmpl_g if ok_ else absent_g, open(os.path.join(d, "hs3_g999.json"), "w"))
        else: json.dump(tmpl_p if ok_ else absent_p, open(os.path.join(d, "hs3_g557.json"), "w"))
        if m["role"] == "pair_inst": pass
build(B, compr)
regB = os.path.join(work, "regB.json"); json.dump([m for m in reg if m["role"] in ("T1", "seen", "pair_inst") and m["family"] in ("Llama", "OLMo", "Pythia", "Granite")], open(regB, "w"))
SB = SS.run(regB, B, os.path.join(work, "B_out"))
h1 = SB["hs1"]; check(h1["N"] == 17 and h1["X"] == 17 and h1["k"] == 15 and h1["claim"] is True and h1["composition"] == {"Llama": 4, "OLMo": 4, "Pythia": 6, "Granite": 3}, f"synthetic: N 17, X 17, k 15 -> claim")
p = SB["hs2"]["m555"]["primary"]; check(p["n"] == 19 and p["df"] == 11 and abs(p["b"] - BETA) < 1e-6 and p["trend_language"], f"synthetic H-S2: N 19, df 11, b = {p['b']:.6f} (injected {BETA}), trend language on")
for k in ("plus_log10_d_and_L", "drop_D_models", "drop_llama_70B", "new_only"): check(SB["hs2"]["m555"][k].get("b") is not None, f"sensitivity {k}: N {SB['hs2']['m555'][k]['n']}, df {SB['hs2']['m555'][k].get('df')}, b {SB['hs2']['m555'][k]['b']:.3f}")
check(os.path.exists(os.path.join(work, "B_out", "forest_hs1_m555.png")) and os.path.exists(os.path.join(work, "B_out", "summary.md")), "forest plot and summary.md written")
check(SB["hs3_tally"]["N"] == 11 and SB["hs3_tally"]["X"] == 11, "H-S3 descriptive tally 11 of 11 on the 11 non-Pythia G999 models")
for fail in (("pythia-160m", "pythia-410m", "Llama-3.1-70B"), ("pythia-160m", "pythia-410m")):
    c2 = {k: (k not in fail) for k in compr}; build(B, c2); r2 = SS.run(regB, B, os.path.join(work, "B_out2"))["hs1"]
    check(r2["X"] == 17 - len(fail) and r2["claim"] == (17 - len(fail) >= 15 and r2["family_majority_clause"]), f"claim logic with {len(fail)} failures: X = {r2['X']}, k = {r2['k']}, claim {r2['claim']}")
c3 = {k: (k not in ("pythia-160m", "pythia-410m", "pythia-1b", "pythia-2.8b")) for k in compr}; build(B, c3); r3_ = SS.run(regB, B, os.path.join(work, "B_out3"))["hs1"]
check(r3_["claim"] is False, f"Pythia family-majority clause: X = {r3_['X']}, majority clause {r3_['family_majority_clause']}, claim {r3_['claim']}")
build(B, compr, unident=("pythia-160m", "granite-4.1-3b-base")); r4 = SS.run(regB, B, os.path.join(work, "B_out4"))["hs1"]
check(r4["N"] == 15 and r4["composition"]["Granite"] == 2 and r4["composition"]["Pythia"] == 5 and r4["k"] == CR.k_cal((4, 4, 5, 2)) and len(r4["unidentifiable"]) == 2, f"unidentifiable models leave N: composition {list(r4['composition'].values())}, k = {r4['k']} for the realised composition")
check(any(r["delta_ratio"] and "UNPAIRED" in r["delta_ratio"]["method"] for r in SB["hs5"]) , "H-S5 without pair_reps.json falls back to the labelled unpaired approximation")
PD = os.path.join(B, "Meta-Llama-3-8B-Instruct")
json.dump(dict(grid="M555", ratio_delta=list(np.random.default_rng(3).normal(0.1, 0.05, 200)), S_round_delta=[99.0] * 200), open(os.path.join(PD, "pair_reps_m555.json"), "w"))
json.dump(dict(grid="G999", ratio_delta=[-99.0] * 200, S_round_delta=list(np.random.default_rng(4).normal(0.0, 0.05, 200))), open(os.path.join(PD, "pair_reps_g999.json"), "w"))
build_ok = SS.run(regB, B, os.path.join(work, "B_out5"))
pr5 = [r for r in build_ok["hs5"] if r["instruct"] == "Meta-Llama-3-8B-Instruct"][0]
check(pr5["delta_ratio"]["method"].startswith("paired context bootstrap (M555") and abs(pr5["delta_ratio"]["ci"][0]) < 1 and pr5["delta_S_round"]["method"].startswith("paired context bootstrap (G999") and abs(pr5["delta_S_round"]["ci"][1]) < 1,
      "H-S5: a_fe/a_ref interval from the M555 pair file and S_round interval from the G999 file (decoy values of the wrong grid unused)")
json.dump(dict(grid="G999", ratio_delta=list(np.random.default_rng(3).normal(0.1, 0.05, 200))), open(os.path.join(PD, "pair_reps_m555.json"), "w"))
w5 = SS.run(regB, B, os.path.join(work, "B_out5b"))
check([r for r in w5["hs5"] if r["instruct"] == "Meta-Llama-3-8B-Instruct"][0]["delta_ratio"]["method"].startswith("UNPAIRED"), "H-S5: a pair file built on the wrong grid is refused (unpaired fallback, labelled)")
os.remove(os.path.join(PD, "pair_reps_m555.json")); os.remove(os.path.join(PD, "pair_reps_g999.json"))

# ---------------- C. exclusions (registration section 4): k for the realised composition
build(B, compr)
def run_excl(excl, tag):
    out = os.path.join(work, "C_" + tag); return SS.run(regB, B, out, excluded=excl)
c0 = SS.run(regB, B, os.path.join(work, "C_none"), excluded={})
check(c0["hs1"]["N"] == 17 and c0["hs1"]["k"] == 15, "no exclusion: N 17, k 15")
shutil.rmtree(os.path.join(B, "Llama-3.1-70B")); ci = SS.run(regB, B, os.path.join(work, "C_incomplete"))
check(ci["hs1"]["claim"] is None and "INCOMPLETE" in ci["hs1"]["reading"], "a Tier-1 model without results and without an exclusion record gives INCOMPLETE")
c1 = run_excl({"Llama-3.1-70B": "extraction failed after one retry (test)"}, "70b")
check(c1["hs1"]["N"] == 16 and list(c1["hs1"]["composition"].values()) == [3, 4, 6, 3] and c1["hs1"]["k"] == 14 and c1["hs1"]["claim"] is True, "exclude Llama-3.1-70B: N 16, 3/4/6/3, k 14, claim computed (not INCOMPLETE)")
check("Llama-3.1-70B" in open(os.path.join(work, "C_70b", "summary.md")).read().split("## 1.")[0], "the exclusion list is printed at the top of summary.md")
build(B, compr)
c2 = run_excl({"Llama-3.1-70B": "x", "Llama-3.2-1B": "x"}, "two_llama"); check(list(c2["hs1"]["composition"].values()) == [2, 4, 6, 3] and c2["hs1"]["k"] == CR.k_cal((2, 4, 6, 3)) == 14, "exclude two Llama models: 2/4/6/3, k 14")
c3 = run_excl({k: "licence not accepted (test)" for k in ("granite-4.1-3b-base", "granite-4.1-8b-base", "granite-4.1-30b-base")}, "nogranite")
check(c3["hs1"]["N"] == 14 and list(c3["hs1"]["composition"].values()) == [4, 4, 6, 0] and c3["hs1"]["k"] == CR.k_cal((4, 4, 6, 0)) == 13, f"drop the Granite family: composition {list(c3['hs1']['composition'].values())}, k {c3['hs1']['k']}")
c4 = run_excl({"pythia-160m": "tokenizer preflight (test)", "Olmo-3-1125-32B": "licence (test)"}, "pyth_olmo"); check(list(c4["hs1"]["composition"].values()) == [4, 3, 5, 3] and c4["hs1"]["k"] == CR.k_cal((4, 3, 5, 3)), f"exclude a Pythia and an OLMo model: k {c4['hs1']['k']} for 4/3/5/3")
c5 = run_excl({"pythia-12b": "fp16 storage gate (test)"}, "fp16"); check(c5["hs1"]["N"] == 16 and c5["hs1"]["k"] == 14, "exclude pythia-12b (fp16 gate): N 16 (4/4/5/3), k 14")
try: run_excl({"no-such-model": "x"}, "unk"); check(False, "unknown key")
except SystemExit: check(True, "an unknown excluded key is refused")
json.dump({"pythia-12b": "x"}, open(os.path.join(work, "excl.json"), "w")); c6 = SS.run(regB, B, os.path.join(work, "C_file"), excluded=os.path.join(work, "excl.json")); check(c6["hs1"]["N"] == 16, "--excluded accepts a JSON file")
build(B, compr)
# ---------------- D. H-S4, H-S6 rank test, step-0 baseline summary
D = os.path.join(work, "D_data"); shutil.copytree(B, D)
for m in reg:
    if m["role"] in ("descr_digit", "descr_digit_seen") or m["role"] == "step0":
        d = os.path.join(D, m["key"].replace(":", "_")); os.makedirs(d, exist_ok=True)
        if m["role"] == "step0":
            json.dump(mk_res(0.2, compressive=False), open(os.path.join(d, "results_m555.json"), "w")); json.dump(absent_p, open(os.path.join(d, "hs3_g557.json"), "w"))
        else: json.dump(absent_g if m["family"] == "Falcon3" else tmpl_g, open(os.path.join(d, "hs3_g999.json"), "w"))
for m in reg:
    if m["role"] == "T1" or m["key"] in ("Meta-Llama-3-8B", "Olmo-3-1025-7B"):
        d = os.path.join(D, m["key"]); res = json.load(open(os.path.join(d, "results_m555.json")))
        cl = copy.deepcopy(tmpl_res["cells"]["R2/early"]); res["cells"]["R2/late"] = cl; json.dump(res, open(os.path.join(d, "results_m555.json"), "w"))
        json.dump(dict(flip_rate=0.27), open(os.path.join(d, "flip_R2_late_m555.json"), "w"))
regD = os.path.join(work, "regD.json"); json.dump([m for m in reg if m["role"] in ("T1", "seen", "pair_inst", "descr_digit", "descr_digit_seen", "step0") and m["family"] in ("Llama", "OLMo", "Pythia", "Granite", "Qwen", "Falcon3", "RI")], open(regD, "w"))
SD = SS.run(regD, D, os.path.join(work, "D_out"))
h4 = SD["hs4"]; check(len(h4["rows"]) >= 19 and "m555" in h4["spearman"] and all(r["flip_rate"] == 0.27 for r in h4["rows"] if r["grid"] == "m555") and all("verdict" in r and r["ratio"] is not None for r in h4["rows"]), f"H-S4 table: {len(h4['rows'])} rows with verdict, a_fe/a_ref [CI], flip rate; Spearman {h4['spearman']['m555']['n']} models")
check("hs6_rank" in SD and set(SD["hs6_rank"]) == {"S_round", "tH"} and SD["hs6_rank"]["S_round"]["n_digit"] == 10 and SD["hs6_rank"]["S_round"]["n_t1"] == 11, f"H-S6 rank test: {SD['hs6_rank']['S_round']['n_digit']} digit-split vs {SD['hs6_rank']['S_round']['n_t1']} Tier-1 (Qwen x 6 incl. seen, Falcon3 x 4; 11 new G999 models)")
g = SD["randinit"]["GPT-NeoX"]; check(g["K"] == 6 and g["n_present"] == 0 and g["n_compressive"] == 0 and g["n_with_verdict"] == 6 and abs(g["upper95"] - (1 - 0.05 ** (1 / 6))) < 1e-9, f"step-0 baseline summary: GPT-NeoX K = {g['K']}, present {g['n_present']}, compressive {g['n_compressive']}, upper bound {g['upper95']:.2f}")
check(len(g["paired_contrast_S_round"]) == 6, "step-0: paired contrast per size against its own trained reference")
for m in reg:
    if (m["role"] == "T1" or m["key"] in ("Meta-Llama-3-8B", "Olmo-3-1025-7B")) and m["family"] != "Pythia":
        json.dump(mk_res(1.5 - 0.3 * (math.log10(m["params_B"]) - 0.5), se=0.02), open(os.path.join(D, m["key"], "results_g999.json"), "w"))
SG = SS.run(regD, D, os.path.join(work, "D_out2"))
check(SG["hs2"]["grid_reading"].startswith("grid-dependent") and not any(v.get("trend_language") for g_ in ("m555", "g999") for v in SG["hs2"][g_].values()), "opposite slopes on the two grids: reading grid-dependent and trend language off in every variant")
check(SG["hs2"]["m555"]["primary"].get("trend_language_note", "").startswith("suppressed"), "suppression is recorded")
print(f"ALL {ok} CHECKS PASSED")
