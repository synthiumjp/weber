"""Round trip: a synthetic observer's responses are written in the stored logit format (float32 l0, l1 per pass), bis_analyze turns them into Y and runs the frozen rule; the result must equal what
bisect_rule.label_model returns directly on the same Y (same design, seed and resid table). Also: analysis files, gate reasons, per-ratio table, finished-run checks, row mapping of the two assignments."""
import csv, json, os, sys, zlib
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, pytest
import bis_common as BC, bis_prompts as BP, bis_analyze as AN, bis_testutil as TU

R = AN.load_rule(); ST = BP.load()
NB = 60

def direct(Y, set_name, key, nboot=NB):
    seed = R.seed_for(key); design = ST.design_for_rule(set_name)
    return AN.tolist(R.label_model(Y, design, seed=seed, resid_table=AN.resid_table(R, BC.STIM_DIR, set_name), nboot=nboot))

@pytest.mark.parametrize("set_name,kw", [("common", dict(p=0.0)), ("extended", dict(p=1.0)), ("extended", dict(p=0.0, noise=0.05)), ("common", dict(p=0.5, noise=0.05))])
def test_roundtrip_equals_direct_rule(set_name, kw):
    key = f"obs-{set_name}-{kw['p']}"; Y = TU.observer_Y(ST, set_name, np.random.default_rng(7), **kw); arr = TU.write_stored(ST, set_name, Y)
    A = AN.analyze(arr, ST, set_name, key, R, nboot=NB); want = direct(Y, set_name, key)
    assert A["result"] == want                                         # every number of the rule's output, bootstrap included
    assert A["label"] == want["label"] and A["set"] == set_name and A["result"]["rule"] == R.RULE_VERSION
    assert A.get("function_rebuild_max_abs_diff_in_bisection_point", 0.0) < 1e-9          # the functions rebuilt for display reproduce the rule's own bisection points
    # the Y rebuilt from the stored array is exactly the direct Y
    Y2 = AN.build_Y(ST, set_name, arr)
    for j in Y: assert np.array_equal(Y2[j], Y[j])
    print(f"ROUNDTRIP {key}: label {A['label']}, p {A['result'].get('p_nobias')}, usable {A['result'].get('n_usable')}/{A['result'].get('n_fit')}")

def test_geometric_and_arithmetic_observers_get_their_labels_at_low_noise():
    for p, lab in ((0.0, AN.LABELS["near_geometric"]), (1.0, AN.LABELS["near_arithmetic"])):
        Y = TU.observer_Y(ST, "extended", np.random.default_rng(3), p=p, noise=0.03); A = AN.analyze(TU.write_stored(ST, "extended", Y), ST, "extended", "k", R, nboot=NB)
        assert A["label"] == lab and abs(A["result"]["p_nobias"] - p) < 0.2, (p, A["label"], A["result"]["p_nobias"])

def test_unusable_observers_have_a_reason_for_each_gate():
    cases = {"flat": dict(flat=True, label_bias=0.0, recency=0.0), "anchors flipped": dict(anchor_flip=True)}
    for name, kw in cases.items():
        Y = TU.observer_Y(ST, "common", np.random.default_rng(5), p=0.0, **kw); arr = TU.write_stored(ST, "common", Y); A = AN.analyze(arr, ST, "common", "k", R, nboot=NB); want = direct(Y, "common", "k")
        assert A["result"] == want and A["label"] == "Unusable" and A["reason"], name
        g = A["gates"]; assert [x["gate"] for x in g] == ["1 anchors", "2 monotone function", "3 frames agree"] and g[0]["passed"] is False or g[1]["passed"] is False
        assert all(x["reason"] for x in g)
        if g[0]["passed"] is False: assert g[1]["passed"] is None and "not evaluated" in g[1]["reason"] and "0.9" in g[0]["reason"]
    # monotone gate: anchors are fine, the function inside is noise
    Y = TU.observer_Y(ST, "common", np.random.default_rng(5), p=0.0, noise=0.01)
    for j in Y: Y[j][1:-1] = np.round(np.random.default_rng(j).normal(0, 3, Y[j][1:-1].shape) * 64) / 64
    A = AN.analyze(TU.write_stored(ST, "common", Y), ST, "common", "k", R, nboot=NB); g = A["gates"]
    assert A["label"] == "Unusable" and g[0]["passed"] is True and g[1]["passed"] is False and "NOT met" in g[1]["reason"] and g[2]["passed"] is None, g
    # frames disagree: frame 3 and 4 follow an arithmetic observer, frames 1 and 2 a geometric one
    Yg = TU.observer_Y(ST, "extended", np.random.default_rng(9), p=-1.0, noise=0.02); Ya = TU.observer_Y(ST, "extended", np.random.default_rng(9), p=2.0, noise=0.02)
    for j in Yg: Yg[j][:, 2:] = Ya[j][:, 2:]
    A = AN.analyze(TU.write_stored(ST, "extended", Yg), ST, "extended", "k", R, nboot=NB); assert A["label"] == "Unusable" and A["reason"] == "frames disagree" and A["gates"][2]["passed"] is False and "range" in A["gates"][2]["reason"]

def test_assignment_mapping_uses_the_high_anchor_label():
    """A hand-made single cell: assignment 0 (low anchor carries the first label): y = l1 - l0; assignment 1: y = l0 - l1."""
    n = len(ST.cells("common")) * ST.n_frames * 2 * ST.n_orders; arr = np.zeros(n, TU.RUN.DTYPE); arr["l0"] = 1.0; arr["l1"] = 4.0
    Y = AN.build_Y(ST, "common", arr); j = ST.pair_ids("common")[0]
    assert (Y[j][:, :, 0, :] == 3.0).all() and (Y[j][:, :, 1, :] == -3.0).all() and Y[j].shape[1:] == (ST.n_frames, 2, ST.n_orders)
    assert [len(Y[q]) for q in ST.pair_ids("common")] == [len(ST._by_pair[q]) for q in ST.pair_ids("common")]
    with pytest.raises(ValueError): AN.build_Y(ST, "common", arr[:-1])

def test_run_directory_to_analysis_files(tmp_path):
    key = "obs-run"; Y = TU.observer_Y(ST, "extended", np.random.default_rng(11), p=0.0, noise=0.05); arr = TU.write_stored(ST, "extended", Y); d = tmp_path / "run"; h = TU.write_run_dir(str(d), arr, ST, "extended", key)
    a = AN.parse(["--run-dir", str(d), "--nboot", str(NB)]); assert AN.run(a, log=lambda s: None) == 0
    J = json.load(open(d / "analysis.json")); T = open(d / "analysis.txt").read()
    assert J["label"] and J["run_meta"]["logits_sha256"] == h and J["model_key"] == key and J["set"] == "extended" and J["nboot"] == NB and J["run_meta"]["stimuli_sha256"] == BC.stimulus_hashes() and J["run_meta"]["rule_sha256"] == BC.sha256_file(os.path.join(BC.SIMS_DIR, "bisect_rule.py"))
    assert J["result"] == json.loads(json.dumps(direct(Y, "extended", key))) and J["seed"] == R.seed_for(key)
    assert J["run_meta"]["frozen_problems"] == [] and len(J["run_meta"]["frozen_info"]) == 1 and "summarize.py" in J["run_meta"]["frozen_info"][0]
    assert [g["gate"] for g in J["gates"]] == ["1 anchors", "2 monotone function", "3 frames agree"] and all(g["reason"] for g in J["gates"])
    for s in ("GATES", "1 anchors", "2 monotone function", "3 frames agree", "PER-RATIO TABLE", "EVERY PAIR'S FUNCTION", "MAIN RESULT", "t harm", "t arith", "EXPONENT", "WEIGHT FIT", "RATIO CONTRAST", "PER FAMILY, PER FRAME AND PER LABEL ASSIGNMENT", "per label assignment", "DISPLAYED, NO LABEL",
              "recency", "WORDING ALLOWED", "amplitude", "two coefficients", "summed probability of the two labels per pass"): assert s in T, s
    for s in ("NOT COMPUTED", "Hidden", "hidden", "outcome2", "missuper", "amp_size_slope", "category"[:0] + "Amplitude category"): assert s not in T, s
    assert "outcome2" not in J["result"] and "amp_size_slope" not in J["result"] and not [k for k in J["result"] if k.startswith("missuper")] and "theta_size" in J["result"] and "theta_ratio" in J["result"]
    fams = list(dict.fromkeys(q["family"] for q in ST.design_for_rule("extended"))); assert [r["family"] for r in J["per_ratio"]] == fams and {r["family"]: r["in_fit"] for r in J["per_ratio"]} == {f: bool(next(p["in_fit"] for p in ST.pairs if p["family"] == f)) for f in fams}
    assert len(J["functions"]) == len(ST.pair_ids("extended")) and all(len(v["x"]) == len(v["D"]) for v in J["functions"].values())
    assert J["readout"]["share_top_token_is_a_label"] >= 0.0 and J["wording"]["label_sentence"] and J["wording"]["frames_sentence"].startswith("Frames used:")
    for banned in BANNED: assert banned.lower() not in (J["wording"]["label_sentence"] + J["wording"]["frames_sentence"]).lower(), banned
    # label probability: median and range per frame, in the analysis and in the text; it enters no label
    ps = J["summed_label_probability"]; assert len(ps) == ST.n_frames and all(v["min"] <= v["median"] <= v["max"] and v["n"] == len(arr) // ST.n_frames for v in ps.values()) and "0.500 [0.500, 0.500]" in T
    # the main table
    rows = list(csv.DictReader(open(d / "position_by_ratio.csv"))); assert list(rows[0]) == AN.CSV_FIELDS and len(rows) == len(ST.pair_ids("extended")) == len(J["result"]["pairs"])
    for r, q in zip(rows, J["result"]["pairs"]):
        assert int(r["pair"]) == q["pair"] and r["family"] == q["family"] and float(r["t"]) == q["t"] and float(r["t_geometric"]) == 0.5 and float(r["t_harmonic"]) == q["t_harmonic"] and float(r["t_arithmetic"]) == q["t_arithmetic"]
        assert int(r["usable"]) == int(q["usable"]) and (r["t_lo"] != "") == bool(q["in_fit"] and q["usable"]) and (r["t_lo"] == "" or float(r["t_lo"]) <= float(r["t_hi"]))
        if r["t_lo"] != "": assert float(r["t_lo"]) <= 1.0 and float(r["t_hi"]) >= 0.0
    assert all(f"{q['pair']:4d} " in T for q in J["result"]["pairs"])
    assert J["interval_check_max_abs_diff_in_sd"] < 1e-9                  # the per-pair bootstrap re-run in the analysis code reproduces the rule's own t_boot_sd (same draws): the intervals are from the rule's bootstrap
    # an unfinished or altered run is refused
    open(d / "logits.npy", "ab").write(b"x"); assert AN.run(AN.parse(["--run-dir", str(d)]), log=lambda s: None) == 2
    os.remove(d / "done.json"); assert AN.run(AN.parse(["--run-dir", str(d)]), log=lambda s: None) == 2

BANNED = ("logarithmic", "log scale", "Weber's law", "Weber fraction", "ratio code", "human-like", "equivalent", "geometric scale", "linear number line", "no compression")

def test_default_bootstrap_and_label_wording_for_a_geometric_observer(tmp_path):
    Y = TU.observer_Y(ST, "extended", np.random.default_rng(2), p=0.0, noise=0.03); d = tmp_path / "run"; TU.write_run_dir(str(d), TU.write_stored(ST, "extended", Y), ST, "extended", "geo")
    assert AN.run(AN.parse(["--run-dir", str(d)]), log=lambda s: None) == 0; J = json.load(open(d / "analysis.json")); assert J["nboot"] == R.NBOOT == 400 and J["label"] == "Near the geometric mean"
    s = J["wording"]["label_sentence"]; p = J["result"]["p_nobias"]; ci = J["result"]["p_nobias_ci"]
    want = (f"In geo, the points of equal preference lay near the geometric mean of the anchors (power-mean exponent {p:.2f} [{ci[0]:.2f}, {ci[1]:.2f}], equal weights assumed), not near the arithmetic mean. Exponents below 0 are not excluded. "
            "An exponent of 0.5 with a weight of the high anchor of about 0.43 gives the same result in most simulated runs. A compressive scale, a linear scale with proportional spread, and similarity in token frequency are not separated.")
    assert s == want
    assert J["result"] == json.loads(json.dumps(direct(Y, "extended", "geo", nboot=400)))

def test_labels_come_from_one_place_and_equal_the_rules_own_strings():
    import re
    src = open(os.path.join(BC.SIMS_DIR, "bisect_rule.py"), encoding="utf-8").read(); used = set(re.findall(r'label="([^"]+)"', src)) | set(re.findall(r'out\["label"\] = "([^"]+)"', src))
    assert used == set(AN.LABELS.values()) and AN.LABELS["near_geometric"] == "Near the geometric mean" and AN.LABELS["near_arithmetic"] == "Near the arithmetic mean"
    assert not any("Geometric" == v or "Arithmetic" == v for v in AN.LABELS.values())
    for f in ("bis_analyze.py", "bis_orchestrate.py", "bis_run.py", "bis_common.py"):
        assert not re.search(r'"(Near the (geometric|arithmetic) mean|Not a single power mean)"', open(os.path.join(HERE, f), encoding="utf-8").read()), f      # only bis_settings.json spells them

def _wording(label_key, **res):
    base = dict(p_nobias=0.4, p_nobias_ci=[0.2, 0.6], kappa=0.1, kappa_ci=[0.05, 0.15], ratio_contrast=0.3, ratio_contrast_ci=[0.1, 0.5], step_share=0.5, bias_detected=False, ratio_dependent=False)
    base.update(res); return AN.wording(dict(result=base, label_key=label_key, reason=res.get("reason"), frames=[["T1", "arb"]] * 4, frames_used=[0, 1]), "M")["label_sentence"]

def test_every_sentence_of_plan_section_9():
    assert _wording("near_arithmetic", p_nobias=1.0, p_nobias_ci=[0.8, 1.2]) == ("In M, the points of equal preference lay near the arithmetic mean of the anchors (power-mean exponent 1.00 [0.80, 1.20], equal weights assumed), not near the geometric mean. Exponents above 1 are not excluded. "
        "An exponent of 0.5 with a weight of the high anchor of about 0.57 gives the same result in most simulated runs. A linear scale, coarse coding by leading digits and one-sided saturation are not separated.")
    assert _wording("between") == "The exponent was 0.40 [0.20, 0.60], between the means."
    assert _wording("outside", p_nobias=-0.5, p_nobias_ci=[-0.8, -0.2]) == "The exponent was -0.50 [-0.80, -0.20], below the geometric."
    assert _wording("outside", p_nobias=1.5, p_nobias_ci=[1.2, 1.8]) == "The exponent was 1.50 [1.20, 1.80], above the arithmetic."
    assert _wording("steps", step_share=0.62) == "0.62 of the functions' rise lay at hundreds boundaries. The exponent is not interpreted."
    tail = " (table). An anchor-side preference and a point that moves with the ratio are not separated. No comparison with human data is made."
    head = "The points were not described by one power mean with equal weights: "
    assert _wording("not_single", ratio_dependent=True) == head + "the equal-weight exponent differed between ratios near 2 and ratios of 4 or more by +0.30 [+0.10, +0.50]" + tail          # only check (b) fired
    assert _wording("not_single", bias_detected=True) == head + "the fitted weight of the high anchor was 0.60 [0.55, 0.65]" + tail                                                       # only check (a) fired
    assert _wording("not_single", bias_detected=True, ratio_dependent=True) == head + "the equal-weight exponent differed between ratios near 2 and ratios of 4 or more by +0.30 [+0.10, +0.50]; the fitted weight of the high anchor was 0.60 [0.55, 0.65]" + tail   # both
    assert _wording("unusable", reason="frames disagree") == "No statement about the point is possible for M. Reason: frames disagree."
    assert _wording("not_located").startswith("No statement about the point is possible for M. Reason: ")
    for k in ("near_geometric", "near_arithmetic", "between", "outside", "steps", "not_single", "unusable", "not_located"):
        s = _wording(k, bias_detected=True)
        for banned in BANNED: assert banned.lower() not in s.lower(), (k, banned)

def test_rules_seed_and_residual_table_equal_the_ones_of_the_first_version_of_this_code():
    """item 6: `seed_for` and `resid_log_freq` of the rule replace my own copies. The copies (crc32 of "bisect|"+key; the residual of ln count on a quadratic in ln n fitted to n >= 30, missing counts filled from the fit = residual 0) are rebuilt here."""
    for k in ("pythia-1b", "Olmo-3-1125-32B", "x"): assert R.seed_for(k) == zlib.crc32(f"bisect|{k}".encode())
    rows = list(csv.DictReader(open(os.path.join(BC.STIM_DIR, "frequencies.csv")))); n = np.array([int(r["n"]) for r in rows])
    for set_name, col in (("common", "pile_space_token_count_1_557"), ("extended", "open_text_mentions")):
        f = np.array([float(r[col]) if r[col] not in ("", "nan", "NaN") else np.nan for r in rows]); lf = np.full(1000, np.nan); ok = np.isfinite(f) & (f > 0); lf[n[ok]] = np.log(f[ok])
        m = np.isfinite(lf) & (np.arange(1000) >= 30); co = np.polyfit(np.log(np.arange(1000)[m]), lf[m], 2); sm = np.full(1000, np.nan); sm[1:] = np.polyval(co, np.log(np.arange(1, 1000))); lf = np.where(np.isfinite(lf), lf, sm)
        old = np.where(np.isfinite(lf - sm), lf - sm, 0.0); new = AN.resid_table(R, BC.STIM_DIR, set_name)
        assert new.shape == (1000,) and np.allclose(old, new, atol=1e-12), (set_name, float(np.abs(old - new).max()))
