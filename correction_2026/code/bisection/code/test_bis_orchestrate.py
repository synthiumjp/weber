"""Tests of bis_orchestrate.py: order, dry run is the default and touches nothing, the real run needs the flag and a matching filing record (refused without it, with a changed plan, changed code,
changed stimuli), interim look, cost ceiling, exclusions and technical failures, memory precondition, the monitored child (own process only), no token in downloads, weights deleted only after hashing and analysis."""
import hashlib, json, os, subprocess, sys
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import pytest
import bis_common as BC, bis_orchestrate as BO, bis_run as RUN, bis_prompts as BP
SO = BO.SO

@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(BO, "BIS_ROOT", str(tmp_path / "bis")); monkeypatch.setattr(BO, "STAGING", str(tmp_path / "staging")); plan = tmp_path / "BISECTION_PLAN_test.md"; plan.write_text("a test plan\n")
    monkeypatch.setattr(BO, "DEFAULT_PLAN", str(plan)); monkeypatch.setattr(SO, "Lock", lambda p: __import__("contextlib").nullcontext()); return tmp_path

def record(path, plan, **over):
    r = dict(osf_url="https://osf.io/abcde/", filed_utc="2026-12-20T10:00:00Z", plan_sha256=hashlib.sha256(open(plan, "rb").read()).hexdigest(), code_sha256=BC.code_hashes(), stimulus_sha256=BC.stimulus_hashes()); r.update(over)
    path.write_text(json.dumps(r)); return str(path)

@pytest.fixture
def reg(): return json.load(open(os.path.join(BC.SWEEP, "sweep_models.json")))

def test_order_is_the_plan_order(reg):
    ms = BO.model_order(reg); keys = [m["key"] for m in ms]
    assert keys[:6] == ["pythia-1b", "Llama-3.2-1B", "granite-4.1-3b-base", "pythia-6.9b", "OLMo-2-1124-7B", "Llama-3.1-8B"] and len(keys) == 16 == len(set(keys))
    rest = [m["params_B"] for m in ms[6:]]; assert rest == sorted(rest) and "Llama-3.1-70B" not in keys
    assert sum(BO.stimulus_set(m) == "common" for m in ms) == sum(m["family"] == "Pythia" for m in ms) and all(BO.stimulus_set(m) == "common" for m in ms if m["family"] == "Pythia") and all(BO.stimulus_set(m) == "extended" for m in ms if m["family"] != "Pythia")
    for m in ms: assert m.get("rev") and m["repo"]                                   # every model has a pinned revision in the registry
    pins = json.load(open(os.path.join(BC.SWEEP, "pins.json")))
    for m in ms: assert SO.pin_key(m["repo"], m["rev"]) in pins and pins[SO.pin_key(m["repo"], m["rev"])]["sha"] == m["rev"], m["key"]

def test_dry_run_is_default_prints_everything_and_touches_nothing(env, monkeypatch, capsys):
    def boom(*a, **k): raise AssertionError("a subprocess was started in a dry run")
    monkeypatch.setattr(subprocess, "run", boom); monkeypatch.setattr(subprocess, "Popen", boom); before = sorted(os.listdir(env))
    assert BO.main([]) == 0 and BO.main(["--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "DRY RUN (default)" in out and out.count("=== model ") == 32 and "INTERIM LOOK" in out and "DRY RUN: 16 models, nothing downloaded" in out
    for step in ("real-weights reference gate", "guards (disk", "memory precondition", "only this model on disk", "download 1", "verify sha256", "bis_run:", "hash the outputs", "bis_analyze:", "delete weights"): assert out.count(step) >= 32, step
    assert "bis_run.py --model" in out and "curl -q" in out and "--set common" in out and "--set extended" in out and "ceiling 30 hours" in out and "16 GPU-hours" in out and f"{BP.load().n_passes('common'):,}" in out and f"{BP.load().n_passes('extended'):,}" in out and "frozen files: match, except (information only): sims_v2/summarize.py" in out and "own cap 60 GB + 50 GB" in out
    assert sorted(os.listdir(env)) == before and not os.path.exists(BO.BIS_ROOT) and not os.path.exists(BO.STAGING)

def test_real_run_needs_flag_and_filing(env, monkeypatch, capsys):
    calls = []; stub = lambda m, pins, dry, log, **k: calls.append((m["key"], dry))
    monkeypatch.setattr(BO, "can_start", lambda m, ms: (True, 0)); monkeypatch.setattr(BO, "read_label", lambda m: "Near the geometric mean")
    assert BO.main(["--max-models", "2"], process=stub) == 0 and calls == [("pythia-1b", True), ("Llama-3.2-1B", True)]
    calls.clear(); assert BO.main(["--run", "--max-models", "2"], process=stub) == 2 and calls == []                                    # flag, no record
    assert BO.main(["--run", "--osf-filing", str(env / "nope.json")], process=stub) == 2 and calls == []                               # file missing
    bad = env / "bad.json"; bad.write_text(json.dumps(dict(osf_url="http://example.com", plan_sha256="x", filed_utc="", code_sha256={}, stimulus_sha256={})))
    assert BO.main(["--run", "--osf-filing", str(bad)], process=stub) == 2 and calls == [] and "REFUSED" in capsys.readouterr().out
    good = record(env / "good.json", BO.DEFAULT_PLAN)
    assert BO.main(["--run", "--osf-filing", good, "--max-models", "2"], process=stub) == 0 and calls == [("pythia-1b", False), ("Llama-3.2-1B", False)]
    assert not os.path.exists(os.path.join(BC.HERE, "OSF_FILING.json")) and "OSF_FILING" not in open(os.path.join(HERE, "bis_orchestrate.py")).read().split("def main")[1]       # we never create the record
    with pytest.raises(SystemExit): BO.main(["--run", "--dry-run"])

def test_print_hashes_gives_the_blocks_of_the_record(capsys):
    assert BO.main(["--print-hashes"]) == 0; j = json.loads(capsys.readouterr().out); assert j["code_sha256"] == BC.code_hashes() and j["stimulus_sha256"] == BC.stimulus_hashes()

def test_refused_with_a_changed_plan(env):
    f = record(env / "f.json", BO.DEFAULT_PLAN); assert BO.check_filing(f)["osf_url"]
    open(BO.DEFAULT_PLAN, "a").write("one more line\n")
    with pytest.raises(BO.FilingError, match="plan_sha256"): BO.check_filing(f)
    with pytest.raises(BO.FilingError, match="does not exist"): BO.check_filing(f, str(env / "missing_plan.md"))
    other = env / "plan.md"; other.write_text("another plan"); f2 = record(env / "f2.json", str(other))
    with pytest.raises(BO.FilingError, match="plan_sha256"): BO.check_filing(f2)                                 # the record's plan is not the plan file in use
    assert BO.check_filing(f2, str(other))

def test_refused_with_changed_code(env, monkeypatch):
    f = record(env / "f.json", BO.DEFAULT_PLAN); real = BC.sha256_file
    for victim in ("bis_run.py", "bis_orchestrate.py", "bis_settings.json", "bisect_rule.py", "extract_sweep.py"):
        monkeypatch.setattr(BC, "sha256_file", lambda p, v=victim: "0" * 64 if os.path.basename(p) == v else real(p))
        with pytest.raises(BO.FilingError, match="the code differ from the filed code") as e: BO.check_filing(f)
        assert victim in str(e.value)
    monkeypatch.setattr(BC, "sha256_file", real); assert BO.check_filing(f)
    h = BC.code_hashes(); gone = sorted(h)[0]
    short = dict(h); short.pop(gone); f2 = record(env / "f2.json", BO.DEFAULT_PLAN, code_sha256=short)
    with pytest.raises(BO.FilingError, match="filed code list differs") as e2: BO.check_filing(f2)
    assert gone in str(e2.value)
    f3 = record(env / "f3.json", BO.DEFAULT_PLAN, code_sha256=dict(h, **{"deeper/bisection/code/bis_extra.py": "0" * 64}))
    with pytest.raises(BO.FilingError, match="filed code list differs"): BO.check_filing(f3)
    f4 = record(env / "f4.json", BO.DEFAULT_PLAN, code_sha256={gone: h[gone]})
    with pytest.raises(BO.FilingError, match="filed code list differs"): BO.check_filing(f4)

def test_refused_with_changed_stimuli(env, monkeypatch):
    f = record(env / "f.json", BO.DEFAULT_PLAN); real = BC.sha256_file
    monkeypatch.setattr(BC, "sha256_file", lambda p: "0" * 64 if os.path.basename(p) == "probes.csv" else real(p))
    with pytest.raises(BO.FilingError, match="stimuli differ from the filed stimuli") as e: BO.check_filing(f)
    assert "probes.csv" in str(e.value)
    monkeypatch.setattr(BC, "sha256_file", real)
    s = BC.stimulus_hashes(); f2 = record(env / "f2.json", BO.DEFAULT_PLAN, stimulus_sha256={k: v for k, v in s.items() if "pairs.csv" not in k})
    with pytest.raises(BO.FilingError, match="filed stimuli list differs"): BO.check_filing(f2)
    realmp = BC.manifest_problems; monkeypatch.setattr(BC, "manifest_problems", lambda d=None: ["changed pairs.csv"])
    with pytest.raises(BO.FilingError, match="own manifest"): BO.check_filing(f)
    monkeypatch.setattr(BC, "manifest_problems", realmp)
    for over, pat in (dict(osf_url="https://example.com/x"), "osf_url"), (dict(filed_utc="yesterday"), "filed_utc"), (dict(plan_sha256="abc"), "plan_sha256"), (dict(stimulus_sha256={}), "stimulus_sha256"), (dict(code_sha256=None), "code_sha256"):
        with pytest.raises(BO.FilingError, match=pat): BO.check_filing(record(env / "g.json", BO.DEFAULT_PLAN, **over))

def test_interim_look_rule():
    six = dict(zip(BO.FIRST_SIX, ["Near the geometric mean", "Unusable", "Between", "Unusable", "Unusable", "Not located"])); il = BO.interim_look(six); assert il["stop"] is False and il["informative"] == ["pythia-1b", "granite-4.1-3b-base", "Not located" and "Llama-3.1-8B"]
    one = dict(zip(BO.FIRST_SIX, ["Unusable"] * 5 + ["Near the geometric mean"])); assert BO.interim_look(one)["stop"] is True                      # at most one is other than Unusable
    none = {k: "Unusable" for k in BO.FIRST_SIX}; assert BO.interim_look(none)["stop"] is True
    two = dict(one, **{"pythia-1b": "Near the arithmetic mean"}); assert BO.interim_look(two)["stop"] is False
    assert BO.interim_look({k: "Not a single power mean" for k in BO.FIRST_SIX})["stop"] is False                                            # an informative label need not be a mean

def test_interim_look_is_taken_after_six_labelled_models_and_stops_the_study(env, monkeypatch, reg):
    ms = BO.model_order(reg); states = {m["key"]: "todo" for m in ms}; labels = {}
    monkeypatch.setattr(BO, "model_state", lambda m: states[m["key"]]); monkeypatch.setattr(BO, "read_label", lambda m: labels.get(m["key"]))
    for k in BO.FIRST_SIX[:5]: states[k] = "complete"; labels[k] = "Unusable"
    assert BO.interim_state(ms) is None and not os.path.exists(os.path.join(BO.BIS_ROOT, BO.INTERIM))                                            # five labels: no look yet
    assert BO.can_start(ms[5], ms)[0] is True and BO.can_start(ms[6], ms) == (False, 2)                                                       # the sixth may start, the seventh may not
    states["Llama-3.1-8B"] = "complete"; labels["Llama-3.1-8B"] = "Near the geometric mean"; il = BO.interim_state(ms)
    assert il["stop"] is True and il["n_models"] == 6 and os.path.exists(os.path.join(BO.BIS_ROOT, BO.INTERIM)); labels["Llama-3.1-8B"] = "Unusable"; assert BO.interim_state(ms)["labels"]["Llama-3.1-8B"] == "Near the geometric mean"      # written once
    assert BO.can_start(ms[6], ms) == (False, 3)
    calls = []; assert BO.main(["--run", "--osf-filing", record(env / "f.json", BO.DEFAULT_PLAN)], process=lambda *a, **k: calls.append(a[0]["key"])) == 3 and calls == []
    # excluded and not-run models are not counted; the next model that has a label takes their place
    os.remove(os.path.join(BO.BIS_ROOT, BO.INTERIM)); states["Llama-3.2-1B"] = "excluded"; nxt = ms[6]["key"]
    assert BO.interim_state(ms) is None                                                      # five labels, the next model is not done
    states[nxt] = "complete"; labels[nxt] = "Between"; il = BO.interim_state(ms); assert il is not None and "Llama-3.2-1B" not in il["labels"] and nxt in il["labels"] and il["n_models"] == 6 and il["informative"] == [nxt] and il["stop"] is True

def test_interim_stop_ends_main_after_the_sixth(env, monkeypatch, reg):
    ms = BO.model_order(reg); states = {m["key"]: "todo" for m in ms}; labels = {}; ran = []
    monkeypatch.setattr(BO, "model_state", lambda m: states[m["key"]]); monkeypatch.setattr(BO, "read_label", lambda m: labels.get(m["key"]))
    def proc(m, pins, dry, log, **k): ran.append(m["key"]); states[m["key"]] = "complete"; labels[m["key"]] = "Unusable" if m["key"] != "pythia-1b" else "Near the geometric mean"
    assert BO.main(["--run", "--osf-filing", record(env / "f.json", BO.DEFAULT_PLAN)], process=proc) == 3 and ran == list(BO.FIRST_SIX)           # six run, the look stops the study before the seventh
    assert json.load(open(os.path.join(BO.BIS_ROOT, BO.INTERIM)))["stop"] is True
    ran.clear(); assert BO.main(["--run", "--osf-filing", record(env / "f2.json", BO.DEFAULT_PLAN)], process=proc) == 3 and ran == []                  # later starts refuse

def test_cost_ceiling_from_times_only(env, monkeypatch, reg):
    ms = BO.model_order(reg)
    for name, secs in (("a", 20 * 3600), ("b__rerun1", 9.5 * 3600)):
        os.makedirs(os.path.join(BO.BIS_ROOT, name)); json.dump(dict(forward_secs=secs), open(os.path.join(BO.BIS_ROOT, name, "progress.json"), "w"))
        json.dump(dict(label="Near the geometric mean"), open(os.path.join(BO.BIS_ROOT, name, "analysis.json"), "w"))
    assert abs(BO.spent_hours() - 29.5) < 1e-9 and abs(BO.remaining_hours() - 0.5) < 1e-9
    import inspect; body = inspect.getsource(BO.spent_hours).split('"""')[2]; assert "label" not in body and "analysis" not in body and "progress.json" in body and "forward_secs" in body
    assert BO.run_cmd(ms[0], "/w", "/o", BO.remaining_hours())[-2:] == ["--budget-hours", "0.5000"]
    os.makedirs(os.path.join(BO.BIS_ROOT, "c")); json.dump(dict(forward_secs=1.0 * 3600), open(os.path.join(BO.BIS_ROOT, "c", "progress.json"), "w"))
    assert BO.remaining_hours() < 0
    monkeypatch.setattr(BO, "model_state", lambda m: "not_run_cost" if m["key"] in BO.not_run_models() else "todo"); ran = []
    assert BO.main(["--run", "--osf-filing", record(env / "f.json", BO.DEFAULT_PLAN), "--max-models", "3"], process=lambda *a, **k: ran.append(1)) == 0 and ran == []
    nr = json.load(open(os.path.join(BO.BIS_ROOT, "not_run_cost.json"))); assert sorted(nr) == sorted(m["key"] for m in ms[:3]) and "cost ceiling" in nr["pythia-1b"]["reason"]
    # the child's budget is the time that is left
    assert BC.load_settings()["cost_ceiling_gpu_hours"] == 30.0

def test_not_run_cost_from_the_child_is_recorded(env, monkeypatch, reg):
    ms = BO.model_order(reg)[:1]; out = BO.paths(ms[0])[2]
    def proc(m, pins, dry, log, **k): os.makedirs(out); json.dump(dict(reason="cost budget used up", chunks_done=3), open(os.path.join(out, "not_run_cost.json"), "w")); raise BO.NotRunCost("[pythia-1b] cost budget used up")
    assert BO.main(["--run", "--osf-filing", record(env / "f.json", BO.DEFAULT_PLAN), "--max-models", "1"], process=proc) == 0
    assert json.load(open(os.path.join(BO.BIS_ROOT, "not_run_cost.json")))["pythia-1b"]["chunks_done"] == 3

def test_run_child_exit_codes():
    log = lambda s: None; mk = lambda rc: (lambda cmd, g, cap: rc)
    BO.run_child(["x"], None, log, "k", 60, mk(0))
    for rc, exc, pat in ((4, SO.ExcludeModel, "selfcheck"), (5, SO.ExcludeModel, "preflight"), (2, BO.InconsistentRun, "exit code 2"), (7, BO.NotRunCost, "cost"), (8, SO.GuardError, "guard"), (10, BO.OwnMemoryStop, "memory"), (6, BO.TechnicalFailure, "exit code 6"), (137, BO.TechnicalFailure, "137"), (20, BO.TechnicalFailure, "20")):
        with pytest.raises(exc, match=pat): BO.run_child(["x"], None, log, "k", 60, mk(rc))
    assert not issubclass(BO.InconsistentRun, SO.ExcludeModel) and not issubclass(BO.TechnicalFailure, SO.ExcludeModel) and not issubclass(BO.OwnMemoryStop, BO.TechnicalFailure)
    assert RUN.EXIT_SELFCHECK == 4 and RUN.EXIT_PREFLIGHT == 5 and RUN.EXIT_USAGE == 2 and RUN.EXIT_COST == 7 and RUN.EXIT_GUARD == 8 and RUN.EXIT_MEMORY == 10 and RUN.EXIT_BATCH == 6

def test_exclusion_needs_two_failures_even_across_restarts(env, reg):
    m = BO.model_order(reg)[0]; n = []; log = lambda s: None
    def fail(): n.append(1); raise SO.ExcludeModel("tokenizer preflight failed")
    with pytest.raises(SO.ExcludeModel, match="failed twice"): BO.with_retry(m, fail, log)
    assert len(n) == 2 and len(json.load(open(os.path.join(BO.BIS_ROOT, "failures.json")))["pythia-1b"]) == 2
    with pytest.raises(SO.ExcludeModel, match="failed twice"): BO.with_retry(m, fail, log); assert len(n) == 3                       # a restart gives no new retry
    m2 = BO.model_order(reg)[1]; k = []
    def once(): k.append(1); (_ for _ in ()).throw(SO.ExcludeModel("x")) if len(k) == 1 else None; return "ok"
    assert BO.with_retry(m2, once, log) == "ok" and len(k) == 2

def test_main_records_exclusion_technical_failure_inconsistent_run(env, monkeypatch, reg):
    ms = BO.model_order(reg); f = record(env / "f.json", BO.DEFAULT_PLAN); monkeypatch.setattr(BO, "can_start", lambda m, a: (True, 0))
    def excl(m, *a, **k): raise SO.ExcludeModel("tokenizer preflight failed")
    assert BO.main(["--run", "--osf-filing", f, "--max-models", "1"], process=excl) == 0; assert "pythia-1b" in json.load(open(os.path.join(BO.BIS_ROOT, "excluded_models.json")))
    # technical failure: pause with exit 4, the next start is a fresh folder, the failed folder stays
    def tech(m, *a, **k): os.makedirs(BO.paths(m)[2], exist_ok=True); raise BO.TechnicalFailure("[Llama-3.2-1B] bis_run exit code 137")
    m1 = ms[1]; first = BO.paths(m1)[2]; assert BO.main(["--run", "--osf-filing", f, "--max-models", "2"], process=tech) == 4
    assert BO.generation(m1) == 1 and BO.paths(m1)[2] == first + "__rerun1" and os.path.isdir(first) and json.load(open(os.path.join(BO.BIS_ROOT, "technical_failures.json")))[0]["key"] == "Llama-3.2-1B"
    assert "excluded_models.json" in os.listdir(BO.BIS_ROOT) and "Llama-3.2-1B" not in json.load(open(os.path.join(BO.BIS_ROOT, "excluded_models.json")))
    # inconsistent run: first event pauses (exit 2), --rerun allowed once, second event excludes
    def inc(m, *a, **k): raise BO.InconsistentRun("[x] exit code 2")
    m2 = ms[2]; assert BO.main(["--run", "--osf-filing", f, "--only", m2["key"]], process=inc) == 2 and BO.pending_pause(m2)
    assert BO.main(["--run", "--osf-filing", f, "--only", m2["key"]], process=inc) == 2                                                          # still paused until --rerun
    assert BO.main(["--run", "--osf-filing", f, "--only", m2["key"], "--rerun", m2["key"]], process=inc) == 0 and m2["key"] in BO.excluded_models()
    assert BO.start_rerun("pythia-12b") is not None
    # a memory stop is a resumable pause with its own exit code
    def mem(m, *a, **k): raise BO.OwnMemoryStop("own memory above the cap")
    assert BO.main(["--run", "--osf-filing", f, "--only", ms[3]["key"]], process=mem) == 5 and ms[3]["key"] not in BO.excluded_models() and BO.generation(ms[3]) == 0

def test_memory_precondition(reg):
    """Item 7: own cap + 50 GB for EVERY model (caps 60; OLMo-2-13B 70; granite-4.1-30b 140; Olmo-3-32B 150), listed in the settings file; the precondition is evaluated before the download."""
    by = {m["key"]: m for m in BO.model_order(reg)}; S = BC.load_settings(); want = {k: 110.0 for k in by}; assert len(by) == 16; want.update({"OLMo-2-1124-13B": 120.0, "granite-4.1-30b-base": 190.0, "Olmo-3-1125-32B": 200.0})
    assert set(S["start_free_gb"]) == set(by) == set(S["own_memory_cap_gb"]) - {"default"} and S["start_free_extra_gb"] == 50
    for k, m in by.items():
        assert BO.required_free_gb(m) == want[k] == S["start_free_gb"][k] == BC.own_memory_cap_gb(k) + 50, k
        with pytest.raises(SO.GuardError, match="memory precondition"): BO.check_memory_precondition(m, lambda w=want[k]: w - 0.5)
        assert BO.check_memory_precondition(m, lambda w=want[k]: w) == (want[k], want[k])
    assert BO.required_free_gb(by["Olmo-3-1125-32B"]) == 200 and BO.required_free_gb(by["granite-4.1-30b-base"]) == 190 and BO.required_free_gb(by["OLMo-2-1124-13B"]) == 120 and BO.expected_peak_gb(by["Llama-3.1-8B"]) == pytest.approx(8.03 * 4 + 1.5)
    with pytest.raises(SO.GuardError): BO.check_memory_precondition(by["pythia-1b"], lambda: 5.0)
    canned = lambda cmd: "System-wide memory free percentage: 40%\n" if cmd[0] == "memory_pressure" else str(512 * 2**30) + "\n"
    assert BO.free_memory_gb(canned) == pytest.approx(0.40 * 512)

def test_start_token_expectation_per_model_is_passed_to_the_child(reg):
    for m in BO.model_order(reg):
        want = "yes" if m["family"].startswith("Llama") or m["key"].startswith("Llama") else "no"
        assert BO.expected_start_token(m) == want, m["key"]
        c = BO.run_cmd(m, "/w", "/o", 12.0); assert c[c.index("--start-token") + 1] == want and RUN.parse(c[4:]).start_token == want

def test_frozen_files_are_checked_at_filing_time_except_the_documented_one(tmp_path, monkeypatch):
    fz = BC.frozen_report(); assert fz["problems"] == [] and len(fz["info"]) == 1 and "summarize.py" in fz["info"][0]
    # a copy of the simulation folder with another frozen file changed: refused; with only summarize.py changed (any content other than the documented one): refused too
    import shutil; d = tmp_path / "bis"; shutil.copytree(BC.SIMS_DIR, d / "sims_v2"); shutil.copytree(BC.STIM_DIR, d / "stimuli_v2")
    assert BC.frozen_report(str(d / "sims_v2")) == fz
    with open(d / "sims_v2" / "observers.py", "a") as f: f.write("\n# changed\n")
    assert BC.frozen_report(str(d / "sims_v2"))["problems"] == ["changed sims_v2/observers.py"]
    with open(d / "sims_v2" / "summarize.py", "a") as f: f.write("\n# changed again\n")
    assert "changed sims_v2/summarize.py" in BC.frozen_report(str(d / "sims_v2"))["problems"]
    os.remove(d / "sims_v2" / "run_sim.py"); assert "missing sims_v2/run_sim.py" in BC.frozen_report(str(d / "sims_v2"))["problems"]

class FakeProc:
    def __init__(self, polls, rc=0): self.polls, self.rc, self.pid, self.terminated, self.killed = list(polls), rc, 4242, False, False; self.returncode = None
    def poll(self):
        if self.terminated or self.killed: return -15
        if self.polls: self.polls.pop(0); return None
        self.returncode = self.rc; return self.rc
    def terminate(self): self.terminated = True; self.returncode = -15
    def kill(self): self.killed = True
    def wait(self, timeout=None): return self.returncode

def test_monitored_child_stops_only_its_own_child(monkeypatch):
    def nokill(*a, **k): raise AssertionError("another process was touched")
    monkeypatch.setattr(os, "kill", nokill); monkeypatch.setattr(os, "killpg", nokill, raising=False); monkeypatch.setattr(subprocess, "run", nokill)
    clock = [0.0]; now = lambda: clock[0]; sleep = lambda s: clock.__setitem__(0, clock[0] + s); mk = lambda p: (lambda cmd, env=None: p)
    p = FakeProc([1, 1, 1]); assert BO.monitored_child(["x"], lambda **k: None, 60, footprint=lambda pid: 12.0, popen=mk(p), sleep=sleep, now=now, poll=5, guard_every=60) == 0 and not p.terminated
    p = FakeProc([1] * 20); fp = iter([10, 20, 80.0, 80.0])
    with pytest.raises(BO.OwnMemoryStop, match="outside memory check"): BO.monitored_child(["x"], lambda **k: None, 60, footprint=lambda pid: next(fp), popen=mk(p), sleep=sleep, now=now, poll=5, guard_every=60)     # above 60 + 10
    assert p.terminated
    p = FakeProc([1] * 20)
    with pytest.raises(BO.OwnMemoryStop, match="unreadable 6"): BO.monitored_child(["x"], lambda **k: None, 60, footprint=lambda pid: None, popen=mk(p), sleep=sleep, now=now, poll=5, guard_every=60)
    assert p.terminated
    seen = []
    def prio(**k): seen.append(k); raise RuntimeError("priority job is running")
    p = FakeProc([1] * 100); clock[0] = 0.0
    with pytest.raises(SO.GuardError, match="stopped by guard"): BO.monitored_child(["x"], prio, 60, footprint=lambda pid: 5.0, popen=mk(p), sleep=sleep, now=now, poll=5, guard_every=60)
    assert p.terminated and len(seen) == 1
    p = FakeProc([1, 1], rc=10); assert BO.monitored_child(["x"], lambda **k: None, 60, footprint=lambda pid: 1.0, popen=mk(p), sleep=sleep, now=now, poll=5, guard_every=60) == 10
    src = open(os.path.join(HERE, "bis_orchestrate.py")).read() + open(os.path.join(HERE, "bis_run.py")).read()
    for banned in ("pkill", "killall", "os.kill", "killpg", "psutil", "taskkill"): assert banned not in src, banned

def test_footprint_parser():
    mk = lambda out: (lambda cmd, **k: type("R", (), {"stdout": out})())
    assert BO.footprint_gb(1, mk("phys_footprint: 2048 MB\n")) == pytest.approx(2.0) and BO.footprint_gb(1, mk("Footprint: 3.5 GB")) == 3.5 and BO.footprint_gb(1, mk("nothing")) is None
    def err(cmd, **k): raise OSError("no footprint tool")
    assert BO.footprint_gb(1, err) is None

def test_no_token_in_downloads(env, monkeypatch, reg):
    monkeypatch.setenv("HF_TOKEN", "hf_secret"); monkeypatch.setenv("HUGGING_FACE_HUB_TOKEN", "hf_secret2")
    e = SO.hub_env(); assert "HF_TOKEN" not in e and "HUGGING_FACE_HUB_TOKEN" not in e and e["HF_HUB_DISABLE_IMPLICIT_TOKEN"] == "1"
    m = BO.model_order(reg)[0]; pins = json.load(open(os.path.join(BC.SWEEP, "pins.json"))); pin = pins[SO.pin_key(m["repo"], m["rev"])]; files = SO.select_files(pin, False)
    cmds = SO.download_cmds(pin, str(env / "w"), files); assert cmds
    for c in cmds:
        j = " ".join(c); assert "-u HF_TOKEN" in j and "-u HUGGING_FACE_HUB_TOKEN" in j and "hf_secret" not in j and "Authorization" not in j and "Bearer" not in j and "curl" in c
    seen = []
    class R:
        def __call__(self, c, **k): seen.append((c, k.get("env")))
    monkeypatch.setattr(SO, "check_real_gate", lambda *a, **k: None); monkeypatch.setattr(SO, "verify_files", lambda *a, **k: []); monkeypatch.setattr(SO, "sanitize_config", lambda w: None)
    monkeypatch.setattr(BO, "ensure_manifest", lambda *a: None); monkeypatch.setattr(BO, "delete_weights_checked", lambda m: None)
    BO.process_model(m, pins, False, lambda s: None, guards=lambda **k: None, runner=R(), free_fn=lambda: 1000.0, child=lambda cmd, g, cap: 0)
    dl = [(c, e) for c, e in seen if "curl" in c]; assert dl and all("HF_TOKEN" not in (e or {}) and "HUGGING_FACE_HUB_TOKEN" not in (e or {}) for c, e in dl)
    assert all("HF_TOKEN" not in (e or {}) for c, e in seen)

def test_weights_are_deleted_only_after_hashing_and_analysis(env, monkeypatch, reg):
    m = BO.model_order(reg)[0]; safe, wdir, out = BO.paths(m); os.makedirs(wdir); open(os.path.join(wdir, "model.safetensors"), "w").write("w"); os.makedirs(out)
    json.dump(dict(logits_sha256="a"), open(os.path.join(out, "done.json"), "w")); open(os.path.join(out, "logits.npy"), "w").write("x")
    with pytest.raises(SO.GuardError, match="refusing to delete"): BO.delete_weights_checked(m)                               # no manifest, no analysis
    BO.ensure_manifest(m, None, None); assert os.path.exists(BO.manifest_path(m))
    with pytest.raises(SO.GuardError, match="refusing to delete"): BO.delete_weights_checked(m); assert os.path.isdir(wdir)         # hashed but not analysed
    json.dump(dict(label="Unusable", run_meta=dict(logits_sha256="b")), open(os.path.join(out, "analysis.json"), "w"))
    with pytest.raises(SO.GuardError, match="refusing to delete"): BO.delete_weights_checked(m)                               # analysis of other logits
    json.dump(dict(label="Unusable", run_meta=dict(logits_sha256="a")), open(os.path.join(out, "analysis.json"), "w")); BO.delete_weights_checked(m); assert not os.path.exists(wdir)
    os.chmod(BO.manifest_path(m), 0o644)
    open(os.path.join(out, "logits.npy"), "w").write("changed"); os.makedirs(wdir)
    with pytest.raises(SO.GuardError, match="refusing to delete"): BO.delete_weights_checked(m)                               # the outputs no longer match their hashes
    with pytest.raises(SO.GuardError, match="not a model directory"): SO.safe_rmtree_weights(str(env / "elsewhere"), nas=BO.STAGING)

def test_stubbed_real_path_walks_every_step_in_order(env, monkeypatch, reg):
    m = BO.model_order(reg)[0]; pins = json.load(open(os.path.join(BC.SWEEP, "pins.json"))); ev = []
    monkeypatch.setattr(SO, "check_real_gate", lambda *a, **k: ev.append("gate")); monkeypatch.setattr(SO, "verify_files", lambda *a, **k: (ev.append("verify"), [])[1]); monkeypatch.setattr(SO, "sanitize_config", lambda w: ev.append("sanitize"))
    monkeypatch.setattr(BO, "ensure_manifest", lambda *a: ev.append("manifest")); monkeypatch.setattr(BO, "delete_weights_checked", lambda mm: ev.append("delete"))
    class R:
        def __call__(self, c, **k): ev.append("download" if "curl" in c else "analyze")
    BO.process_model(m, pins, False, lambda s: None, guards=lambda **k: ev.append("guard"), runner=R(), free_fn=lambda: ev.append("memory") or 120.0, child=lambda cmd, g, cap: (ev.append("run"), 0)[1])
    order = [e for e in ev if e != "guard"]
    assert order[0] == "gate" and order.index("memory") < order.index("download") and order.index("verify") > max(i for i, e in enumerate(order) if e == "download") and order.index("sanitize") > order.index("verify")
    assert order.index("run") > order.index("sanitize") and order.index("manifest") > order.index("run") and order.index("analyze") > order.index("manifest") and order[-1] == "delete" and ev.count("guard") == 2
    with pytest.raises(SO.GuardError, match="memory precondition"): BO.process_model(m, pins, False, lambda s: None, guards=lambda **k: None, runner=R(), free_fn=lambda: 1.0, child=lambda *a: 0)

def test_commands_match_the_child_parsers(reg):
    for m in BO.model_order(reg):
        c = BO.run_cmd(m, "/w", "/o", 12.0); a = RUN.parse(c[4:]); assert a.model_key == m["key"] and a.set == BO.stimulus_set(m) and a.out == "/o" and a.budget_hours == 12.0 and not a.fake and a.limit == 0 and c[1:3] == ["-I", "-B"]
        import bis_analyze as AN; b = AN.parse(BO.analyze_cmd(m, "/o")[4:]); assert b.run_dir == "/o" and b.model_key == m["key"]

def test_one_model_on_disk_guard(tmp_path):
    w = tmp_path / "weights"; (w / "A").mkdir(parents=True); (w / "B").mkdir()
    with pytest.raises(SO.GuardError, match="one model at a time"): BO.check_one_model_on_disk(str(tmp_path), str(w / "A"))
    (w / "B").rmdir(); BO.check_one_model_on_disk(str(tmp_path), str(w / "A"))

def test_no_machine_specific_names_in_the_code():
    import re
    for f in sorted(os.listdir(HERE)):
        if f.endswith((".py", ".json", ".md")) and not f.startswith("test_"):
            t = open(os.path.join(HERE, f)).read()
            assert "/home/" not in t and "/Users/" not in t and not re.search(r"[\w.]+@[\w.]+\.[a-z]{2,}", t), f
