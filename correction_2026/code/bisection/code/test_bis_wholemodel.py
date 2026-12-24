"""A fake-backend run of one whole model (Pythia-1b: the whole common set, every pass) through the orchestrator's own steps: guards, memory precondition, (stubbed) download and verification, bis_run (in process,
fake backend, real tokenizer), hashing of the outputs, bis_analyze, deletion of the weights. No model, no network, no real weights."""
import json, os, shutil, sys
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, pytest
import bis_common as BC, bis_orchestrate as BO, bis_prompts as BP, bis_run as RUN, bis_analyze as AN, bis_testutil as TU
SO = BO.SO

def test_one_whole_model_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(BO, "BIS_ROOT", str(tmp_path / "bis")); monkeypatch.setattr(BO, "STAGING", str(tmp_path / "staging"))
    reg = json.load(open(os.path.join(BC.SWEEP, "sweep_models.json"))); m = BO.model_order(reg)[0]; assert m["key"] == "pythia-1b"
    pins = json.load(open(os.path.join(BC.SWEEP, "pins.json"))); tok_dir = next(x for x in TU.plan_tokenizers() if TU.is_pythia(x["name"]))["dir"]; ev = []
    monkeypatch.setattr(SO, "check_real_gate", lambda *a, **k: ev.append("gate")); monkeypatch.setattr(SO, "verify_files", lambda *a, **k: (ev.append("verify"), [])[1])
    class Runner:
        def __call__(self, cmd, check=True, env=None):
            if "curl" in cmd:
                wd = os.path.dirname(cmd[cmd.index("-o") + 1]); os.makedirs(wd, exist_ok=True)
                if not os.path.exists(os.path.join(wd, "tokenizer.json")): shutil.copy(os.path.join(tok_dir, "tokenizer.json"), wd); json.dump(dict(model_type="gpt_neox"), open(os.path.join(wd, "config.json"), "w"))
                ev.append("download"); return
            assert cmd[3].endswith("bis_analyze.py"); ev.append("analyze"); assert AN.run(AN.parse(cmd[4:]), log=lambda s: None) == 0
    def child(cmd, guards, cap):
        ev.append("run"); assert cmd[3].endswith("bis_run.py") and cap == 60.0
        a = RUN.parse(cmd[4:]); a.fake = True; return RUN.run(a, guards=lambda **k: None, log=lambda s: None)
    BO.process_model(m, pins, False, lambda s: None, guards=lambda **k: None, runner=Runner(), free_fn=lambda: 500.0, child=child)
    safe, wdir, out = BO.paths(m); assert not os.path.exists(wdir) and BO.model_state(m) == "complete" and ev.index("run") < ev.index("analyze") and os.path.exists(BO.manifest_path(m))
    meta = json.load(open(os.path.join(out, "meta.json"))); st = BP.load(); a = np.load(os.path.join(out, "logits.npy"))
    assert len(a) == meta["preflight"]["n_passes"] == st.n_passes("common") and meta["preflight"]["tokens_total"] == json.load(open(os.path.join(BC.STIM_DIR, "token_check.json")))["pythia-1b"]["tokens_total"]
    assert meta["batch_check_max_abs_diff"] <= 1e-3 and meta["set"] == "common" and meta["dtype"] == "float32" and not os.path.exists(os.path.join(out, "chunks"))
    J = json.load(open(os.path.join(out, "analysis.json"))); assert J["label"] == "Unusable" and J["gates"][0]["passed"] is False and J["run_meta"]["logits_sha256"] == meta["logits_sha256"]
    assert os.path.getsize(os.path.join(out, "analysis.txt")) > 500 and BO.read_label(m) == "Unusable"
    assert os.path.exists(os.path.join(out, "position_by_ratio.csv")) and a.dtype.names[-1] == "psum" and meta["preflight"]["start_token"] is None and J["summed_label_probability"] and "summed probability" in open(os.path.join(out, "analysis.txt")).read()
    assert set(J["run_meta"]["stimuli_sha256"]) == {f"deeper/bisection/stimuli_v2/{f}" for f in BC.STIM_FILES} and J["run_meta"]["frozen_problems"] == []
    print(f"WHOLE MODEL: {len(a)} passes, {meta['preflight']['tokens_total']} tokens, label {J['label']} ({J['reason']})")
