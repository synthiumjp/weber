"""Tests of bis_run.py with fake backends (real tokenizer, no model): stored layout, row alignment, length-sorted batches, atomic chunks, interruption and resume (byte-identical), own-memory stop,
guard stop, batched-vs-unbatched check, preflight failure, selfcheck failure, cost budget, refusal of changed settings and of stimuli that differ from their manifest."""
import json, os, shutil, sys
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, pytest
import bis_common as BC, bis_prompts as BP, bis_run as RUN, bis_testutil as TU

PY = next(x for x in TU.plan_tokenizers() if TU.is_pythia(x["name"]))["dir"]
OK = lambda **k: None
LIM = 700

def go(out, backend=None, guards=OK, limit=LIM, **kw):
    kw.setdefault("batch", 8); kw.setdefault("chunk", 64)
    return RUN.run(TU.run_args(str(out), PY, limit=limit, **kw), backend=backend, guards=guards, log=lambda s: None)

def be(**k): return TU.FlakyBackend(PY, **k)

@pytest.fixture(scope="module")
def ref(tmp_path_factory):
    d = tmp_path_factory.mktemp("ref") / "run"; assert go(d, be(with_memory=True)) == 0; return d

def test_stored_layout_meta_and_peak_memory(ref):
    a = np.load(ref / "logits.npy"); assert a.dtype.names == ("l0", "l1", "vmax", "vid", "psum") and a.dtype["psum"] == np.float32 and a.dtype["l0"] == np.float32 and a.dtype["l1"] == np.float32 and a.dtype["vmax"] == np.float32 and len(a) == LIM
    assert (a["vmax"] >= np.maximum(a["l0"], a["l1"])).all() and np.isfinite(a["l0"]).all()
    assert ((a["psum"] > 0) & (a["psum"] <= 1)).all() and np.isfinite(a["psum"]).all()                    # summed label probability, float32, in the stored (hashed) array
    m = json.load(open(ref / "meta.json")); d = json.load(open(ref / "done.json")); pre = json.load(open(ref / "preflight.json")); st = BP.load()
    assert m["logits_sha256"] == d["logits_sha256"] == BC.sha256_file(ref / "logits.npy") and RUN.verify_done(str(ref)) is None
    assert m["dtype"] == "float32" and m["cache"] == "none" and m["peak_memory_gb"] == 3.25 and m["memory_limits_gb"]["cache"] == 2.0 and m["memory_limits_gb"]["own_cap"] == 60.0
    assert m["batch_check_max_abs_diff"] <= 1e-3 and m["preflight"]["n_passes"] == LIM and set(pre["label_ids"]) == {"arb", "sem"} and pre["n_passes"] == LIM and set(m["file_sha256"]) >= {"design.json", "pairs.csv", "probes.csv", "bis_run.py", "tokenizer.json"}
    assert not os.path.exists(ref / "chunks") and json.load(open(ref / "progress.json"))["peak_memory_gb"] == 3.25
    assert pre["stimuli_sha256"] == BC.stimulus_hashes() and d["set"] == "common"

def test_rows_are_aligned_with_pass_index_and_label_columns(ref):
    """Stored row i = the fake model applied to the context of pass i with the label ids of its label set (checked with the code's checker, one by one)."""
    st = BP.load(); a = np.load(ref / "logits.npy"); tok = BC.CanonTok.from_file(os.path.join(PY, "tokenizer.json")); fb = RUN.FakeBackend(PY); t = st.pass_table("common")[:LIM]
    for i in list(range(0, LIM, 37)) + [LIM - 1]:
        P = t[i]; c, lab = BC.encode_pass(tok, st.pass_prompt(P)[0], st.label_pair(P["frame"])); cols, mx, am, ps = fb.last([c], list(lab)); assert (a[i]["l0"], a[i]["l1"], a[i]["vmax"], a[i]["vid"], a[i]["psum"]) == (cols[0, 0], cols[0, 1], mx[0], am[0], ps[0])

def test_batches_are_length_sorted_and_forward_uses_all_tokens_but_the_last(tmp_path):
    seen = []; b = be()
    orig = b.last
    def rec(batch_ids, col_ids): seen.append([len(x) for x in batch_ids]); return orig(batch_ids, col_ids)
    b.last = rec; assert go(tmp_path / "r", b) == 0
    flat = [n for bt in seen if len(bt) > 1 for n in bt]            # batches of the run (single-pass calls are the unbatched checks)
    assert flat == sorted(flat) and len(flat) == LIM and max(len(bt) for bt in seen) == 8
    st = BP.load(); tok = b.tok; P = st.pass_table("common")[5]; ids, offs = tok.encode_offsets(st.pass_prompt(P)[0] + " " + st.label_pair(P["frame"])[1]); c, _ = BC.encode_pass(tok, st.pass_prompt(P)[0], st.label_pair(P["frame"]))
    assert c == ids[:-1]                                    # the forward pass is run on every token but the last

def test_interrupt_and_resume_are_byte_identical(ref, tmp_path):
    out = tmp_path / "r"
    for die in (5, 9):
        with pytest.raises(KeyboardInterrupt): go(out, be(die_after=die))
        assert not os.path.exists(out / "done.json"); assert os.path.isdir(out / "chunks")
    open(out / "chunks" / "00099.npy.tmp", "wb").write(b"half written")            # a chunk killed during its write
    n_before = len([f for f in os.listdir(out / "chunks") if f.endswith(".npy")]); assert n_before >= 1
    fresh = be(); assert go(out, fresh) == 0
    assert open(out / "logits.npy", "rb").read() == open(ref / "logits.npy", "rb").read() and BC.sha256_file(out / "logits.npy") == BC.sha256_file(ref / "logits.npy")
    assert not os.path.exists(out / "chunks"); inv = json.load(open(out / "progress.json"))["invocations"]; assert inv >= 2
    assert go(out, be()) == 0                                                      # finished run: nothing to do
    assert json.load(open(out / "progress.json"))["invocations"] == inv

def test_resume_refused_with_other_settings(tmp_path):
    out = tmp_path / "r"
    with pytest.raises(KeyboardInterrupt): go(out, be(die_after=3))
    assert go(out, be(), batch=4) == RUN.EXIT_USAGE and go(out, be(), limit=LIM + 64) == RUN.EXIT_USAGE and go(out, be(), key="other") == RUN.EXIT_USAGE
    assert go(out, be()) == 0

class MemBackend(TU.FlakyBackend):
    """Memory use jumps above any cap after `after` forward calls."""
    def __init__(self, after, high=99.0, **k): super().__init__(PY, with_memory=True, **k); self.after, self.high = after, high; self.own_memory_gb = lambda: self.high if self.calls >= self.after else 1.5

def test_own_memory_stop_then_resume_identical(ref, tmp_path):
    out = tmp_path / "r"; b = MemBackend(after=12); assert go(out, b) == RUN.EXIT_MEMORY
    assert not os.path.exists(out / "logits.npy") and any(f.endswith(".npy") for f in os.listdir(out / "chunks"))
    assert go(out, be(with_memory=True)) == 0 and open(out / "logits.npy", "rb").read() == open(ref / "logits.npy", "rb").read()

def test_cap_comes_from_the_settings_file_per_model(tmp_path):
    s = BC.load_settings(); s["own_memory_cap_gb"] = dict(s["own_memory_cap_gb"], **{"pythia-1b": 0.5, "default": 60}); sf = tmp_path / "s.json"; sf.write_text(json.dumps(s))
    assert go(tmp_path / "a", be(mem=1.0), settings=str(sf)) == RUN.EXIT_MEMORY                       # 1.0 GB > the 0.5 GB cap of this model
    assert go(tmp_path / "b", be(mem=1.0), settings=str(sf), key="Llama-3.2-1B") == 0                  # another model: its own cap (60)
    assert BC.own_memory_cap_gb("Olmo-3-1125-32B") == 150 and BC.own_memory_cap_gb("granite-4.1-30b-base") == 140 and BC.own_memory_cap_gb("OLMo-2-1124-13B") == 70 and BC.own_memory_cap_gb("pythia-12b") == 60
    assert BC.own_memory_cap_gb("unknown-model") == 60                                                  # default
    assert go(tmp_path / "c", be(mem=1.0), own_cap_gb=0.25) == RUN.EXIT_MEMORY

def test_guard_stop_before_start_and_between_batches_resumable(ref, tmp_path):
    def bad(**k): raise RuntimeError("priority job is running")
    out = tmp_path / "r"; assert go(out, be(), guards=bad) == RUN.EXIT_GUARD and not os.path.exists(out / "logits.npy")
    calls = []; n = {"k": 0}
    def later(**k):
        n["k"] += 1; calls.append(k)
        if n["k"] > 4: raise RuntimeError("priority job is running")
    s = BC.load_settings(); s["guard_every_s"] = 0; sf = tmp_path / "s.json"; sf.write_text(json.dumps(s))
    assert go(out, be(), guards=later, settings=str(sf)) == RUN.EXIT_GUARD and n["k"] == 5 and all(k.get("scratch_path") == str(out) for k in calls)       # evaluated before every batch when the interval is 0
    assert go(out, be(), settings=str(sf)) == 0 and open(out / "logits.npy", "rb").read() == open(ref / "logits.npy", "rb").read()

def test_summed_label_probability_is_part_of_the_batched_against_unbatched_check(tmp_path):
    out = tmp_path / "r"; assert go(out, be(psum_dependent=True)) == RUN.EXIT_BATCH and not os.path.exists(out / "logits.npy")

def test_nonfinite_or_impossible_summed_probability_is_refused_at_the_end(tmp_path, monkeypatch):
    class Bad(TU.FlakyBackend):
        def last(self, batch_ids, col_ids): c, m, a, p = super().last(batch_ids, col_ids); return c, m, a, p * np.float32(3.0)
    out = tmp_path / "r"; assert go(out, Bad(PY)) != 0 and not os.path.exists(out / "done.json")

def test_batched_must_equal_unbatched(tmp_path):
    out = tmp_path / "r"; assert go(out, be(batch_dependent=True)) == RUN.EXIT_BATCH and not os.path.exists(out / "logits.npy")
    class Late(TU.FlakyBackend):                     # right on the first chunk, wrong later: caught by the final check
        def last(self, batch_ids, col_ids):
            cols, mx, am, ps = super().last(batch_ids, col_ids)
            return (cols + np.float32(0.5), mx, am, ps) if (self.calls > 9 and len(batch_ids) > 1) else (cols, mx, am, ps)
    out2 = tmp_path / "r2"; assert go(out2, Late(PY)) == RUN.EXIT_BATCH and not os.path.exists(out2 / "logits.npy")

def test_preflight_failure_stops_before_any_forward_pass(tmp_path):
    out = tmp_path / "r"; b = be(); a = TU.run_args(str(out), PY, set_name="extended", key="pythia-1b")                     # Pythia cannot run the extended numerals
    assert RUN.run(a, backend=b, guards=OK, log=lambda s: None) == RUN.EXIT_PREFLIGHT and b.calls == 0
    assert "numeral" in json.load(open(out / "preflight_failed.json"))["error"] and not os.path.exists(out / "logits.npy")

def test_selfcheck_failure_exit_4(tmp_path):
    class SelfcheckError(RuntimeError): pass
    class B(TU.FlakyBackend):
        def selfcheck(self): raise SelfcheckError("manual layer loop disagrees")
    a = TU.run_args(str(tmp_path / "r"), PY, limit=100); a.fake = False; assert RUN.run(a, backend=B(PY), guards=OK, log=lambda s: None) == RUN.EXIT_SELFCHECK

def test_cost_budget_exit_7(tmp_path):
    out = tmp_path / "r"; assert go(out, be(), budget_hours=1e-12, fake_delay=0.0) == RUN.EXIT_COST and json.load(open(out / "not_run_cost.json"))["reason"] == "cost budget used up"
    assert go(tmp_path / "ok", be(), budget_hours=5.0) == 0

def test_stimuli_that_differ_from_their_manifest_are_refused(tmp_path):
    d = tmp_path / "stim"; os.makedirs(d)
    for f in os.listdir(BC.STIM_DIR):
        if os.path.isfile(os.path.join(BC.STIM_DIR, f)): shutil.copy(os.path.join(BC.STIM_DIR, f), d / f)
    assert go(tmp_path / "a", be(), stimuli=str(d)) == 0
    open(d / "pairs.csv", "a").write("\n")                                         # same content for the reader, different bytes: the hash no longer matches MANIFEST.sha256
    assert go(tmp_path / "b", be(), stimuli=str(d)) == RUN.EXIT_USAGE and not os.path.exists(tmp_path / "b" / "logits.npy")
    assert go(tmp_path / "c", be(), stimuli=str(d), allow_unmanifested=True) == 0

def test_settings_choices_are_the_plan_s():
    s = BC.load_settings(); assert s["mlx_cache_limit_gb"] == 2.0 and s["batch_tol"] == 1e-3 and s["cost_ceiling_gpu_hours"] == 30.0
    src = open(os.path.join(HERE, "bis_run.py")).read(); assert "prefix_state" not in src and 'dtype="float32"' in src and src.index("set_cache_limit") < src.index("import extract_sweep") and "set_memory_limit" in src
