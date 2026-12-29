"""WSL logic tests: layer table vs layer_map_v02 rules, conformance negatives, tiny_config, orchestrator guards (canned output), manifests, dry-run. python -I test_sweep_logic.py"""
import json, os, sys, tempfile, copy, time, subprocess, shutil, hashlib
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import layer_table as LT, conformance_check as CC, sweep_orchestrate as SO, sweep_manifest as SM, tiny_config
n = 0
def ck(c, m):
    global n; assert c, "FAILED: " + m; n += 1; print("ok  ", m)
# layer table
ck(LT.entry("Falcon3-1B-Base")["all_layer"] and LT.entry("Falcon3-1B-Base")["L"] == 18, "Falcon3-1B all-layer, L18")
ck(LT.entry("Falcon3-10B-Base")["early"] == [1, 4, 6, 10] and LT.entry("Falcon3-10B-Base")["late"] == [20, 26, 34, 40], "Falcon3-10B bands")
# conformance negatives
meta = json.load(open(os.path.join(HERE, "..", "study1", "runs", "full_20261206", "Meta-Llama-3-8B", "primary", "meta.json"))) if os.path.exists(os.path.join(HERE, "..", "study1", "runs", "full_20261206", "Meta-Llama-3-8B", "primary", "meta.json")) else None
if meta:
    ck(CC.check_layers_meta(meta, "Meta-Llama-3-8B") == [], "conformance: stored Llama meta conformant")
    bad = copy.deepcopy(meta); bad["layers"] = bad["layers"][:-1]; ck(CC.check_layers_meta(bad, "Meta-Llama-3-8B") != [], "conformance: wrong layers detected")
# guards with canned output
df = "Filesystem 1024-blocks Used Available Capacity iused ifree %iused Mounted\n/dev/disk3s5 971350180 868910876 63903180 94% 1 2 0% /"
ck(abs(SO.parse_df_free_gb(df) - 60.9) < 0.1, "df parse 60.9 GB")
ck(SO.parse_memory_free_pct("x\nSystem-wide memory free percentage: 42%") == 42, "memory_pressure parse")
PAT = "prio-job"
ps = "  1 /sbin/launchd\n 18105 python prio-job/train.py\n 99 ssh host pgrep prio-job"
ck(len(SO.priority_running(ps, 5, PAT)) == 1, "priority-process detection ignores ssh/pgrep mentions")
ck(SO.priority_running(ps, 5, None) == [], "no pattern: no detection (the guard itself then refuses, below)")
def mk(d, m, p):
    return lambda cmd: {"df": d, "memory_pressure": m, "ps": p}[cmd[0]]
ok_r = mk(df, "free percentage: 42%", "1 launchd"); nas = tempfile.mkdtemp()
ck(SO.check_guards(ok_r, nas=nas, priority_pattern=PAT)["violations"] == [], "guards pass")
try: SO.check_guards(ok_r, nas=nas, priority_pattern=None); ck(False, "nopat")
except SO.GuardError as e: ck("not configured" in str(e), "guards refuse to run without a configured priority process pattern")
for name, r in (("low disk", mk(df.replace("63903180", "30000000"), "free percentage: 42%", "1 x")), ("low memory", mk(df, "free percentage: 15%", "1 x")), ("priority job", mk(df, "free percentage: 42%", ps))):
    try: SO.check_guards(r, nas=nas, priority_pattern=PAT); ck(False, name)
    except SO.GuardError: ck(True, f"guard stops on {name}")
try: SO.check_guards(ok_r, nas=nas + "_missing", priority_pattern=PAT); ck(False, "nas")
except SO.GuardError: ck(True, "guard stops on missing NAS")
# env: no token
os.environ["HF_TOKEN"] = "x"; e = SO.hub_env(); ck("HF_TOKEN" not in e and e["HF_HUB_DISABLE_IMPLICIT_TOKEN"] == "1", "hub env has no token and implicit token disabled")
ck(SO.run_env()["HF_HUB_OFFLINE"] == "1" and "HF_TOKEN" not in SO.run_env(), "extractor child environment: offline, no token")
ck(SO.env_prefix()[:5] == ["env", "-u", "HF_TOKEN", "-u", "HUGGING_FACE_HUB_TOKEN"], "download prefix env -u tokens")
# safe delete
try: SO.safe_rmtree_weights("/tmp", nas=nas); ck(False, "rm")
except SO.GuardError: ck(True, "weight deletion refuses paths outside NAS weights/")
# manifest roundtrip
d = tempfile.mkdtemp(); open(d + "/a", "w").write("x"); SM.write(d, d + ".m"); ck(SM.verify(d + ".m", d) == [], "manifest verifies"); open(d + "/a", "w").write("y"); ck(SM.verify(d + ".m", d) == ["changed a"], "manifest detects change")
# pin selection
pin = dict(repo="r", revision="main", sha="s", files={"config.json": {}, "pytorch_model.bin": {}})
try: SO.select_files(pin); ck(False, "pickle")
except SO.GuardError: ck(True, "revision without safetensors aborts (pickle never fetched)")
# dry run
import io, contextlib
b = io.StringIO()
with contextlib.redirect_stdout(b): rc = SO.main(["--dry-run", "--max-models", "2"])
ck(rc == 0 and "DRY RUN" in b.getvalue(), "dry-run runs and writes nothing")
import numpy as np
# ---- (1) random-init conformance with a real arch key: stored tiny-test meta of v0.5 (no pad_row = the defect), then the fixed provenance content
meta0 = json.load(open(os.path.join(HERE, "_regression", "olmo2_tiny_randinit_meta_v05.json"))); t = json.load(open(os.path.join(HERE, "randinit_filed_table.json")))["OLMo-2"]
m1 = copy.deepcopy(meta0); m1["random_init"]["config_sha256"] = t["config_sha256"]; m1["layers"] = LT.entry(t["layer_table_tag"])["layers"]
try: CC.check_meta_randinit(m1, "OLMo-2"); ck(False, "old meta")
except AssertionError as e: ck("pad_token_id" in str(e), "stored v0.5 tiny meta (no pad_row) fails the filed-table check: the defect, reproduced")
m1["random_init"].update(pad_row=dict(pad_token_id=100277, zeroed=True, embedding="x"), model_type="olmo2")
ck(CC.check_meta_randinit(m1, "OLMo-2")["ok"], "the same meta with pad_row (what the fixed provenance writes) passes with the arch key")
# ---- (2) extract_sweep entry point: token scrub, custom-code refusal
env = dict(os.environ, HF_TOKEN="secret-test", HUGGING_FACE_HUB_TOKEN="secret-test", HF_HUB_OFFLINE="0")
r = subprocess.run([sys.executable, "-I", "-c", f"import sys; sys.path.insert(0, {HERE!r}); import os, extract_sweep; print(os.environ.get('HF_TOKEN'), os.environ.get('HUGGING_FACE_HUB_TOKEN'), os.environ['HF_HUB_OFFLINE'], os.environ['HF_HUB_DISABLE_IMPLICIT_TOKEN'])"], capture_output=True, text=True, env=env)
ck(r.stdout.split() == ["None", "None", "1", "1"], "extract_sweep import: HF tokens removed, offline and implicit-token-off set (also covers padded_probe / check_randinit entry points that import it)")
for f_ in ("padded_probe.py", "check_randinit_sweep.py"):
    r = subprocess.run([sys.executable, "-I", "-c", f"import sys; sys.path.insert(0, {HERE!r}); import os, {f_[:-3]}; print(os.environ.get('HF_TOKEN'), os.environ['HF_HUB_OFFLINE'])"], capture_output=True, text=True, env=env)
    ck(r.stdout.split() == ["None", "1"], f"{f_}: token removed, offline")
import extract_sweep as XS
for key, val in (("model_file", "evil.py"), ("auto_map", {"AutoModel": "x.Y"}), ("custom_pipelines", {}), ("trust_remote_code", True)):
    d = tempfile.mkdtemp(); json.dump({"model_type": "llama", key: val}, open(d + "/config.json", "w"))
    try: XS.refuse_custom_code(d); ck(False, key)
    except SystemExit as e: ck("custom-code" in str(e), f"config with {key!r} refused before any load")
d = tempfile.mkdtemp(); json.dump({"model_type": "llama", "num_hidden_layers": 2}, open(d + "/config.json", "w")); json.dump({"auto_map": {"AutoTokenizer": "x.Y"}}, open(d + "/tokenizer_config.json", "w"))
try: XS.refuse_custom_code(d); ck(False, "tok")
except SystemExit: ck(True, "tokenizer_config.json with auto_map refused")
d = tempfile.mkdtemp(); json.dump({"model_type": "llama"}, open(d + "/config.json", "w")); XS.refuse_custom_code(d); ck(True, "a plain config passes")
d = tempfile.mkdtemp(); json.dump({"model_type": "phi3", "auto_map": {"A": "configuration_phi3.Phi3Config"}, "x": 1}, open(d + "/config.json", "w"))
ck(SO.sanitize_config(d) and "auto_map" not in json.load(open(d + "/config.json")) and os.path.exists(d + "/config.original.json") and SO.sanitize_config(d) is None, "orchestrator sanitises auto_map on the staged copy (original kept); the extractor then accepts it")
XS.refuse_custom_code(d)
# ---- (3) guard hole: ANY guard exception stops the own child, by PID, and nothing else
def alive(pid):
    try: os.kill(pid, 0); return True
    except OSError: return False
bystander = subprocess.Popen(["sleep", "30"])
for name, exc in (("TimeoutExpired", subprocess.TimeoutExpired(["df"], 60)), ("IndexError", IndexError("parse")), ("GuardError", SO.GuardError("memory 5%")), ("ValueError", ValueError("x"))):
    pids = []
    orig = subprocess.Popen
    class Spy(orig):
        def __init__(self, *a, **k): super().__init__(*a, **k); pids.append(self.pid)
    SO.subprocess.Popen = Spy
    def bad(**kw): raise exc
    try: SO.monitored_run(["sleep", "60"], bad, poll=0.2); ck(False, name)
    except SO.GuardError as e: ck("stopped by guard" in str(e) and not alive(pids[0]), f"guard raising {name}: GuardError, extractor child {pids[0]} stopped")
    finally: SO.subprocess.Popen = orig
ck(alive(bystander.pid), "a process that is not our child is untouched"); bystander.terminate(); bystander.wait()
ok_calls = []; ck(SO.monitored_run([sys.executable, "-c", "import time; time.sleep(0.5)"], lambda **kw: ok_calls.append(1), poll=0.1) is None and ok_calls, "a healthy run completes and the guards were polled")
try: SO.monitored_run([sys.executable, "-c", "import sys; sys.exit(4)"], lambda **kw: None, poll=0.1); ck(False, "rc4")
except SO.ExcludeModel: ck(True, "selfcheck exit code 4 -> ExcludeModel (model excluded, sweep goes on)")
try: SO.monitored_run([sys.executable, "-c", "import sys; sys.exit(1)"], lambda **kw: None, poll=0.1); ck(False, "rc1")
except SO.ExcludeModel: ck(False, "rc1 must not exclude")
except SO.GuardError: ck(True, "any other extractor failure stops the sweep")
# ---- (4) Llama-3.2-3B assembly: tokenizer files fetched into the model's own _tok_src, hash-verified
tk = tempfile.mkdtemp(); wd = os.path.join(tk, "weights", "unsloth__Llama-3.2-3B"); os.makedirs(wd)
fake_cfg = '{\n  "model_type": "llama",\n  "pad_token_id": 128004,\n  "unsloth_fixed": true,\n  "transformers_version": "4.52.4"\n}\n'
pin1b = dict(repo="NousResearch/Llama-3.2-1B", revision="a9745ffc3556f145a830ac0c203509ba860582a3", sha="a9745ffc3556f145a830ac0c203509ba860582a3", files={f: dict(size=None, blob=SO.LLAMA32_3B_TOK[f], lfs=None) for f in SO.LLAMA32_3B_TOK})
rec_cfg = '{\n  "model_type": "llama",\n  "transformers_version": "4.45.0.dev0"\n}\n'; SO.LLAMA32_3B_CONFIG_BLOB = SO.hashlib.sha1(b"blob %d\0" % len(rec_cfg) + rec_cfg.encode()).hexdigest()
open(os.path.join(wd, "config.json"), "w").write(fake_cfg)
def fake_runner(c, check=True, env=None):                   # stands in for curl: writes a wrong file
    open(c[c.index("-o") + 1], "w").write("wrong bytes")
try: SO.assemble_llama32_3b(wd, {"k": pin1b}, fake_runner); ck(False, "wrong tokenizer")
except SO.GuardError as e: ck("does not match" in str(e), "assembly: a wrong tokenizer file is refused by its blob id")
ck(os.path.isdir(os.path.join(wd, "_tok_src")) and not os.path.exists(os.path.join(tk, "weights", "NousResearch__Llama-3.2-1B")), "assembly fetches into _tok_src of the 3B directory (a 1B directory does not exist)")
def good_runner(c, check=True, env=None):                   # stands in for curl: writes files whose blob ids are the official ones is impossible offline, so patch the expected ids to the fake bytes
    open(c[c.index("-o") + 1], "w").write("tok:" + os.path.basename(c[c.index("-o") + 1]))
SO.LLAMA32_3B_TOK = {f: SO.git_blob_sha1.__globals__["hashlib"].sha1(b"blob %d\0" % len("tok:" + f) + ("tok:" + f).encode()).hexdigest() for f in SO.LLAMA32_3B_TOK}
for f in SO.LLAMA32_3B_TOK: pin1b["files"][f]["blob"] = SO.LLAMA32_3B_TOK[f]
open(os.path.join(wd, "config.json"), "w").write(fake_cfg); SO.assemble_llama32_3b(wd, {"k": pin1b}, good_runner)
ck(open(os.path.join(wd, "tokenizer.json")).read() == "tok:tokenizer.json" and open(os.path.join(wd, "config.json")).read() == rec_cfg, "assembly with verified files: tokenizer copied from _tok_src, config reconstructed (all in the 3B directory)")
try: SO.assemble_llama32_3b(wd, {}, fake_runner); ck(False, "nopin")
except SO.GuardError: ck(True, "assembly without the 1B pin raises GuardError (not FileNotFoundError)")
cmds = SO.download_cmds(pin1b, tempfile.mkdtemp(), pin1b["files"]); ck(all(c[c.index("curl") + 1] == "-q" for c in cmds) and len(cmds) == 3, "curl -q (no ~/.curlrc)")
dd = tempfile.mkdtemp(); fx = os.path.join(dd, "config.json"); open(fx, "w").write("{}"); pinx = dict(repo="r", sha="s" * 40, files={"config.json": dict(size=2, blob=SO.hashlib.sha1(b"blob 2\0{}").hexdigest(), lfs=None)})
ck(SO.download_cmds(pinx, dd, pinx["files"]) == [], "a file that already verifies is not downloaded again")
# ---- (5) pins: revisions honoured, mirror compared with the official listing
reg = json.load(open(os.path.join(HERE, "sweep_models.json")))
ck(all(len(m["rev"]) == 40 for m in reg if not m.get("revision")) and all(len(m["official_rev"]) == 40 for m in reg if m["hf_mirror"]), "registry: every non-step-0 row carries a 40-character commit sha, every mirror row its official sha")
def fake_api_factory(shas, wrong=None):
    def api(url):
        if "/revision/" in url:
            repo = url.split("/api/models/")[1].split("/revision/")[0]; rev = url.split("/revision/")[1]
            return {"sha": (wrong if wrong else shas.get(repo, rev))}
        return [dict(type="file", path="model.safetensors", size=1, oid="b", lfs=dict(oid="L" + url.split("/tree/")[1][:6])), dict(type="file", path="config.json", size=1, oid="B" + url.split("/tree/")[1][:3])]
    return api
m0 = [m for m in reg if m["key"] == "Llama-3.2-1B"]
pins = SO.resolve_all(m0, {}, lambda s: None, api=fake_api_factory({})); ck(pins[SO.pin_key("NousResearch/Llama-3.2-1B", m0[0]["rev"])]["sha"] == m0[0]["rev"], "--resolve-pins resolves the registered commit, not main")
try: SO.resolve_all(m0, {}, lambda s: None, api=fake_api_factory({}, wrong="f" * 40)); ck(False, "mismatch")
except SO.GuardError as e: ck("registered revision" in str(e), "--resolve-pins fails on a revision mismatch")
a_ = dict(repo="o", sha="1" * 40, files={"model.safetensors": dict(lfs="a" * 64), "config.json": dict(blob="B1")}); b_ = dict(repo="m", sha="2" * 40, files={"model.safetensors": dict(lfs="a" * 64), "config.json": dict(blob="B1")})
ck(SO.mirror_check(b_, a_, b_["files"]) == [], "mirror identical to official: no problem")
c_ = copy.deepcopy(b_); c_["files"]["model.safetensors"]["lfs"] = "b" * 64; ck(len(SO.mirror_check(c_, a_, c_["files"])) >= 1, "a different LFS sha256 is detected")
c_ = copy.deepcopy(b_); c_["files"]["config.json"]["blob"] = "B2"; ck(len(SO.mirror_check(c_, a_, c_["files"])) == 1 and SO.mirror_check(c_, a_, c_["files"], weights_only=True) == [], "a different blob id is detected (not for weights_only, Llama-3.2-3B)")
g_ = copy.deepcopy(a_); g_["files"]["model.safetensors"] = dict(lfs="*" * 64, blob="P1", size=5); m_ = copy.deepcopy(b_); m_["files"]["model.safetensors"] = dict(lfs="a" * 64, blob="P1", size=5)
ck(SO.mirror_check(m_, g_, m_["files"]) == [], "gated official listing (sha256 masked): equal LFS pointer blob id and size accepted")
m_["files"]["model.safetensors"]["blob"] = "P2"; ck(len(SO.mirror_check(m_, g_, m_["files"])) == 1, "masked sha256 and a different pointer blob id: detected")
ck(SO.mirror_check(b_, None, b_["files"]) != [], "missing official pin = problem")
# ---- (6) exclusion triggers: fp16 gate and Pythia single-token check
import format_check as FC
def synth_root(root, N=555, C=2, d=4, layers=(1, 3, 5, 8, 16, 21, 27, 32), hist=None, big=None, bad_nan=False, fp32=False):
    os.makedirs(root + "/R1"); os.makedirs(root + "/R2")
    nl = 33; json.dump(dict(context_ids=[str(i) for i in range(N)], slots=list(range(C))), open(root + "/context_ids.json", "w")); json.dump(dict(complete=True), open(root + "/progress.json", "w"))
    items = np.array(SO.M555 if N == 555 else range(1, N + 1), np.int32); np.save(root + "/items.npy", items); np.save(root + "/carrier_ids.npy", np.zeros((N, C), np.int32))
    pos = np.zeros((N, C, 2), np.int16); pos[:, :, 0], pos[:, :, 1] = 5, 6; np.save(root + "/positions.npy", pos)
    for r in ("R1", "R2"):
        for l in layers:
            a = np.ones((N, C, d), np.float32 if fp32 else np.float16)
            if big is not None and r == "R2" and l == 3: a[N - 1, 0, 0] = big
            if bad_nan and r == "R1" and l == 1: a[N - 3, 1, 2] = np.nan
            np.save(f"{root}/{r}/L{l:02d}.npy", a)
    meta = {k: 0 for k in FC.META_KEYS}; meta.update(n_items=N, n_ctx=C, d=d, n_hidden=nl, last_layer=nl - 1, layers=list(layers), dtype="float32" if fp32 else "float16", states_stored_dtype="float32" if fp32 else "float16", selfcheck=None,
                                                       layer_stats={f"{r}/L{l}": {} for r in ("R1", "R2") for l in layers}, num_span_len_hist=hist if hist is not None else [0, N * C])
    meta["tokenization"] = dict(source="tokenizers.Tokenizer.from_file(tokenizer.json)", tokenizer_json_sha256="0" * 64, tokenizers_version="0")
    if fp32: meta["fp32_storage"] = dict(reason="test")
    json.dump(meta, open(root + "/meta.json", "w"))
pm = [m for m in reg if m["key"] == "pythia-6.9b"][0]
r0 = tempfile.mkdtemp() + "/ok"; synth_root(r0); SO.validate_root(r0, pm); ck(True, "synthetic Pythia root: format and single-token histogram pass")
r1 = tempfile.mkdtemp() + "/big"; synth_root(r1, big=61000.0)
try: SO.validate_root(r1, pm); ck(False, "gate")
except SO.ExcludeModel as e: ck("fp16 storage gate" in str(e), "fp16 gate: |x| = 61000 > 6e4 in a late row of one layer -> ExcludeModel (full scan, not only the first rows)")
r5 = tempfile.mkdtemp() + "/f32"; synth_root(r5, big=70000.0, fp32=True); SO.validate_root(r5, pm); ck(True, "float32 storage (marker in meta): |x| = 70000 is fine and the root validates")
r6 = tempfile.mkdtemp() + "/f32nan"; synth_root(r6, bad_nan=True, fp32=True)
try: SO.validate_root(r6, pm); ck(False, "f32nan")
except SO.ExcludeModel as e: ck("fp32 storage gate" in str(e), "float32 storage: a non-finite value still excludes the model")
r7 = tempfile.mkdtemp() + "/f32nomark"; synth_root(r7, fp32=True); mj = json.load(open(r7 + "/meta.json")); mj.pop("fp32_storage"); mj["dtype"] = "float16"; mj["states_stored_dtype"] = "float16"; json.dump(mj, open(r7 + "/meta.json", "w"))
try: SO.validate_root(r7, pm); ck(False, "nomark")
except SO.GuardError as e: ck("float32" in str(e) and not isinstance(e, SO.ExcludeModel), "float32 files without the fp32_storage marker are a format problem (stop)")
ck("--store-fp32" in SO.extract_cmd(pm, "/m", "/o", store_fp32=True) and "--store-fp32" not in SO.extract_cmd(pm, "/m", "/o"), "orchestrator passes --store-fp32 only for the fallback re-extraction")
r8 = tempfile.mkdtemp() + "/notok"; synth_root(r8); mj = json.load(open(r8 + "/meta.json")); mj.pop("tokenization"); json.dump(mj, open(r8 + "/meta.json", "w"))
try: SO.validate_root(r8, pm); ck(False, "notok")
except SO.GuardError as e: ck("tokenization record" in str(e), "meta without the canonical-tokenisation record is a format problem (conformance gate)")
r2 = tempfile.mkdtemp() + "/nan"; synth_root(r2, bad_nan=True)
try: SO.validate_root(r2, pm); ck(False, "nan")
except SO.ExcludeModel as e: ck("fp16 storage gate" in str(e), "fp16 gate: a non-finite value beyond the first 8 items -> ExcludeModel")
r3 = tempfile.mkdtemp() + "/span"; synth_root(r3, hist=[0, 1000, 110])
try: SO.validate_root(r3, pm); ck(False, "span")
except SO.ExcludeModel as e: ck("not all one token" in str(e), "Pythia number spans of 2 tokens -> ExcludeModel")
r4 = tempfile.mkdtemp() + "/layers"; synth_root(r4, layers=(1, 3, 5, 8, 16, 21, 27, 31))
try: SO.validate_root(r4, pm); ck(False, "layers")
except SO.ExcludeModel: ck(False, "format problem must stop, not exclude")
except SO.GuardError: ck(True, "wrong layers (format/conformance) stop the sweep rather than exclude")
# Pythia single-token coverage against the stored tokenizer.json of all six sizes, with the 30 real carriers
try:
    from tokenizers import Tokenizer
    tpl = {}; 
    for l in open(os.path.join(HERE, "..", "study1", "stimuli_v1", "primary_contexts.jsonl")):
        r_ = json.loads(l); tpl.setdefault(r_["slot"], r_["text"])
    for sz in ("160m", "410m", "1b", "2.8b", "6.9b", "12b"):
        tk_ = Tokenizer.from_file(os.path.join(HERE, "..", "scale_plan", "tok", f"EleutherAI__pythia-{sz}", "tokenizer.json")); nbad = 0
        for n_ in SO.M555:
            for t_ in tpl.values():
                pre, post = t_.split("{N}"); full = tk_.encode(pre + str(n_) + post, add_special_tokens=False); a_ = len(tk_.encode(pre[:-1], add_special_tokens=False)); b_ = len(tk_.encode(pre + str(n_), add_special_tokens=False))
                if b_ - a_ != 1 or full.ids[:b_] != tk_.encode(pre + str(n_), add_special_tokens=False).ids: nbad += 1
        ck(nbad == 0, f"pythia-{sz}: every M555 number is exactly one token in all 30 carriers (tokenizer.json)")
    t160 = Tokenizer.from_file(os.path.join(HERE, "..", "scale_plan", "tok", "EleutherAI__pythia-160m", "tokenizer.json"))
    span = lambda t_, n_: len(t160.encode(t_.split("{N}")[0] + str(n_), add_special_tokens=False).ids) - len(t160.encode(t_.split("{N}")[0][:-1], add_special_tokens=False).ids)
    ck(all(span(t_, 558) == 2 for t_ in tpl.values()), "558 (first number beyond 557) is two tokens in every carrier: M555 is the single-token range")
except ImportError: print("skip: tokenizers not installed")
# ---- (7) orchestrator robustness
dd = tempfile.mkdtemp(); os.makedirs(dd + "/states"); os.makedirs(dd + "/states/m1")
try: SO.safe_rmtree_states("/tmp", scratch=dd); ck(False, "rm")
except SO.GuardError: ck(True, "local-states deletion has the realpath guard too")
SO.safe_rmtree_states(dd + "/states/m1", scratch=dd); ck(not os.path.exists(dd + "/states/m1"), "local-states deletion inside states/ works")
ck(SO.NEEDED.fullmatch("config.json") and not SO.NEEDED.fullmatch("config.json.evil") and not SO.NEEDED.fullmatch("generation_config.json") and not SO.NEEDED.fullmatch("pytorch_model.bin"), "file whitelist uses fullmatch; generation_config.json and pickles are not fetched")
b = io.StringIO()
with contextlib.redirect_stdout(b): rc = SO.main(["--dry-run", "--only", "Llama-3.2-3B", "pythia-160m@step0"])
ck(rc == 0 and "mirror vs official" in b.getvalue() and "ASSEMBLE" in b.getvalue() and "guards again immediately before the extraction" in b.getvalue(), "dry-run lists the mirror check, the assembly and the repeated guards")

# real-weights reference gate (registration section 5): enforced by the orchestrator
gd = tempfile.mkdtemp(); gm = {"olmo3": {"repo": "allenai/Olmo-3-1025-7B"}, "llama": {"repo": "NousResearch/Llama-3.2-1B"}}; gmf = gd + "/models.json"; json.dump(gm, open(gmf, "w"))
gpins = {"a": {"repo": "allenai/Olmo-3-1025-7B", "sha": "abc"}}
m3 = dict(key="Olmo-3-x", repo="allenai/Olmo-3-1125-32B", family="OLMo"); mq = dict(key="Qwen2.5-3B", repo="Qwen/Qwen2.5-3B", family="Qwen")
ck(SO.gate_arch(m3) == "olmo3" and SO.gate_arch(dict(repo="allenai/OLMo-2-0425-1B", family="OLMo")) == "olmo2" and SO.gate_arch(mq) is None, "gate architecture groups")
def gate(mm=m3): return SO.check_real_gate(mm, gate_dir=gd, models_file=gmf, pins=gpins)
try: gate(); ck(False, "nogate")
except SO.GuardError as e: ck("no result file" in str(e), "no extraction without a gate result file")
good = dict(PASS=True, real_weights=True, gate_repo="allenai/Olmo-3-1025-7B", gate_revision="abc", n_blocks_compared=6, worst_rel=1e-6)
for name, bad in (("PASS false", dict(good, PASS=False)), ("not real weights", dict(good, real_weights=False)), ("wrong model", dict(good, gate_repo="x/y")), ("unpinned revision", dict(good, gate_revision="zzz")), ("no blocks", dict(good, n_blocks_compared=0))):
    json.dump(bad, open(gd + "/olmo3.json", "w"))
    try: gate(); ck(False, name)
    except SO.GuardError as e: ck("not satisfied" in str(e), f"gate result refused: {name}")
json.dump(good, open(gd + "/olmo3.json", "w")); rec = gate()
ck(rec["sha256"] == hashlib.sha256(open(gd + "/olmo3.json", "rb").read()).hexdigest() and rec["arch"] == "olmo3", "gate passes only with a PASS real-weights result; its sha256 is returned for the run log")
ck(gate(mq) is None, "qwen2 (descriptive, Study 1 path) has no gate")
os.remove(gd + "/olmo3.json"); SO.REAL_GATE_DIR = gd; logs = []
pin_ok = dict(repo=m3["repo"], revision="a" * 40, sha="a" * 40, files={"model.safetensors": dict(size=1, blob="b", lfs="c" * 64), "config.json": dict(size=1, blob="b", lfs=None)})
try: SO.process_model(dict(m3, role="T1", rev="a" * 40), {SO.pin_key(m3["repo"], "a" * 40): pin_ok}, False, logs.append, guards=lambda **k: None); ck(False, "pm")
except SO.GuardError as e: ck("real-weights reference gate" in str(e) and not any("download" in l for l in logs), "process_model stops at the gate before any download")
print(f"ALL {n} LOGIC CHECKS PASSED")
