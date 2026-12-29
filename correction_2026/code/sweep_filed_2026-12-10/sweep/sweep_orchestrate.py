#!/usr/bin/env python
"""Sweep orchestration (Studio). ONE model at a time: pin -> download to the NAS staging folder -> verify sha256 against the pinned revision -> extract -> validate -> hash outputs
(manifest written read-only BEFORE any analysis) -> copy states to the NAS with a checksum comparison -> delete the weights. NEVER run for real before the author approves (plan section 11).

  python -I sweep_orchestrate.py --dry-run [--only KEY ...] [--max-models N]       prints every step and command, touches nothing (no network, no files, no subprocess except
                                                                                    the read-only guards, which are reported)
  python -I sweep_orchestrate.py --resolve-pins [--only KEY ...]                   Hub METADATA only (unauthenticated): writes pins.json (commit sha, per-file size, LFS sha256 / git blob id)
  python -I sweep_orchestrate.py --run [--only KEY ...]                            the real sweep (not run in the preparation of the registration)
Rules enforced in code:
  * downloads: `env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN HF_HUB_DISABLE_IMPLICIT_TOKEN=1 curl -q ...` against the pinned commit sha (`rev` of the registry, which --resolve-pins verifies); the token variables are never read, passed or printed;
  * mirror rows (Llama): every *.safetensors must have the same LFS sha256 as the official repo at the official revision and every other fetched file the same git blob id (Llama-3.2-3B: weights only);
  * only *.safetensors weights (a revision without them aborts; no pickle is ever fetched or loaded); only the files listed in the pin are fetched;
  * guards at the start of each model, immediately before the extraction, before the copy of the states, and every 60 s while the extractor runs: Studio free disk >= 40 GB, `memory_pressure` free >= 20%,
    no job of the other project that has priority on the machine, staging folder present, a single-instance lock. ANY exception of a guard (a violated guard or a guard command that fails or times out)
    stops THIS script's own extractor child (by its Popen handle = PID) and the sweep (the extraction is resumable);
  * registered exclusion triggers (plan 9.3): selfcheck exit code 4, Pythia number span not one token, a non-finite value (an fp16 gate failure first triggers a re-extraction with float32 storage, extract_sweep.py --store-fp32), step-0 revision without safetensors -> ExcludeModel: the model is
    logged in excluded_models.json (read by sweep_summary.py --excluded), its weights are deleted and the sweep goes on with the next model; any other problem stops the sweep;
  * a config.json with auto_map is sanitised on the staged copy (original kept, hashed in the manifest); the extractor refuses any config that still names code (model_file, auto_map, ...);
  * the only staging path ever written is NAS_ROOT (weights/, states/, hashes/, randinit/); weights are deleted only inside NAS_ROOT/weights/<one model dir>;
  * order = the registered extraction list of plan section 10 (registry field `order`), never reordered after any result."""
import argparse, hashlib, json, os, re, shlex, shutil, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sweep_manifest as SM, layer_table, format_check, conformance_check
REPO = os.path.normpath(os.path.join(HERE, ".."))
def load_local_config():
    """Local, UNHASHED configuration (machine-specific paths and the priority-process pattern; never attached to the registration): SWEEP_LOCAL_CONFIG or <repo>/local/sweep_local.json.
    Keys: staging_dir, scratch_dir, python, priority_process_pattern, real_gate_dir."""
    p = os.environ.get("SWEEP_LOCAL_CONFIG") or os.path.join(REPO, "local", "sweep_local.json")
    return json.load(open(p)) if os.path.exists(p) else {}
LOCAL = load_local_config()
NAS_ROOT = os.environ.get("SWEEP_STAGING") or LOCAL.get("staging_dir") or os.path.join(REPO, "sweep_staging")      # the dedicated staging folder (the only staging path written)
SCRATCH = os.environ.get("SWEEP_SCRATCH") or LOCAL.get("scratch_dir") or os.path.join(REPO, "sweep_runs")
PRIORITY_PATTERN = os.environ.get("SWEEP_PRIORITY_PATTERN") or LOCAL.get("priority_process_pattern")      # substring of the command line of a higher-priority job: the sweep stops while one runs
REAL_GATE_DIR = os.environ.get("SWEEP_REAL_GATE_DIR") or LOCAL.get("real_gate_dir") or os.path.join(HERE, "refcheck", "real_gate")
REAL_GATE_MODELS = os.path.join(HERE, "refcheck", "real_gate_models.json")
CONTEXTS = os.path.normpath(os.path.join(HERE, "..", "study1", "stimuli_v1", "primary_contexts.jsonl"))
PY = LOCAL.get("python") or sys.executable                      # interpreter of the extractor child (local config; default: the interpreter running this script)
MIN_FREE_GB, MIN_MEM_FREE_PCT, POLL_S = 40.0, 20.0, 60
TOKEN_VARS = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")
FROZEN_CODE = ["extract_sweep.py", "randinit_plan_sweep.py", "layer_table.py", "layer_table.json", "format_check.py", "conformance_check.py", "make_analysis_root.py", "sweep_orchestrate.py", "sweep_manifest.py"]
M555 = [n for n in range(1, 558) if n not in (531, 541)]

class GuardError(RuntimeError): pass
class ExcludeModel(GuardError):
    """A registered exclusion trigger (plan 9.3 / registration section 4): the model is excluded and the sweep continues with the next one."""

# ------------------------------------------------------------------ guards (parsers are pure, tested with canned output)
def parse_df_free_gb(df_k_output):
    """`df -k PATH` -> free GiB of the last line (columns: fs 1024-blocks used available ...)."""
    last = [l for l in df_k_output.strip().splitlines() if l.strip()][-1].split(); return int(last[3]) / 1024 / 1024
def parse_memory_free_pct(mp_output):
    m = re.search(r"free percentage:\s*(\d+)%", mp_output)
    if not m: raise GuardError("cannot parse memory_pressure output")
    return float(m.group(1))
def priority_running(ps_output, own_pid, pattern):
    """Lines of `ps -axo pid,command` that match the configured priority-process pattern (not this script, not ps/pgrep/ssh shells that merely mention it)."""
    out = []
    if not pattern: return out
    for l in ps_output.splitlines():
        parts = l.strip().split(None, 1)
        if len(parts) < 2 or not parts[0].isdigit() or int(parts[0]) == own_pid: continue
        c = parts[1]
        if pattern in c and not re.search(r"\b(pgrep|ps -ax|ssh|grep|sweep_orchestrate)", c): out.append(c[:120])
    return out
def gate_arch(m):
    """Architecture group of the real-weights reference gate (registration section 5); None = no gate (qwen2: descriptive models on the Study 1 path)."""
    f = m["family"]
    if f == "Qwen": return None
    if f == "OLMo": return "olmo2" if "OLMo-2" in m["repo"] else "olmo3"
    return {"Llama": "llama", "Pythia": "gpt_neox", "Granite": "granite", "Phi-4": "phi3", "Falcon3": "falcon3"}[f]
def check_real_gate(m, gate_dir=None, models_file=None, pins=None):
    """No extraction of an architecture until its real-weights gate result (refcheck_compare.py --real ...) exists in the gate directory as <arch>.json, says PASS, was computed on the registered gate model
    (repo and, if pins are given, the pinned commit sha) and has more than 0 blocks compared. Returns the record (file, sha256) that is written to the run log; any failure is a GuardError (the sweep stops)."""
    arch = gate_arch(m)
    if arch is None: return None
    fp = os.path.join(gate_dir or REAL_GATE_DIR, arch + ".json")
    if not os.path.isfile(fp): raise GuardError(f"real-weights reference gate for architecture {arch} has no result file ({fp}): run it first (refcheck_compare.py --real); no model of this architecture is extracted")
    raw = open(fp, "rb").read(); r = json.loads(raw); gm = json.load(open(models_file or REAL_GATE_MODELS)).get(arch)
    if not isinstance(gm, dict): raise GuardError(f"no registered gate model for {arch}")
    bad = []
    if r.get("PASS") is not True: bad.append("PASS is not true")
    if r.get("real_weights") is not True: bad.append("not a real-weights result")
    if r.get("gate_repo") != gm["repo"]: bad.append(f"gate model {r.get('gate_repo')} != registered {gm['repo']}")
    if not (r.get("n_blocks_compared") or 0) >= 1: bad.append("no blocks compared")
    if pins is not None and not any(p.get("repo") == gm["repo"] and p.get("sha") == r.get("gate_revision") for p in pins.values()): bad.append("gate revision is not a pinned commit of the gate model")
    if bad: raise GuardError(f"real-weights reference gate for {arch} ({fp}) not satisfied: " + "; ".join(bad) + "; no model of this architecture is extracted until a dated amendment fixes it")
    return dict(arch=arch, file=os.path.basename(fp), sha256=hashlib.sha256(raw).hexdigest(), gate_repo=gm["repo"], gate_revision=r.get("gate_revision"), worst_rel=r.get("worst_rel"))
def run_ro(cmd):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout
def check_guards(runner=run_ro, nas=NAS_ROOT, scratch_path=None, own_pid=None, report_only=False, priority_pattern=PRIORITY_PATTERN):
    """-> dict of readings; raises GuardError on violation unless report_only."""
    own_pid = own_pid or os.getpid(); r = {}
    r["free_disk_gb"] = parse_df_free_gb(runner(["df", "-k", scratch_path or os.path.expanduser("~")]))
    r["mem_free_pct"] = parse_memory_free_pct(runner(["memory_pressure"]))
    r["priority_processes"] = priority_running(runner(["ps", "-axo", "pid,command"]), own_pid, priority_pattern); r["nas_present"] = os.path.isdir(nas)
    bad = []
    if r["free_disk_gb"] < MIN_FREE_GB: bad.append(f"free disk {r['free_disk_gb']:.1f} GB < {MIN_FREE_GB}")
    if r["mem_free_pct"] < MIN_MEM_FREE_PCT: bad.append(f"memory free {r['mem_free_pct']:.0f}% < {MIN_MEM_FREE_PCT:.0f}%")
    if not priority_pattern: bad.append("priority process pattern not configured (local config / SWEEP_PRIORITY_PATTERN): refusing to run without it")
    if r["priority_processes"]: bad.append("a priority process is running (configured pattern)")
    if not r["nas_present"]: bad.append(f"NAS folder {nas} missing")
    r["violations"] = bad
    if bad and not report_only: raise GuardError("; ".join(bad))
    return r

class Lock:
    def __init__(self, path): self.path = path
    def __enter__(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        try: self.fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(self.fd, str(os.getpid()).encode())
        except FileExistsError: raise GuardError(f"lock {self.path} exists: another sweep instance (or a stale lock to be removed by the author) - one model at a time")
        return self
    def __exit__(self, *a): os.close(self.fd); os.remove(self.path)

# ------------------------------------------------------------------ Hub metadata (pins) and downloads
def hub_env():
    """Environment of every Hub-touching subprocess: no token variable, implicit token disabled."""
    e = {k: v for k, v in os.environ.items() if k not in TOKEN_VARS}; e["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"; return e
def run_env():
    """Environment of the extractor child: hub_env plus offline mode (every load is from the local staging directory)."""
    e = hub_env(); e.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1"); return e
def env_prefix():
    return ["env", "-u", "HF_TOKEN", "-u", "HUGGING_FACE_HUB_TOKEN", "HF_HUB_DISABLE_IMPLICIT_TOKEN=1"]
def api_get(url):
    import urllib.request
    req = urllib.request.Request(url, headers={"User-Agent": "scale-sweep-meta/1"})           # plain urllib: no huggingface_hub, no token lookup
    with urllib.request.urlopen(req, timeout=60) as r: return json.loads(r.read())
def pin_key(repo, rev): return f"{repo}@{rev}"
def resolve_pin(repo, revision="main", expect_sha=None, api=None):
    """Metadata only: commit sha + per-file listing at that commit (recursive tree; LFS sha256, git blob id, size). A revision registered as a full commit sha (expect_sha) must resolve to exactly that sha."""
    api = api or api_get
    info = api(f"https://huggingface.co/api/models/{repo}/revision/{revision}"); sha = info["sha"]
    if expect_sha and sha != expect_sha: raise GuardError(f"{repo}@{revision} resolves to {sha}, the registered revision is {expect_sha}: refusing")
    tree = api(f"https://huggingface.co/api/models/{repo}/tree/{sha}?recursive=1")
    if len(tree) >= 1000: raise GuardError(f"{repo}@{sha}: tree listing may be paginated ({len(tree)} entries); not handled")
    files = {t["path"]: dict(size=t.get("size"), blob=t.get("oid"), lfs=(t.get("lfs") or {}).get("oid")) for t in tree if t["type"] == "file"}
    return dict(repo=repo, revision=revision, sha=sha, files=files, resolved=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
NEEDED = re.compile(r"(config\.json|tokenizer\.json|tokenizer_config\.json|special_tokens_map\.json|tokenizer\.model|vocab\.json|merges\.txt|added_tokens\.json|model\.safetensors\.index\.json|model(-\d+-of-\d+)?\.safetensors)")      # generation_config.json is not fetched: the extractor does not use it (the Llama-3.2-1B mirror copy is invalid JSON)
def select_files(pin, config_only=False):
    sel = {p: v for p, v in pin["files"].items() if NEEDED.fullmatch(p) and not (config_only and p.endswith(".safetensors"))}
    if not config_only and not any(p.endswith(".safetensors") for p in sel): raise GuardError(f"{pin['repo']}@{pin['revision']}: no *.safetensors in the pinned revision (pickle is never fetched)")
    return sel
def download_cmds(pin, dest, files):
    """curl -q (no ~/.curlrc); a file that already verifies against the pin is skipped (curl -C - on a complete file can return an error)."""
    return [env_prefix() + ["curl", "-q", "-L", "--fail", "--silent", "--show-error", "-C", "-", "-o", os.path.join(dest, p), f"https://huggingface.co/{pin['repo']}/resolve/{pin['sha']}/{p}"]
            for p in sorted(files) if not (os.path.isfile(os.path.join(dest, p)) and not verify_files(dest, {p: files[p]}))]
def git_blob_sha1(path):
    h = hashlib.sha1(b"blob %d\0" % os.path.getsize(path))
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
    return h.hexdigest()
def verify_files(dest, files):
    """LFS files by sha256, others by git blob sha1, against the pin. Returns list of problems."""
    P = []
    for p, v in sorted(files.items()):
        f = os.path.join(dest, p)
        if not os.path.isfile(f): P.append(f"missing {p}"); continue
        if v.get("size") is not None and os.path.getsize(f) != v["size"]: P.append(f"size {p}")
        if v.get("lfs"):
            if SM.sha256_file(f) != v["lfs"]: P.append(f"sha256 mismatch {p}")
        elif v.get("blob") and git_blob_sha1(f) != v["blob"]: P.append(f"git blob id mismatch {p}")
    return P

def mirror_check(pin, off, files, weights_only=False):
    """Mirror against the official repo at the official revision: equal LFS sha256 for every *.safetensors (gated repos mask it in the unauthenticated listing: then equal git blob id and size of the LFS pointer file, which encodes sha256 and size; no official weight file missing), equal git blob id for every other fetched file
    (weights_only: Llama-3.2-3B, whose tokenizer and config are replaced by verified files). Returns problems."""
    if off is None: return ["no pin of the official repository (run --resolve-pins)"]
    P = []
    for p, v in sorted(files.items()):
        o = off["files"].get(p)
        if p.endswith(".safetensors"):
            if not o or not v.get("lfs"): P.append(f"{p}: missing in the official listing or no LFS sha256 in the mirror listing"); continue
            if re.fullmatch(r"[0-9a-f]{64}", o.get("lfs") or ""):
                if o["lfs"] != v["lfs"]: P.append(f"{p}: LFS sha256 differs from {off['repo']}@{off['sha'][:10]}")
            elif o.get("blob") != v.get("blob") or o.get("size") != v.get("size"):       # gated official repos mask the sha256 in the unauthenticated listing; the git blob id of the LFS POINTER file (which contains sha256 and size) is listed
                P.append(f"{p}: LFS pointer blob id or size differs from {off['repo']}@{off['sha'][:10]} (official sha256 masked)")
        elif not weights_only and (not o or o.get("blob") != v.get("blob")): P.append(f"{p}: git blob id differs from {off['repo']}@{off['sha'][:10]}")
    for p, o in off["files"].items():
        if p.endswith(".safetensors") and p not in files: P.append(f"official weight file {p} missing in the mirror")
    return P

def sanitize_config(wdir):
    """HF configs of some models (Phi-4-mini) list `auto_map` (code pointers). No code is ever fetched or run, but the extractor refuses any config naming code: on the STAGED copy the auto_map key is removed
    (original kept as config.original.json; its blob id is in the pin). Any other custom-code key is left for the extractor to refuse."""
    fp = os.path.join(wdir, "config.json"); cfg = json.load(open(fp))
    if "auto_map" not in cfg: return None
    shutil.copy(fp, os.path.join(wdir, "config.original.json")); del cfg["auto_map"]
    with open(fp, "w") as f: json.dump(cfg, f, indent=2)
    return "auto_map removed from the staged config.json (original kept as config.original.json)"

# ------------------------------------------------------------------ extraction command
def extract_cmd(m, model_dir, out, store_fp32=False):
    tag = m.get("layer_tag", m["key"].split("@")[0]); e = layer_table.entry(tag)
    c = [PY, "-I", os.path.join(HERE, "extract_sweep.py"), "--backend", "mlx", "--model", model_dir, "--mlx-dtype", "float32", "--out", out, "--contexts", CONTEXTS,
         "--r2-offset", "1", "--layers", "all" if e["all_layer"] else "table:" + tag, "--skip-weight-sha", "--chunk-items", "20", "--batch", "16"]
    if m["mode"] == "digit_split_m555": c += ["--digit-split", "--nums", ",".join(map(str, M555))]
    elif m["mode"] == "digit_split": c += ["--digit-split", "--nums", "1-999"]
    elif m["mode"] == "randinit": c += ["--random-init", str(m["seed"]), "--nums", "1-999"]
    else: c += ["--nums", "1-999"]
    return c + (["--store-fp32"] if store_fp32 else [])

def safe_rmtree_weights(path, nas=NAS_ROOT):
    ap = os.path.realpath(path); base = os.path.realpath(os.path.join(nas, "weights"))
    if os.path.dirname(ap) != base: raise GuardError(f"refusing to delete {ap}: not a model directory directly under {base}")
    shutil.rmtree(ap)

def order_models(reg, only=None):
    ms = [m for m in reg if m.get("order") is not None and not m.get("seen") or (only and m["key"] in only)]
    if only: ms = [m for m in reg if m["key"] in only]
    return sorted(ms, key=lambda m: (m["order"] is None, m["order"]))

# ------------------------------------------------------------------ one model
def process_model(m, pins, dry, log, guards=check_guards, runner=subprocess.run):
    key = m["key"]; safe = key.replace(":", "_").replace("@", "_at_"); wdir = os.path.join(NAS_ROOT, "weights", f"{m['repo'].replace('/', '__')}" + (f"__{m['revision']}" if m.get("revision") else "")); co = bool(m.get("config_only"))
    sdir = os.path.join(SCRATCH, "states", safe); nsdir = os.path.join(NAS_ROOT, "states", safe); hdir = os.path.join(NAS_ROOT, "hashes")
    pin = pins.get(pin_key(m["repo"], m.get("revision") or m.get("rev") or "main")); steps = []
    def gate_step():
        g = check_real_gate(m, pins=pins)
        if g: log(f"[{key}] real-weights gate {g['arch']}: PASS, result file sha256 {g['sha256']}"); log_jsonl(dict(key=key, real_gate=g))
    def step(name, cmd=None, fn=None):
        steps.append(name); log(f"[{key}] {name}" + ("" if cmd is None else "\n    " + " ".join(shlex.quote(c) for c in cmd)))
        if not dry and fn: return fn()
    if pin is None and not dry: raise GuardError(f"no pin for {m['repo']}@{m.get('revision') or m.get('rev')}: run --resolve-pins first")
    if pin and m.get("rev") and pin["sha"] != m["rev"]: raise GuardError(f"pin {pin['sha']} != registered revision {m['rev']} for {m['key']}")
    try: files = select_files(pin, co) if pin else None
    except GuardError as e:
        if m["role"] == "step0": raise ExcludeModel(f"step-0 baseline skipped: {e}")
        raise
    step("real-weights reference gate of the architecture: result file present and PASS, its sha256 recorded in the run log (registration section 5)", fn=gate_step)
    guard = lambda: guards(scratch_path=os.path.expanduser("~"))
    step("guards (disk >= 40 GB, memory free >= 20%, no priority job (configured process pattern), staging folder present)", fn=guard)
    if m.get("hf_mirror") and not co:
        off = pins.get(pin_key(m["official"], m.get("official_rev"))) if not dry else None
        step(f"mirror vs official: LFS sha256 of every weight file" + ("" if m.get("special") else " and git blob id of every other file") + f" against {m['official']}@{(m.get('official_rev') or '')[:10]}",
             fn=lambda: (lambda P: (_ for _ in ()).throw(GuardError("mirror differs from the official repository: " + "; ".join(P))) if P else None)(mirror_check(pin, off, files, weights_only=bool(m.get("special")))))
    if not co or True:
        step(f"mkdir {wdir}" + (" (config + tokenizer only: random-init needs no weights)" if co else ""), fn=lambda: os.makedirs(wdir, exist_ok=True))
        for i, c in enumerate(download_cmds(pin, wdir, files) if files else [env_prefix() + ["curl", "...", f"(per pinned file of {m['repo']}@{m.get('revision', 'main')})"]]):
            step(f"download {i + 1}", c, fn=lambda c=c: runner(c, check=True, env=hub_env()))
        step("verify sha256 (LFS) / git blob id against the pin", fn=lambda: (lambda P: (_ for _ in ()).throw(GuardError("verification failed: " + "; ".join(P))) if P else None)(verify_files(wdir, files)))
    if m.get("special") == "llama32_3b_mirror": step("ASSEMBLE Llama-3.2-3B mirror: tokenizer files fetched into _tok_src of this model directory from the pinned NousResearch/Llama-3.2-1B (blob ids = official 3.2-3B), config.json reconstructed from unsloth (git blob sha1 47d4a5aa69cdef91a53b77f5c5583647a578ca0e); see SCALE_STUDY_PLAN 2.3", fn=lambda: assemble_llama32_3b(wdir, pins, runner))
    step("sanitise config.json (auto_map only)", fn=lambda: (lambda r: log(f"[{key}] {r}") if r else None)(sanitize_config(wdir)))
    cmd = extract_cmd(m, wdir, sdir)
    step("guards again immediately before the extraction", fn=guard)
    step("extract (monitored: guards every 60 s; ANY guard exception stops the own child)", cmd, fn=lambda: monitored_run(cmd, guards))
    def validate_with_fp32_fallback():
        """fp16 storage gate (registration section 4): if it fails the model is stored in float32 (same format otherwise, `fp32_storage` in meta; study1/analyze.py reads float32 unchanged, tested);
        a non-finite value in float32 excludes the model."""
        try: return validate_root(sdir, m)
        except ExcludeModel as e:
            if "fp16 storage gate" not in str(e): raise
            log(f"[{key}] fp16 storage gate failed ({e}); re-extracting with float32 storage")
            safe_rmtree_states(sdir); guard(); c32 = extract_cmd(m, wdir, sdir, store_fp32=True); monitored_run(c32, guards); return validate_root(sdir, m)
    step("validate format (FORMAT.md) and layers against the filed table (F4); fp16 gate with float32-storage fallback", fn=validate_with_fp32_fallback)
    step(f"hash outputs -> {os.path.join(hdir, safe + '_MANIFEST.sha256')} (read-only; BEFORE any analysis)", fn=lambda: write_manifest(sdir, hdir, safe, m, pin, files, FROZEN_CODE))
    step("guards again before the copy of the states", fn=guard)
    step(f"copy states to {nsdir} and compare checksums", fn=lambda: copy_and_compare(sdir, nsdir))
    step(f"delete weights {wdir}", fn=lambda: safe_rmtree_weights(wdir))
    return steps

LLAMA32_3B_TOK = {"tokenizer.json": "5cc5f00a5b203e90a27a3bd60d1ec393b07971e8", "tokenizer_config.json": "cb9ec25536e44d86778b10509d3e5bdca459a5cf", "special_tokens_map.json": "cfabacc2620186cd3dd4b1dde9a37e057208636e"}
LLAMA32_3B_CONFIG_BLOB = "47d4a5aa69cdef91a53b77f5c5583647a578ca0e"
def assemble_llama32_3b(wdir, pins, runner=subprocess.run):
    """Tokenizer files of Llama-3.2-3B = the three files of the pinned NousResearch/Llama-3.2-1B (official blob ids equal), fetched into wdir/_tok_src (a persistent subfolder of THIS model's directory, deleted
    with it), verified by git blob id and copied; config.json reconstructed from the unsloth copy (blob id check)."""
    P = next((p for p in pins.values() if p["repo"] == "NousResearch/Llama-3.2-1B"), None)
    if P is None: raise GuardError("no pin for NousResearch/Llama-3.2-1B (tokenizer source of Llama-3.2-3B)")
    tdir = os.path.join(wdir, "_tok_src"); os.makedirs(tdir, exist_ok=True)
    sel = {f: P["files"][f] for f in LLAMA32_3B_TOK}
    for c in download_cmds(P, tdir, sel): runner(c, check=True, env=hub_env())
    cfg = open(os.path.join(wdir, "config.json")).read(); lines = [l for l in cfg.split("\n") if "pad_token_id" not in l and "unsloth_fixed" not in l]
    c = "\n".join(lines).replace('"4.52.4"', '"4.45.0.dev0"').rstrip("\n") + "\n"; b = c.encode(); sha = hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()
    if sha != LLAMA32_3B_CONFIG_BLOB: raise GuardError(f"reconstructed config.json blob id {sha} != official {LLAMA32_3B_CONFIG_BLOB[:8]}...")
    open(os.path.join(wdir, "config.json"), "w").write(c)
    for f, want in LLAMA32_3B_TOK.items():
        src = os.path.join(tdir, f)
        if not os.path.isfile(src) or git_blob_sha1(src) != want: raise GuardError(f"{f} from NousResearch/Llama-3.2-1B does not match the official 3.2-3B blob id")
        shutil.copy(src, os.path.join(wdir, f))

def monitored_run(cmd, guards, poll=POLL_S, env=None):
    """Run the extractor child; every `poll` s evaluate the guards. ANY exception of a guard (violation, timeout of df/ps/memory_pressure, parse error) fails closed: the child (own Popen handle only) is stopped."""
    p = subprocess.Popen(cmd, env=env or run_env()); t = time.time()
    try:
        while True:
            try: rc = p.wait(timeout=poll); break
            except subprocess.TimeoutExpired:
                try: guards(scratch_path=os.path.expanduser("~"))
                except Exception as e:
                    raise GuardError(f"extractor stopped by guard after {time.time() - t:.0f} s: {e!r}")
    finally:
        if p.poll() is None:                              # our own child only, by its Popen handle; the extraction is resumable (progress.json)
            p.terminate()
            try: p.wait(timeout=120)
            except subprocess.TimeoutExpired: p.kill(); p.wait()
    if rc == 3: raise GuardError("extractor exited 3 (--max-seconds, incomplete)")
    if rc == 4: raise ExcludeModel("selfcheck failed on the real weights: model excluded (k from the k(N) table); if every model of the architecture fails, the extractor fix needs a dated amendment")
    if rc != 0: raise GuardError(f"extractor exit code {rc}")

def validate_root(root, m):
    tag = m.get("layer_tag", m["key"].split("@")[0]); e = layer_table.entry(tag); meta = json.load(open(os.path.join(root, "meta.json")))
    exp_items = M555 if m["mode"] == "digit_split_m555" else None
    P = format_check.validate_root(root, expect_layers=(list(range(1, e["L"] + 1)) if e["all_layer"] else e["layers"]), expect_items=exp_items) + conformance_check.check_layers_meta(meta, tag)
    if m["mode"] == "randinit":
        try: conformance_check.check_meta_randinit(meta, m["arch"])
        except AssertionError as ex: P.append(str(ex))
    X = [x for x in P if "storage gate" in x]; P = [x for x in P if x not in X]
    if m["mode"] == "digit_split_m555":                # Pythia runs in digit-split mode (merged space), which does not itself require single tokens: enforce the registered trigger here
        h = list(meta.get("num_span_len_hist") or [])
        if len(h) != 2 or h[0] != 0 or h[1] != meta["n_items"] * meta["n_ctx"]: X.append(f"Pythia: number spans are not all one token (span-length histogram {h})")
    if P: raise GuardError("format/conformance problems: " + "; ".join(P))
    if X: raise ExcludeModel("registered exclusion trigger: " + "; ".join(X))

def write_manifest(root, hdir, safe, m, pin, files, code):
    os.makedirs(hdir, exist_ok=True); out = os.path.join(hdir, safe + "_MANIFEST.sha256")
    extra = [f"model {m['key']} repo {m['repo']} revision {pin['sha'] if pin else 'none (config-only)'}"] + [f"weight {p} sha256 {v['lfs']}" for p, v in sorted((files or {}).items()) if v.get("lfs")] + \
            [f"code {c} sha256 {SM.sha256_file(os.path.join(HERE, c))}" for c in code]
    SM.write(root, out, extra); os.chmod(out, 0o444)

def safe_rmtree_states(path, scratch=None):
    ap = os.path.realpath(path); base = os.path.realpath(os.path.join(scratch or SCRATCH, "states"))
    if os.path.dirname(ap) != base: raise GuardError(f"refusing to delete {ap}: not a model directory directly under {base}")
    shutil.rmtree(ap)

def copy_and_compare(src, dst):
    os.makedirs(dst, exist_ok=False); shutil.copytree(src, dst, dirs_exist_ok=True)
    tmp = os.path.join(os.path.dirname(dst), os.path.basename(dst) + "_check.sha256"); SM.write(src, tmp)
    P = SM.verify(tmp, dst); os.remove(tmp)
    if P: raise GuardError("NAS copy differs from the local states: " + "; ".join(P))
    safe_rmtree_states(src)

def resolve_all(ms, pins, log, api=None):
    """--resolve-pins: metadata only. Every registered row is resolved at ITS revision: a full commit sha (registry `rev`) must resolve to itself (mismatch = GuardError); a branch (step-0 rows) is resolved
    once and its sha reported. Mirror rows also resolve the official repository at `official_rev`, and the mirror is compared with it."""
    for m in ms:
        rev = m.get("revision") or m.get("rev") or "main"; k = pin_key(m["repo"], rev)
        if k not in pins: pins[k] = resolve_pin(m["repo"], rev, expect_sha=m.get("rev") if not m.get("revision") else None, api=api); log(f"pinned {k} {pins[k]['sha']}")
        if m.get("hf_mirror") and m.get("official_rev"):
            ko = pin_key(m["official"], m["official_rev"])
            if ko not in pins: pins[ko] = resolve_pin(m["official"], m["official_rev"], expect_sha=m["official_rev"], api=api); log(f"pinned {ko} {pins[ko]['sha']}")
            if not m.get("config_only"):
                Pm = mirror_check(pins[k], pins[ko], select_files(pins[k]), weights_only=bool(m.get("special"))); pins[k]["mirror_check"] = dict(official=ko, problems=Pm)
                log(f"mirror check {m['key']}: " + ("identical to the official listing" if not Pm else "DIFFERENCES " + "; ".join(Pm)))
    return pins

def log_jsonl(rec):
    os.makedirs(SCRATCH, exist_ok=True); open(os.path.join(SCRATCH, "sweep_log.jsonl"), "a").write(json.dumps(dict(rec, t=time.strftime("%Y-%m-%dT%H:%M:%S%z"))) + "\n")

def record_exclusion(m, reason):
    fp = os.path.join(SCRATCH, "excluded_models.json"); ex = json.load(open(fp)) if os.path.exists(fp) else {}
    ex[m["key"]] = reason; json.dump(ex, open(fp, "w"), indent=1)

def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--registry", default=os.path.join(HERE, "sweep_models.json")); ap.add_argument("--pins", default=os.path.join(HERE, "pins.json"))
    g = ap.add_mutually_exclusive_group(required=True); g.add_argument("--dry-run", action="store_true"); g.add_argument("--resolve-pins", action="store_true"); g.add_argument("--run", action="store_true")
    ap.add_argument("--only", nargs="*"); ap.add_argument("--max-models", type=int); a = ap.parse_args(argv)
    reg = json.load(open(a.registry)); ms = order_models(reg, a.only)[: a.max_models]; log = lambda s: print(s, flush=True)
    if a.resolve_pins:
        pins = json.load(open(a.pins)) if os.path.exists(a.pins) else {}
        resolve_all(ms, pins, log); json.dump(pins, open(a.pins, "w"), indent=1, sort_keys=True); return 0
    pins = json.load(open(a.pins)) if os.path.exists(a.pins) else {}
    if a.dry_run:
        r = check_guards(report_only=True) if shutil.which("memory_pressure") else {"note": "guards not evaluable on this host (no memory_pressure)"}; log("guards (report only): " + json.dumps(r))
        log(f"staging {NAS_ROOT}; scratch {SCRATCH}; python {PY}; order: " + ", ".join(m["key"] for m in ms))
        for m in ms: process_model(m, pins, True, log)
        log(f"DRY RUN: {len(ms)} models, nothing downloaded, nothing written"); return 0
    with Lock(os.path.join(SCRATCH, "sweep.lock")):
        for m in ms:
            t = time.time()
            try: process_model(m, pins, False, log)
            except ExcludeModel as e:
                log(f"EXCLUDED {m['key']}: {e}"); log_jsonl(dict(key=m["key"], excluded=str(e))); record_exclusion(m, str(e))
                wd = os.path.join(NAS_ROOT, "weights", m["repo"].replace("/", "__") + (f"__{m['revision']}" if m.get("revision") else ""))
                if os.path.isdir(wd): safe_rmtree_weights(wd)
                continue
            except GuardError as e:
                log(f"STOP at {m['key']}: {e}"); log_jsonl(dict(key=m["key"], stopped=str(e))); return 2
            except Exception as e:                               # anything else: logged before it propagates
                log_jsonl(dict(key=m["key"], error=repr(e))); raise
            log_jsonl(dict(key=m["key"], ok=True, secs=round(time.time() - t)))
    return 0

if __name__ == "__main__":
    sys.exit(main())
