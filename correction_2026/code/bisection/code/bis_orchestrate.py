#!/usr/bin/env python
"""Orchestration of the bisection experiment: the 16 models of the plan (section 2) in the plan's order, ONE model on disk at a time. DRY RUN IS THE DEFAULT.
Guards, pins, verified unauthenticated downloads, the single-instance lock, the real-weights gate and the weight deletion come from sweep/sweep_orchestrate.py (imported, not copied, not edited).
Per model: real-weights gate of the architecture -> guards -> memory precondition -> one model on disk -> mirror check -> download (no token) -> verify against the pin -> sanitise config ->
bis_run.py (monitored: guards every `child_guard_every_s`, and the child's footprint against its cap) -> hash the outputs -> bis_analyze.py -> delete the weights (only if the outputs are hashed AND analysed).
After the sixth labelled model: ONE interim look (stop when at most one of the six is not "Unusable"). A total of `cost_ceiling_gpu_hours` hours of logged forward time is allowed; models not reached are
recorded as "not run (cost)" (decided from times only). A technical failure pauses the study with a record and the next start runs the model from scratch in a new folder; a model is excluded only when
selfcheck or tokenizer preflight fails a second time (one retry) or an inconsistent run happens a second time. Only the child process started here is ever stopped; no other process is touched.

  python -I -B bis_orchestrate.py                    DRY RUN: prints every step and command, touches nothing
  python -I -B bis_orchestrate.py --run --osf-filing F --plan P
        real run; needs the flag, the filing record F (JSON: osf_url https://osf.io/..., filed_utc, plan_sha256, code_sha256 {file: sha256}, stimulus_sha256 {file: sha256}) and the plan file P whose
        hash the record carries. The record is made by the project owner after filing; this script never creates it. `--print-hashes` prints the two blocks for it.
Exit codes: 0 done (or dry run), 1 error, 2 refused or paused (guard, filing, inconsistent run), 3 interim look stopped the study, 4 technical failure (paused), 5 own-memory stop (paused, resumable)."""
from __future__ import annotations
import argparse, hashlib, json, os, re, shutil, subprocess, sys, time
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import bis_common as BC, bis_prompts as BP
sys.path.insert(0, BC.SWEEP)
import sweep_orchestrate as SO                          # noqa: E402  (imported: guards, pins, downloads, lock, real-weights gate, weight deletion)

SETTINGS = BC.load_settings()
STAGING = os.environ.get("BIS_STAGING") or SO.NAS_ROOT         # local folder for weights (weights/<repo>__<rev>); the only staging path written
BIS_ROOT = os.environ.get("BIS_ROOT") or os.path.join(SO.SCRATCH, "bisection")      # outputs, records, lock
DEFAULT_PLAN = os.environ.get("BIS_PLAN_FILE") or os.path.join(BC.BIS, "BISECTION_PLAN_v1.0.md")
EXIT_PAUSE_TECHNICAL, EXIT_PAUSE_MEMORY = 4, 5
PLAN_16, FIRST_SIX = SETTINGS["plan_16"], SETTINGS["first_six"]


class FilingError(RuntimeError): pass
class TechnicalFailure(SO.GuardError):
    """Crash, out of memory, batched != unbatched, ... : pause with a record; not an exclusion, not counted in the interim look."""
class InconsistentRun(SO.GuardError):
    """Inconsistent resume or a finished run that does not verify: pause, keep the folder; one rerun from scratch is allowed, a second event excludes."""
class NotRunCost(Exception):
    """The model is not run because of the cost ceiling (decided from times only)."""
class OwnMemoryStop(SO.GuardError):
    """The model's own memory passed its cap (own accounting or the outside footprint check): resumable pause."""


def stimulus_set(m, settings=None):
    return "common" if m["family"] in (settings or SETTINGS)["common_set_families"] else "extended"

def expected_start_token(m, settings=None):
    """Plan section 3: a start token is prepended for the Llama models (their tokenizer files prescribe one) and not for the others."""
    return "yes" if m["family"] in (settings or SETTINGS)["start_token_families"] else "no"

def model_order(reg, settings=None):
    """The first six as in the plan, then the rest by size (params_B, ties by name). Returns registry rows."""
    s = settings or SETTINGS; by = {m["key"]: m for m in reg}; missing = [k for k in s["plan_16"] if k not in by]
    if missing: raise SystemExit(f"registry lacks {missing}")
    if s["plan_16"][:len(s["first_six"])] != s["first_six"]: raise SystemExit("settings: first_six is not the head of plan_16")
    rest = sorted(s["plan_16"][len(s["first_six"]):], key=lambda k: (by[k]["params_B"], k))
    return [by[k] for k in s["first_six"] + rest]


# ------------------------------------------------------------------ filing
def plan_hash(plan_path=None):
    fp = plan_path or DEFAULT_PLAN
    if not os.path.isfile(fp): raise FilingError(f"plan file {fp!r} does not exist: the filed plan cannot be compared with plan_sha256")
    return hashlib.sha256(open(fp, "rb").read()).hexdigest()

def check_filing(path, plan_path=None, stim_dir=None):
    """The real run needs the record of the OSF filing. Also refused when any frozen file other than the documented summary script differs from FROZEN.sha256 (that one is reported as information). Returns the record; raises FilingError. plan, code and stimulus hashes must equal those of the files about to run (lists compared in both directions)."""
    if not path or not os.path.isfile(path): raise FilingError(f"OSF filing record {path!r} does not exist: a real run is refused until the plan is filed and the project owner has created it")
    try: r = json.load(open(path))
    except Exception as e: raise FilingError(f"OSF filing record unreadable: {e}")
    bad = []
    if not str(r.get("osf_url", "")).startswith("https://osf.io/"): bad.append("osf_url")
    if not re.fullmatch(r"[0-9a-f]{64}", str(r.get("plan_sha256", ""))): bad.append("plan_sha256")
    try:
        import datetime; datetime.datetime.fromisoformat(str(r.get("filed_utc", "")).replace("Z", "+00:00"))
    except Exception: bad.append("filed_utc")
    for k in ("code_sha256", "stimulus_sha256"):
        if not isinstance(r.get(k), dict) or not r.get(k): bad.append(k)
    if bad: raise FilingError(f"OSF filing record is missing or has malformed fields: {bad}")
    if r["plan_sha256"] != plan_hash(plan_path): raise FilingError("plan_sha256 of the filing record differs from the hash of the plan file")
    for k, cur in (("code_sha256", BC.code_hashes()), ("stimulus_sha256", BC.stimulus_hashes(stim_dir))):
        what = "code" if k == "code_sha256" else "stimuli"
        if set(r[k]) != set(cur): raise FilingError(f"filed {what} list differs from the {what} in use: {sorted(set(r[k]) ^ set(cur))}")
        diff = [f for f, h in r[k].items() if cur.get(f) != h]
        if diff: raise FilingError(f"the {what} differ from the filed {what}: {diff}")
    mp = BC.manifest_problems(stim_dir)
    if mp: raise FilingError(f"the stimuli differ from their own manifest: {mp}")
    fz = BC.frozen_report()
    if fz["problems"]: raise FilingError(f"files frozen by hash (sims_v2/FROZEN.sha256) differ from the freeze: {fz['problems']}")
    return r


# ------------------------------------------------------------------ interim look, cost
def interim_look(labels, settings=None):
    """labels: dict key -> label for the first six models (fixed order) that HAVE a label; excluded, not-run and technically failed models are not in it.
    Stops the study when at most one of them is not 'Unusable' (plan section 10)."""
    s = settings or SETTINGS; informative = [k for k, v in labels.items() if v not in s["not_diagnostic_labels"]]
    return dict(n_models=len(labels), informative=informative, stop=len(informative) < s["interim_min_not_unusable"])

def remaining_hours(): return SETTINGS["cost_ceiling_gpu_hours"] - spent_hours()

def spent_hours():
    """Logged forward-pass time (hours) of every study folder (progress.json). Reads times only, never a label."""
    tot = 0.0
    if not os.path.isdir(BIS_ROOT): return tot
    for d in sorted(os.listdir(BIS_ROOT)):
        fp = os.path.join(BIS_ROOT, d, "progress.json")
        if os.path.isfile(fp):
            try: tot += float(json.load(open(fp)).get("forward_secs", 0.0)) / 3600.0
            except Exception: pass
    return tot


# ------------------------------------------------------------------ records
def _jload(name, default):
    fp = os.path.join(BIS_ROOT, name); return json.load(open(fp)) if os.path.exists(fp) else default

def _jsave(name, obj):
    os.makedirs(BIS_ROOT, exist_ok=True); fp = os.path.join(BIS_ROOT, name); tmp = fp + ".tmp"; json.dump(obj, open(tmp, "w"), indent=1); os.replace(tmp, fp)

def generation(m): return int(_jload("reruns.json", {}).get(m["key"], {}).get("generation", 0))

def paths(m):
    """(safe name, weights dir, output dir). A rerun from scratch has its own numbered folder."""
    safe = m["key"].replace(":", "_").replace("@", "_at_"); g = generation(m)
    if g: safe += f"__rerun{g}"
    wdir = os.path.join(STAGING, "weights", m["repo"].replace("/", "__") + (f"__{m['revision']}" if m.get("revision") else ""))
    return safe, wdir, os.path.join(BIS_ROOT, safe)

def manifest_path(m): return os.path.join(os.path.dirname(paths(m)[2]), paths(m)[0] + "_MANIFEST.sha256")

def manifest_problems(m):
    mp, out = manifest_path(m), paths(m)[2]
    if not os.path.exists(mp): return ["manifest missing"]
    ent = SO.SM.read(mp); P = [] if "done.json" in ent else ["done.json not in the manifest"]
    for rel, h in ent.items():
        f = os.path.join(out, rel)
        if not os.path.isfile(f): P.append(f"missing {rel}")
        elif SO.SM.sha256_file(f) != h: P.append(f"changed {rel}")
    return P

def ensure_manifest(m, pin, files):
    mp = manifest_path(m); out = paths(m)[2]
    if os.path.exists(mp):
        P = manifest_problems(m)
        if P: raise SO.GuardError(f"existing manifest {mp} does not verify ({P[:3]}); nothing overwritten")
        return
    extra = [f"model {m['key']} repo {m['repo']} revision {pin['sha'] if pin else 'none'}"] + [f"weight {p_} sha256 {v['lfs']}" for p_, v in sorted((files or {}).items()) if v.get("lfs")] + \
            [f"code {f} sha256 {h}" for f, h in sorted(BC.code_hashes().items())] + [f"stimulus {f} sha256 {h}" for f, h in sorted(BC.stimulus_hashes().items())]
    os.makedirs(os.path.dirname(mp), exist_ok=True); SO.SM.write(out, mp, extra); os.chmod(mp, 0o444)

def analysis_ok(m):
    out = paths(m)[2]
    try:
        r = json.load(open(os.path.join(out, "analysis.json"))); d = json.load(open(os.path.join(out, "done.json")))
        return bool(r.get("label")) and r.get("run_meta", {}).get("logits_sha256") == d["logits_sha256"]
    except Exception: return False

def read_label(m):
    fp = os.path.join(paths(m)[2], "analysis.json"); return json.load(open(fp))["label"] if os.path.exists(fp) else None

def excluded_models(): return _jload("excluded_models.json", {})
def not_run_models(): return _jload("not_run_cost.json", {})
def started(m): return os.path.isfile(os.path.join(paths(m)[2], "progress.json")) or os.path.isfile(os.path.join(paths(m)[2], "run_config.json"))

def model_state(m):
    """Read-only. 'excluded' | 'not_run_cost' | 'complete' (run, manifest and analysis verified) | 'analysis_only' | 'todo' | ('corrupt', message)."""
    if m["key"] in excluded_models(): return "excluded"
    if m["key"] in not_run_models(): return "not_run_cost"
    out = paths(m)[2]
    if os.path.exists(os.path.join(out, "done.json")):
        import bis_run as RUN
        msg = RUN.verify_done(out)
        if msg: return ("corrupt", msg)
        mp = manifest_path(m)
        if os.path.exists(mp) and manifest_problems(m): return ("corrupt", f"manifest does not verify: {manifest_problems(m)[:3]}")
        return "complete" if (os.path.exists(mp) and analysis_ok(m)) else "analysis_only"
    return "todo"

INTERIM = "interim_look.json"
def interim_state(all_ms):
    """The first six models in the fixed order that HAVE a label (excluded and not-run models are skipped). -> None while a model before the sixth label is unresolved; else the record (written once)."""
    fp = os.path.join(BIS_ROOT, INTERIM)
    if os.path.exists(fp): return json.load(open(fp))
    labels = {}; n = SETTINGS["interim_n_models"]
    for m in all_ms:
        st = model_state(m)
        if st in ("excluded", "not_run_cost"): continue
        if st != "complete": return None
        labels[m["key"]] = read_label(m)
        if len(labels) == n: break
    if len(labels) < n: return None
    il = interim_look(labels); il["labels"] = labels; _jsave(INTERIM, il); return il

def can_start(m, all_ms):
    """-> (allowed, exit code if refused). A model may start when the interim look is recorded and not a stop, or while every model before it is resolved and fewer than six labels exist."""
    il = interim_state(all_ms)
    if il is not None: return (not il["stop"]), (3 if il["stop"] else 0)
    n = 0
    for x in all_ms:
        if x["key"] == m["key"]: return n < SETTINGS["interim_n_models"], 2
        st = model_state(x)
        if st == "complete": n += 1
        elif st not in ("excluded", "not_run_cost"): return False, 2
    return True, 0

def log_jsonl(rec):
    os.makedirs(BIS_ROOT, exist_ok=True); open(os.path.join(BIS_ROOT, "bis_log.jsonl"), "a").write(json.dumps(dict(rec, t=time.strftime("%Y-%m-%dT%H:%M:%S%z"))) + "\n")

def record_exclusion(key, reason): ex = excluded_models(); ex[key] = reason; _jsave("excluded_models.json", ex)
def record_not_run(key, reason): nr = not_run_models(); nr[key] = reason; _jsave("not_run_cost.json", nr)

def record_failure(key, reason):
    """Failures of selfcheck or tokenizer preflight, kept on disk so that a restart cannot give a model more than one retry. Returns the number of failures so far."""
    f = _jload("failures.json", {}); f.setdefault(key, []).append(dict(t=time.strftime("%Y-%m-%dT%H:%M:%S%z"), reason=reason)); _jsave("failures.json", f); return len(f[key])

def _entry(rr, key): return rr.setdefault(key, dict(generation=0, pending=False, events=[]))

def record_technical(m, message):
    """A technical failure pauses the study; it is never an exclusion. The next start runs the model FROM SCRATCH in a new numbered folder; the failed folder and its logged time are kept."""
    out = paths(m)[2]; rr = _jload("reruns.json", {}); e = _entry(rr, m["key"])
    e["events"].append(dict(kind="technical", t=time.strftime("%Y-%m-%dT%H:%M:%S%z"), message=message, folder=out, generation=e["generation"])); e["generation"] += 1; _jsave("reruns.json", rr)
    t = _jload("technical_failures.json", []); t.append(dict(t=time.strftime("%Y-%m-%dT%H:%M:%S%z"), key=m["key"], message=message, folder=out, next_folder=paths(m)[2],
                                                           note="not an exclusion; not counted in the interim look; the next start runs from scratch in next_folder")); _jsave("technical_failures.json", t)

def record_inconsistent(m, message):
    """True if the model is excluded (second inconsistent-run event), False if the study pauses (first event; one rerun from scratch then needs --rerun)."""
    rr = _jload("reruns.json", {}); e = _entry(rr, m["key"])
    e["events"].append(dict(kind="inconsistent", t=time.strftime("%Y-%m-%dT%H:%M:%S%z"), message=message, folder=paths(m)[2], generation=e["generation"])); e["pending"] = True; _jsave("reruns.json", rr)
    if sum(x["kind"] == "inconsistent" for x in e["events"]) >= 2:
        e["pending"] = False; _jsave("reruns.json", rr); record_exclusion(m["key"], f"inconsistent resume or unverifiable run a second time (last folder {paths(m)[2]}): {message}"); return True
    return False

def pending_pause(m): e = _jload("reruns.json", {}).get(m["key"]); return bool(e) and bool(e.get("pending"))

def start_rerun(key):
    rr = _jload("reruns.json", {}); e = rr.get(key)
    if not e or not e.get("pending"): return f"{key}: a rerun is allowed only once, after an inconsistent-run pause"
    e["generation"] += 1; e["pending"] = False; e["rerun_started"] = time.strftime("%Y-%m-%dT%H:%M:%S%z"); _jsave("reruns.json", rr); return None

def drop_weights(m):
    wd = paths(m)[1]
    if os.path.isdir(wd): SO.safe_rmtree_weights(wd, nas=STAGING)

def with_retry(m, do, log):
    """A failure of selfcheck or tokenizer preflight (SO.ExcludeModel) is retried ONCE (the weights are deleted first); a second failure, counting those of earlier sessions, raises ExcludeModel."""
    while True:
        try: return do()
        except SO.ExcludeModel as e:
            n = record_failure(m["key"], str(e)); drop_weights(m)
            if n >= 2: raise SO.ExcludeModel(f"failed twice (selfcheck or tokenizer preflight): {e}") from None
            log(f"[{m['key']}] FAILED ({e}); retrying once")


# ------------------------------------------------------------------ memory: precondition and monitored child
def expected_peak_gb(m, settings=None):
    s = settings or SETTINGS; return float(m["params_B"]) * s["bytes_per_param"] + s["peak_overhead_gb"]

def required_free_gb(m, settings=None):
    """Free memory needed before the model starts: its own cap plus 50 GB, for every model (plan section 10). Read from `start_free_gb` of the settings file; a model not listed there gets cap + start_free_extra_gb."""
    s = settings or SETTINGS; key = m["key"]
    return float(s["start_free_gb"][key]) if key in s.get("start_free_gb", {}) else BC.own_memory_cap_gb(key, s) + float(s["start_free_extra_gb"])

def free_memory_gb(runner=None):
    """Free memory in GB of this machine from `memory_pressure` (free percentage) and `sysctl hw.memsize` (read-only commands)."""
    runner = runner or SO.run_ro
    pct = SO.parse_memory_free_pct(runner(["memory_pressure"])); total = int(runner(["sysctl", "-n", "hw.memsize"]).strip())
    return pct / 100.0 * total / 2**30

def check_memory_precondition(m, free_fn=None, settings=None):
    need = required_free_gb(m, settings); free = (free_fn or free_memory_gb)()
    if free < need: raise SO.GuardError(f"memory precondition: {m['key']} needs {need:.0f} GB free before it starts, {free:.0f} GB are free")
    return free, need

def footprint_gb(pid, runner=subprocess.run):
    """Physical footprint (includes GPU buffers) of OUR child, or None."""
    try: o = runner(["/usr/bin/footprint", str(pid)], capture_output=True, text=True, timeout=30).stdout
    except Exception: return None
    mt = re.search(r"phys_footprint:\s*([\d.]+)\s*(KB|MB|GB|TB)", o) or re.search(r"Footprint:\s*([\d.]+)\s*(KB|MB|GB|TB)", o)
    return float(mt.group(1)) * {"KB": 1 / 2**20, "MB": 1 / 2**10, "GB": 1, "TB": 2**10}[mt.group(2)] if mt else None

def monitored_child(cmd, guards, cap_gb, footprint=footprint_gb, poll=None, guard_every=None, sleep=time.sleep, popen=subprocess.Popen, now=time.time, settings=None):
    """Runs the child (our own Popen handle only). Every `poll` s its footprint is read (above cap + outside margin, or unreadable `child_memory_unreadable_limit` times in a row: the child is stopped, OwnMemoryStop);
    every `guard_every` s the guards are evaluated (any exception, including a timeout of the guard commands, fails closed: the child is stopped, GuardError). -> the child's exit code."""
    s = settings or SETTINGS; poll = s["child_poll_s"] if poll is None else poll; guard_every = s["child_guard_every_s"] if guard_every is None else guard_every
    limit = cap_gb + float(s.get("outside_cap_extra_gb", 10)); p = popen(cmd, env=SO.run_env()); top = 0.0; miss = 0; t_g = now()
    def stop():
        if p.poll() is None:
            p.terminate()
            try: p.wait(timeout=120)
            except subprocess.TimeoutExpired: p.kill(); p.wait()
    try:
        while p.poll() is None:
            g = footprint(p.pid); miss = 0 if g is not None else miss + 1; top = max(top, g or 0.0)
            if top > limit or miss >= s["child_memory_unreadable_limit"]:
                stop(); raise OwnMemoryStop(f"outside memory check: footprint {top:.1f} GB (limit {limit:.0f} GB), unreadable {miss} times in a row; our child was stopped")
            if now() - t_g >= guard_every:
                t_g = now()
                try: guards(scratch_path=os.path.expanduser("~"))
                except Exception as e: stop(); raise SO.GuardError(f"child stopped by guard after {now() - t_g:.0f} s: {e!r}")
            sleep(poll)
    finally: stop()
    return p.returncode

def run_child(cmd, guards, log, key, cap_gb, child=None):
    """child(cmd, guards, cap_gb) -> exit code. Mapping of the exit codes of bis_run.py: 0 ok; 4 selfcheck and 5 preflight -> ExcludeModel (one retry by the caller); 2 -> InconsistentRun (pause, never an exclusion);
    7 -> NotRunCost; 8 -> GuardError (resumable); 10 -> OwnMemoryStop (resumable); anything else (crash, 6 = batched != unbatched, ...) -> TechnicalFailure."""
    rc = (child or monitored_child)(cmd, guards, cap_gb)
    if rc == 0: return
    if rc == 4: raise SO.ExcludeModel("selfcheck failed on the real weights")
    if rc == 5: raise SO.ExcludeModel("tokenizer preflight failed (a numeral or a label is not one token, or the answer position is not unique)")
    if rc == 2: raise InconsistentRun(f"[{key}] bis_run exit code 2 (inconsistent resume, unverifiable finished run or stimuli differ from their manifest)")
    if rc == 7: raise NotRunCost(f"[{key}] cost budget used up")
    if rc == 8: raise SO.GuardError(f"[{key}] child stopped by guard (exit 8); resumable")
    if rc == 10: raise OwnMemoryStop(f"[{key}] own memory above the cap (exit 10); resumable")
    log(f"[{key}] run failed: exit code {rc}"); raise TechnicalFailure(f"[{key}] bis_run exit code {rc}")

def run_analysis(runner, acmd, key):
    try: return runner(acmd, check=True, env=SO.run_env())
    except subprocess.CalledProcessError as e: raise TechnicalFailure(f"[{key}] the analysis step failed (exit code {e.returncode}); the logits are intact") from None


# ------------------------------------------------------------------ commands
def run_cmd(m, wdir, out, budget_hours=None):
    return ([SO.PY, "-I", "-B", os.path.join(HERE, "bis_run.py"), "--model", wdir, "--model-key", m["key"], "--set", stimulus_set(m), "--start-token", expected_start_token(m), "--out", out]
            + ([] if budget_hours is None else ["--budget-hours", f"{max(budget_hours, 0.0):.4f}"]))

def analyze_cmd(m, out):
    return [SO.PY, "-I", "-B", os.path.join(HERE, "bis_analyze.py"), "--run-dir", out, "--out", os.path.join(out, "analysis.json"), "--model-key", m["key"]]

def guards_fn(guards=None):
    g = guards or SO.check_guards
    return lambda **k: g(nas=STAGING, **k) if guards is None else g(**k)

def check_one_model_on_disk(staging, wdir):
    wd = os.path.join(staging, "weights")
    if os.path.isdir(wd):
        other = [d for d in os.listdir(wd) if os.path.join(wd, d) != wdir]
        if other: raise SO.GuardError(f"other model directories on disk ({other}): one model at a time")

def delete_weights_checked(m):
    """Weights are deleted only after the outputs are hashed (manifest verifies) and analysed (analysis.json belongs to these logits)."""
    if manifest_problems(m) or not analysis_ok(m): raise SO.GuardError(f"refusing to delete the weights of {m['key']}: outputs are not hashed and analysed ({manifest_problems(m)[:2]}, analysis ok: {analysis_ok(m)})")
    SO.safe_rmtree_weights(paths(m)[1], nas=STAGING)


def process_model(m, pins, dry, log, guards=None, runner=None, budget=True, free_fn=None, child=None):
    guards = guards_fn(guards); runner = runner or subprocess.run
    key = m["key"]; safe, wdir, out = paths(m); pin = pins.get(SO.pin_key(m["repo"], m.get("revision") or m.get("rev") or "main")); steps = []; cap = BC.own_memory_cap_gb(key)
    def step(name, cmd=None, fn=None):
        steps.append(name); log(f"[{key}] {name}" + ("" if cmd is None else "\n    " + " ".join(SO.shlex.quote(c) for c in cmd)))
        if not dry and fn: return fn()
    if pin is None and not dry: raise SO.GuardError(f"no pin for {m['repo']}@{m.get('revision') or m.get('rev')}: run the sweep's --resolve-pins first")
    if pin and m.get("rev") and pin["sha"] != m["rev"]: raise SO.GuardError(f"pin {pin['sha']} != registered revision {m['rev']} for {key}")
    files = SO.select_files(pin, False) if pin else None
    def gate():
        g = SO.check_real_gate(m, pins=pins)
        if g: log(f"[{key}] real-weights gate {g['arch']}: PASS, result sha256 {g['sha256']}")
    step("real-weights reference gate of the architecture (result file present and PASS, as in the sweep)", fn=gate)
    step("guards (disk >= 40 GB, memory free >= 20%, no priority job from the configured pattern, staging folder present)", fn=lambda: guards(scratch_path=os.path.expanduser("~")))
    step(f"memory precondition: at least {required_free_gb(m):.0f} GB free (own cap {cap:.0f} GB + 50 GB; expected peak {expected_peak_gb(m):.1f} GB)", fn=lambda: log(f"[{key}] free {check_memory_precondition(m, free_fn)[0]:.0f} GB"))
    step("only this model on disk (no other directory under staging/weights)", fn=lambda: check_one_model_on_disk(STAGING, wdir))
    if m.get("hf_mirror"):
        off = pins.get(SO.pin_key(m["official"], m.get("official_rev"))) if not dry else None
        step(f"mirror vs official: LFS sha256 of every weight file against {m['official']}@{(m.get('official_rev') or '')[:10]}",
             fn=lambda: (lambda P: (_ for _ in ()).throw(SO.GuardError("mirror differs from the official repository: " + "; ".join(P))) if P else None)(SO.mirror_check(pin, off, files, weights_only=bool(m.get("special")))))
    step(f"mkdir {wdir}", fn=lambda: os.makedirs(wdir, exist_ok=True))
    for i, c in enumerate(SO.download_cmds(pin, wdir, files) if files else [SO.env_prefix() + ["curl", "...", f"(per pinned file of {m['repo']}; no token)"]]):
        step(f"download {i + 1}", c, fn=lambda c=c: runner(c, check=True, env=SO.hub_env()))
    step("verify sha256 (LFS) / git blob id against the pin (a failure is retried once, then the model is excluded)", fn=lambda: (lambda P: (_ for _ in ()).throw(SO.ExcludeModel("weight hash verification failed: " + "; ".join(P))) if P else None)(SO.verify_files(wdir, files)))
    if m.get("special") == "llama32_3b_mirror": step("assemble the Llama-3.2-3B mirror (tokenizer files of the pinned 3.2-1B, config reconstructed; blob ids checked)", fn=lambda: SO.assemble_llama32_3b(wdir, pins))
    step("sanitise config.json (auto_map only)", fn=lambda: SO.sanitize_config(wdir))
    step("guards again immediately before the run", fn=lambda: guards(scratch_path=os.path.expanduser("~")))
    cmd = run_cmd(m, wdir, out, remaining_hours() if (budget and not dry) else (SETTINGS["cost_ceiling_gpu_hours"] if budget else None))
    step(f"bis_run: selfcheck, preflight of every prompt, all passes of the {stimulus_set(m)} set (monitored: guards every {SETTINGS['child_guard_every_s']} s, footprint of our child against {cap:.0f} GB + margin; exit 4/5 = failure, retried once then excluded; "
         "2 pauses; 7 = not run (cost); 8 and 10 resumable pauses; other failures pause as technical)", cmd, fn=lambda: run_child(cmd, guards, log, key, cap, child))
    step(f"hash the outputs -> {manifest_path(m)} (read-only; BEFORE any analysis)", fn=lambda: ensure_manifest(m, pin, files))
    acmd = analyze_cmd(m, out)
    step("bis_analyze: Y, the frozen rule, gates with reasons, per-ratio table (no weights needed)", acmd, fn=lambda: run_analysis(runner, acmd, key))
    step(f"delete weights {wdir} (only inside the staging weights folder, only after the outputs are hashed and analysed)", fn=lambda: delete_weights_checked(m))
    return steps

def finish_model(m, pins, dry, log, runner=None):
    """A model whose run is finished and verified but whose manifest or analysis is missing: no download, no recomputation of the logits."""
    runner = runner or subprocess.run; key = m["key"]; safe, wdir, out = paths(m); pin = pins.get(SO.pin_key(m["repo"], m.get("revision") or m.get("rev") or "main")); steps = []
    files = SO.select_files(pin, False) if pin else None
    def step(name, cmd=None, fn=None):
        steps.append(name); log(f"[{key}] {name}" + ("" if cmd is None else "\n    " + " ".join(SO.shlex.quote(c) for c in cmd)))
        if not dry and fn: return fn()
    step(f"hash the outputs -> {manifest_path(m)} (only if missing; an existing manifest must verify)", fn=lambda: ensure_manifest(m, pin, files))
    if dry or not analysis_ok(m):
        acmd = analyze_cmd(m, out); step("bis_analyze (analysis missing or not matching the logits)", acmd, fn=lambda: run_analysis(runner, acmd, key))
    if dry or os.path.isdir(wdir): step(f"delete weights {wdir} if still on disk", fn=lambda: delete_weights_checked(m) if os.path.isdir(wdir) else None)
    return steps


def main(argv=None, process=None):
    process = process or process_model
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0]); ap.add_argument("--registry", default=os.path.join(BC.SWEEP, "sweep_models.json")); ap.add_argument("--pins", default=os.path.join(BC.SWEEP, "pins.json"))
    ap.add_argument("--run", action="store_true", help="real run; needs --osf-filing"); ap.add_argument("--dry-run", action="store_true", help="the default; accepted for clarity")
    ap.add_argument("--print-hashes", action="store_true", help="print the code_sha256 and stimulus_sha256 blocks for the filing record and exit")
    ap.add_argument("--osf-filing", default=None); ap.add_argument("--plan", default=None, help="the plan file whose hash the filing record must carry (default: " + os.path.basename(DEFAULT_PLAN) + ")")
    ap.add_argument("--only", nargs="*"); ap.add_argument("--max-models", type=int); ap.add_argument("--rerun", metavar="KEY", help="after ONE inconsistent-run pause: rerun this model once from scratch into a new folder")
    a = ap.parse_args(argv); log = lambda s: print(s, flush=True)
    if a.print_hashes: print(json.dumps(dict(code_sha256=BC.code_hashes(), stimulus_sha256=BC.stimulus_hashes()), indent=1)); return 0
    if a.run and a.dry_run: raise SystemExit("--run and --dry-run are exclusive")
    dry = not a.run
    reg = json.load(open(a.registry)); ms = model_order(reg); pins = json.load(open(a.pins)) if os.path.exists(a.pins) else {}
    if not dry:
        try: rec = check_filing(a.osf_filing, a.plan)
        except FilingError as e: log(f"REFUSED: {e}"); return 2
        log(f"OSF filing record accepted: {rec['osf_url']} filed {rec['filed_utc']}")
    all_ms = model_order(reg)
    if a.only: ms = [m for m in ms if m["key"] in a.only]
    ms = ms[: a.max_models]
    log("DRY RUN (default): nothing is downloaded, written or executed" if dry else "REAL RUN")
    st = BP.load(); n_c, n_e = st.n_passes("common"), st.n_passes("extended"); fz = BC.frozen_report()
    log("frozen files: " + ("all match the freeze" if not fz["problems"] and not fz["info"] else f"PROBLEMS {fz['problems']}" if fz["problems"] else "match, except (information only): " + "; ".join(fz["info"])) + (" -- a real run is REFUSED while there are problems" if fz["problems"] else ""))
    if dry:
        r = SO.check_guards(report_only=True, nas=STAGING) if shutil.which("memory_pressure") else {"note": "guards not evaluable on this host (no memory_pressure)"}; log("guards (report only): " + json.dumps(r))
    log(f"expected passes per model: common set (Pythia) {n_c:,}, extended set (all others) {n_e:,}; the run refuses nothing on counts, the counts come from the stimulus files")
    log(f"GPU time: about {SETTINGS['gpu_hours_estimate']:g} GPU-hours estimated (plan section 10); ceiling {SETTINGS['cost_ceiling_gpu_hours']:g} hours of logged forward time in total; models not reached are recorded as 'not run (cost)' (times only, never a label)")
    log(f"staging {STAGING}; outputs {BIS_ROOT}; python {SO.PY}; order: " + ", ".join(m["key"] for m in ms))
    log("own-memory caps (GB): " + ", ".join(f"{m['key']} {BC.own_memory_cap_gb(m['key']):g}/start-free {required_free_gb(m):.0f}" for m in ms))
    if dry:
        for i, m in enumerate(ms, 1):
            s = model_state(m); log(f"=== model {i}/{len(ms)}: {m['key']}  (set {stimulus_set(m)}; state on disk: {s if isinstance(s, str) else s[0]})")
            if s in ("excluded", "complete", "not_run_cost"): log(f"[{m['key']}] SKIP: {s}; no download, no recomputation")
            elif s == "analysis_only": finish_model(m, pins, True, log)
            else: process(m, pins, True, log)
        log(f"=== INTERIM LOOK (the first {SETTINGS['interim_n_models']} models in the fixed order that have a label; excluded and not-run models are skipped; recorded once in {INTERIM}): no model starts while a model before the sixth label is unresolved; "
            f"a recorded stop makes every later run refuse; stop and report 'not diagnostic' if fewer than {SETTINGS['interim_min_not_unusable']} of the six are not 'Unusable'")
        log(f"DRY RUN: {len(ms)} models, nothing downloaded, nothing written"); return 0
    with SO.Lock(os.path.join(BIS_ROOT, "bis.lock")):
        il = interim_state(all_ms)
        if il and il["stop"]: log("REFUSED: the interim look recorded a stop (not diagnostic); no further run"); return 3
        if a.rerun:
            err = start_rerun(a.rerun)
            if err: log(f"REFUSED: {err}"); return 2
            log(f"RERUN of {a.rerun} from scratch into a new folder; the first folder is kept")
        for i, m in enumerate(ms, 1):
            t = time.time(); st_ = model_state(m)
            if st_ in ("excluded", "not_run_cost"): log(f"[{m['key']}] SKIP: {st_}"); continue
            if pending_pause(m): log(f"PAUSED: {m['key']} has an unresolved inconsistent-run event (folder kept). Inspect it, then `--rerun {m['key']}` (allowed once)."); return 2
            try:
                if not isinstance(st_, str): raise InconsistentRun(f"finished run does not verify: {st_[1]}")
                if st_ != "complete":
                    ok, code = can_start(m, all_ms)
                    if not ok: log(f"REFUSED: {m['key']} may not start (an earlier model is unresolved, or the interim look recorded a stop)"); return code
                if st_ == "complete": log(f"[{m['key']}] SKIP: finished and verified; no download, no recomputation"); continue
                if st_ == "todo" and not started(m) and remaining_hours() <= 0: raise NotRunCost("cost ceiling reached")
                if st_ == "analysis_only": with_retry(m, lambda: finish_model(m, pins, False, log), log)
                else: with_retry(m, lambda: process(m, pins, False, log), log)
            except SO.ExcludeModel as e:
                log(f"EXCLUDED {m['key']}: {e}"); log_jsonl(dict(key=m["key"], excluded=str(e))); record_exclusion(m["key"], str(e)); drop_weights(m)
            except NotRunCost as e:
                fp = os.path.join(paths(m)[2], "not_run_cost.json"); why = json.load(open(fp)) if os.path.exists(fp) else {}
                record_not_run(m["key"], {**why, "reason": why.get("reason") or str(e), "detail": str(e)}); log(f"[{m['key']}] NOT RUN (cost): {e} {why}"); log_jsonl(dict(key=m["key"], not_run_cost=str(e))); drop_weights(m)
            except TechnicalFailure as e:
                record_technical(m, str(e)); log_jsonl(dict(key=m["key"], technical=str(e)))
                log(f"PAUSED (technical failure): {e}\nNot an exclusion and not counted in the interim look; the record is in technical_failures.json. Fix the cause (a code change needs a dated amendment) and rerun the same command: the model then runs FROM SCRATCH in a new folder; the failed folder is kept."); return EXIT_PAUSE_TECHNICAL
            except InconsistentRun as e:
                if record_inconsistent(m, str(e)): log(f"EXCLUDED {m['key']}: second inconsistent-run event: {e}"); drop_weights(m)
                else: log(f"PAUSED: {e}\nThe folder is kept. After inspection `--rerun {m['key']}` runs the model once from scratch into a new folder; a second such event excludes it."); return 2
            except OwnMemoryStop as e:
                log_jsonl(dict(key=m["key"], memory_stop=str(e))); log(f"PAUSED (own-memory stop): {e}\nResumable: the same command continues from the chunks on disk."); return EXIT_PAUSE_MEMORY
            except SO.GuardError as e:
                log(f"STOP at {m['key']}: {e}"); log_jsonl(dict(key=m["key"], stopped=str(e))); return 2
            except Exception as e:
                log_jsonl(dict(key=m["key"], error=repr(e))); raise
            else:
                log_jsonl(dict(key=m["key"], ok=True, secs=round(time.time() - t)))
            il = interim_state(all_ms)
            if il is not None and il["stop"]:
                log(f"INTERIM LOOK: {il}"); log("STOP: fewer than two of the first six labelled models are not 'Unusable'; the study stops and is reported as not diagnostic"); return 3
            if il is not None and not os.path.exists(os.path.join(BIS_ROOT, "interim_logged")): log(f"INTERIM LOOK: {il}"); open(os.path.join(BIS_ROOT, "interim_logged"), "w").write("1")
    return 0

if __name__ == "__main__": sys.exit(main())
