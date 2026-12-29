#!/usr/bin/env python
"""One model, all passes of the bisection experiment (plan section 3 and 10). Run with `python -I -B bis_run.py ...` (-I: this file puts its own folder on sys.path).
Per pass the full text (context + ' ' + label) is tokenised and the forward pass runs on all tokens but the last, float32, no prefix cache. Before any forward pass EVERY prompt is checked
(preflight): every numeral is one token, each of the two labels is exactly one final token, both labels share the same context ids, the label token ids are the same in every pass of a label set.
Stored per pass (logits.npy, a structured array in pass-index order, see bis_prompts.py): l0, l1 = float32 logits of the first and second label of the frame's label set (with a leading space),
vmax = float32 maximum logit over the whole vocabulary, vid = its token id. Passes are sorted by length and batched; chunks of sorted passes are written atomically; a killed job resumes from the chunks
and gives a byte-identical logits.npy. Guards (priority process, free memory, free disk) are evaluated at least every `guard_every_s` seconds between batches; the model's own memory is compared with its cap
from bis_settings.json between batches. After the last chunk a few passes are rerun unbatched and must agree with the batched ones to 1e-3 (a first check on the first chunk stops a wrong run early).

Exit codes (preflight 5 also covers a start token that differs from --start-token): 0 done, 2 usage / inconsistent resume / stimuli differ from their manifest, 4 selfcheck failed, 5 preflight failed, 6 batched != unbatched logits, 7 not run (cost: --budget-hours used up),
8 stopped by a guard (resumable), 10 own memory above the cap (resumable).
Options: --model DIR (tokenizer.json, and the weights for the MLX backend) --model-key K --set common|extended --out DIR --limit N (first N passes; development) --fake (hash-noise backend, tokenizer only)
--preflight-only (tokenizer only: writes preflight.json)."""
import argparse, glob, hashlib, json, os, sys, time, zlib
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
import bis_common as BC, bis_prompts as BP

EXIT_USAGE, EXIT_SELFCHECK, EXIT_PREFLIGHT, EXIT_BATCH, EXIT_COST, EXIT_GUARD, EXIT_MEMORY = 2, 4, 5, 6, 7, 8, 10
DTYPE = np.dtype([("l0", "<f4"), ("l1", "<f4"), ("vmax", "<f4"), ("vid", "<i4"), ("psum", "<f4")])
PreflightError = BC.PreflightError

# ------------------------------------------------------------------ backends: last(batch_ids, col_ids) -> (cols (B,2) float32, max (B,) float32, argmax (B,) int, psum (B,) float32)
# psum = probability mass of the two labels = exp(logsumexp(the two logits) - logsumexp(logits over the whole vocabulary)); recorded and displayed, it enters no label.
class FakeBackend:
    """Deterministic hash-noise 'model' (row independent). Real tokenizer."""
    model_type = "fake"
    def __init__(self, model_dir, delay=0.0): self.tok = BC.CanonTok.from_file(os.path.join(model_dir, "tokenizer.json")); self.delay = delay; self.n_forward = 0
    def selfcheck(self): return 0.0
    def provenance(self): return dict(backend="fake")
    def last(self, batch_ids, col_ids):
        if self.delay: time.sleep(self.delay)
        self.n_forward += len(batch_ids); cols, mx, am, ps = [], [], [], []
        for ids in batch_ids:
            h = zlib.crc32(np.asarray(ids, np.int32).tobytes()); v = [((zlib.crc32(f"{h}:{j}".encode()) % 4000) - 2000) / 100.0 for j in range(3)]
            a, b = v[0], v[1]; top = max(a, b) + abs(v[2]) / 10.0; cols.append([a, b]); mx.append(top); am.append(col_ids[0] if a >= b else col_ids[1])
            lse = np.logaddexp(np.logaddexp(a, b), top); ps.append(float(np.exp(np.logaddexp(a, b) - lse)))              # the vocabulary's log-sum-exp includes at least the two labels and the maximum
        return np.array(cols, np.float32), np.array(mx, np.float32), np.array(am, np.int64), np.array(ps, np.float32)

def make_mlx_backend(model_dir, device="gpu", cache_gb=2.0, cap_gb=60.0):
    """float32 MLX backend of the sweep's extractor. The cache limit and the memory limit are set BEFORE any weight is loaded (MLX keeps freed buffers otherwise)."""
    sys.path.insert(0, BC.SWEEP); sys.path.insert(0, os.path.join(BC.SWEEP, "..", "study1"))
    import mlx.core as mx
    mx.set_cache_limit(int(cache_gb * 2**30)); mx.set_memory_limit(int(cap_gb * 2**30))
    if device == "cpu": mx.set_default_device(mx.cpu)
    import extract_sweep as XS
    class BisMLX(XS.SweepMLXBackend):
        def __init__(self, p):
            super().__init__(p, dtype="float32"); self.tok = BC.CanonTok(self._canon)
        def last(self, batch_ids, col_ids):
            mx_ = self.mx; _, h = self._run(batch_ids, set()); lens = np.asarray([len(x) for x in batch_ids]); B = len(lens)
            hs = h[mx_.arange(B), mx_.array(lens - 1)]; lg = self._logits(hs[:, None, :])[:, 0, :]
            lg = lg.astype(mx_.float32); cols = mx_.take(lg, mx_.array(np.asarray(col_ids, np.int32)), axis=1); top = mx_.max(lg, axis=1); am = mx_.argmax(lg, axis=1)
            lse = mx_.logsumexp(lg, axis=1); ps = mx_.exp(mx_.logsumexp(cols, axis=1) - lse)                    # log-sum-exp over the WHOLE vocabulary, float32
            mx_.eval(cols, top, am, ps); return np.array(cols), np.array(top), np.array(am).astype(np.int64), np.array(ps)
        def own_memory_gb(self): return (self.mx.get_active_memory() + self.mx.get_cache_memory()) / 2**30
        def peak_memory_gb(self): return self.mx.get_peak_memory() / 2**30
        def clear(self): self.mx.clear_cache()
        def provenance(self, hash_weights=False): return super().provenance(hash_weights)
    return BisMLX(model_dir)

class TokenizerOnly:
    model_type = "tokenizer-only"
    def __init__(self, path): self.tok = BC.CanonTok.from_file(os.path.join(path, "tokenizer.json"))
    def provenance(self): return dict(backend="tokenizer-only")

# ------------------------------------------------------------------ preflight
def preflight(tok, st, passes, log=print, expect_start=None):
    """-> (context ids per pass (int32 arrays), label token ids {labset: [id0, id1]}, sha256 of the ids). Raises PreflightError naming the pass."""
    ctxs, labels, h = [], {}, hashlib.sha256()
    if expect_start is not None and (tok.start_token is not None) != bool(expect_start): raise PreflightError(f"the tokenizer file {'prepends' if tok.start_token is not None else 'does not prepend'} a start token; the plan expects {'one' if expect_start else 'none'} for this model")
    for i, P in enumerate(passes):
        labset = st.frames[P["frame"]][1]
        try: c, lab = BC.encode_pass(tok, st.pass_prompt(P)[0], st.label_pair(P["frame"]))
        except PreflightError as e: raise PreflightError(f"pass {i} (pair {P['pair']} probe {P['x']} frame {P['frame']} assignment {P['assign']} order {P['order']}): {e}") from None
        if labels.setdefault(labset, lab) != lab: raise PreflightError(f"pass {i}: label token ids of label set {labset} differ between passes")
        a = np.asarray(c, np.int32); ctxs.append(a); h.update(a.tobytes()); h.update(b"|")
    for k, v in labels.items(): h.update(f"{k}:{v[0]},{v[1]}".encode())
    return ctxs, {k: [int(v[0]), int(v[1])] for k, v in labels.items()}, h.hexdigest()

# ------------------------------------------------------------------ run
def default_guards():
    sys.path.insert(0, BC.SWEEP); import sweep_orchestrate as SO; return SO.check_guards

def verify_done(out):
    """-> None if the finished run in `out` verifies, else a message."""
    try: d = json.load(open(os.path.join(out, "done.json")))
    except Exception as e: return f"done.json unreadable: {e}"
    fp = os.path.join(out, "logits.npy")
    if not os.path.exists(fp) or BC.sha256_file(fp) != d.get("logits_sha256"): return "logits.npy does not verify against done.json"
    return None

def _cols(backend, ctxs, idx, col_sets):
    """Forward the passes `idx` (list of pass indices) as one batch -> structured rows."""
    out = np.zeros(len(idx), DTYPE)
    # the label ids differ between label sets, so the batch is split by label set only when needed (the forward pass is the same; only the read-out columns differ)
    groups = {}
    for k, i in enumerate(idx): groups.setdefault(col_sets[i], []).append(k)
    for cs, ks in groups.items():
        cols, top, am, ps = backend.last([ctxs[idx[k]] for k in ks], list(cs))
        for r, k in enumerate(ks): out[k] = (cols[r, 0], cols[r, 1], top[r], am[r], ps[r])
    return out

def run(a, backend=None, guards=None, log=print):
    t_start = time.time(); out = a.out; os.makedirs(os.path.join(out, "chunks"), exist_ok=True)
    settings = BC.load_settings(getattr(a, "settings", None)); st = BP.load(a.stimuli)
    cap = float(a.own_cap_gb) if getattr(a, "own_cap_gb", None) else BC.own_memory_cap_gb(a.model_key, settings)
    if os.path.exists(os.path.join(out, "done.json")):
        msg = verify_done(out)
        if msg: log(f"{out} has done.json but does not verify: {msg}"); return EXIT_USAGE
        log(f"{out} is finished: nothing to do"); return 0
    if st.manifest_problems and not getattr(a, "allow_unmanifested", False): log(f"STIMULI DO NOT MATCH THEIR MANIFEST: {st.manifest_problems}"); return EXIT_USAGE
    passes = st.pass_table(a.set)
    if a.limit: passes = passes[:a.limit]
    if guards is None and not a.fake and not a.preflight_only: guards = default_guards()
    guard = (lambda: guards(scratch_path=out)) if guards else (lambda: None)
    if not a.preflight_only:
        try: guard()
        except Exception as e: log(f"STOPPED BY GUARD before start: {e!r}"); return EXIT_GUARD
    if backend is None:
        if a.preflight_only: backend = TokenizerOnly(a.model)
        elif a.fake: backend = FakeBackend(a.model, a.fake_delay)
        else: backend = make_mlx_backend(a.model, a.device, settings["mlx_cache_limit_gb"], cap)
    tok = backend.tok
    if not a.fake and not a.preflight_only:
        try: backend.selfcheck()
        except Exception as e:
            if type(e).__name__ == "SelfcheckError": log(f"SELFCHECK FAILED: {e}"); return EXIT_SELFCHECK
            raise
    try: ctxs, labels, ids_sha = preflight(tok, st, passes, log, expect_start={"yes": True, "no": False, "any": None}[getattr(a, "start_token", "any")])
    except PreflightError as e:
        log(f"PREFLIGHT FAILED: {e}"); BC.atomic_write(os.path.join(out, "preflight_failed.json"), json.dumps(dict(error=str(e)))); return EXIT_PREFLIGHT
    N = len(passes); lens = [len(c) for c in ctxs]; order = sorted(range(N), key=lambda i: (lens[i], i)); nch = (N + a.chunk - 1) // a.chunk
    stim_hash = BC.stimulus_hashes(a.stimuli)
    pre = dict(n_passes=N, tokens_total=int(sum(lens)), tokens_max=int(max(lens)), tokens_per_pass=round(sum(lens) / N, 2), ids_sha256=ids_sha, label_ids=labels, set=a.set, start_token=(tok.decode_one(tok.start_token) if tok.start_token is not None else None), stimuli_sha256=stim_hash)
    BC.atomic_write(os.path.join(out, "preflight.json"), json.dumps(pre, indent=1, sort_keys=True))
    if a.preflight_only: log(f"preflight passed: {N} passes, {pre['tokens_total']} tokens"); return 0
    col_sets = [tuple(labels[st.frames[P["frame"]][1]]) for P in passes]
    cfg = dict(stimuli_sha256=stim_hash, ids_sha256=ids_sha, batch=a.batch, chunk=a.chunk, limit=a.limit or None, fake=bool(a.fake), model=os.path.basename(os.path.normpath(a.model)), model_key=a.model_key, set=a.set)
    cp = os.path.join(out, "run_config.json")
    if os.path.exists(cp):
        old = json.load(open(cp)); bad = [k for k in cfg if old.get(k) != cfg[k]]
        if bad: log(f"RESUME REFUSED: {out} was started with different settings ({bad})"); return EXIT_USAGE
    else: BC.atomic_write(cp, json.dumps(cfg, indent=1, sort_keys=True))
    pp = os.path.join(out, "progress.json"); prog = json.load(open(pp)) if os.path.exists(pp) else dict(forward_secs=0.0, invocations=0)
    prog["invocations"] += 1; secs0 = prog["forward_secs"]; last_guard = time.time(); budget = getattr(a, "budget_hours", None); gstep = float(settings["guard_every_s"]); tol = float(settings["batch_tol"])

    def batch_check(sel, arr_get):
        rows = []
        for i in sel:
            r = _cols(backend, ctxs, [i], col_sets)[0]; g = arr_get(i)
            d = [abs(float(r["l0"]) - float(g["l0"])), abs(float(r["l1"]) - float(g["l1"])), abs(float(r["vmax"]) - float(g["vmax"])), abs(float(r["psum"]) - float(g["psum"]))]
            rows.append(dict(pass_index=i, tokens=lens[i], max_abs_diff=max(d), d_l0=d[0], d_l1=d[1], d_vmax=d[2], d_psum=d[3], argmax_same=bool(int(r["vid"]) == int(g["vid"]))))
        return rows

    for k in range(nch):
        fp = os.path.join(out, "chunks", f"{k:05d}.npy")
        if os.path.exists(fp): continue
        idx = order[k * a.chunk:(k + 1) * a.chunk]; res = np.zeros(len(idx), DTYPE); t1 = time.time()
        for b0 in range(0, len(idx), a.batch):
            if time.time() - last_guard >= gstep:
                try: guard()
                except Exception as e: log(f"STOPPED BY GUARD: {e!r} (resumable; {k} chunks on disk)"); BC.atomic_write(pp, json.dumps(prog)); return EXIT_GUARD
                last_guard = time.time()
            if getattr(backend, "own_memory_gb", None) and backend.own_memory_gb() > cap:
                log(f"STOPPED: own memory {backend.own_memory_gb():.1f} GB above the cap of {cap:.0f} GB ({k} chunks on disk; resumable)"); BC.atomic_write(pp, json.dumps(prog)); return EXIT_MEMORY
            bi = idx[b0:b0 + a.batch]; res[b0:b0 + len(bi)] = _cols(backend, ctxs, bi, col_sets)
        if getattr(backend, "clear", None):
            prog["peak_memory_gb"] = round(max(prog.get("peak_memory_gb", 0.0), backend.peak_memory_gb()), 2); prog["own_memory_gb"] = round(backend.own_memory_gb(), 2); backend.clear()
        BC.atomic_save_npy(fp, res); prog["forward_secs"] += time.time() - t1; BC.atomic_write(pp, json.dumps(prog))
        if k == 0 and "early_batch_check" not in prog:                      # a wrong batching stops the run after the first chunk, not after the last
            pos = {i: j for j, i in enumerate(idx)}; sel = [idx[int(j)] for j in np.linspace(0, len(idx) - 1, min(len(idx), 3))]
            rows = batch_check(sel, lambda i: res[pos[i]]); prog["early_batch_check"] = max(r["max_abs_diff"] for r in rows); BC.atomic_write(pp, json.dumps(prog))
            if prog["early_batch_check"] > tol: log(f"BATCH CHECK FAILED on the first chunk: max |batched - unbatched| = {prog['early_batch_check']:.3g} > {tol}"); return EXIT_BATCH
        if k % 5 == 0: log(f"chunk {k + 1}/{nch} {time.time() - t1:.1f}s own memory {prog.get('own_memory_gb', 0)} GB, peak {prog.get('peak_memory_gb', 0)} GB")
        if budget is not None and (prog["forward_secs"] - secs0) / 3600.0 > budget and k + 1 < nch:
            log(f"NOT RUN (cost): the forward time of this invocation exceeds the budget of {budget:.3f} h ({k + 1} chunks on disk)"); json.dump(dict(reason="cost budget used up", chunks_done=k + 1, chunks=nch), open(os.path.join(out, "not_run_cost.json"), "w")); return EXIT_COST
    arr = np.zeros(N, DTYPE)
    for k in range(nch): arr[order[k * a.chunk:(k + 1) * a.chunk]] = np.load(os.path.join(out, "chunks", f"{k:05d}.npy"))
    bcp = os.path.join(out, "batch_check.json")
    if not os.path.exists(bcp):
        sel = [order[int(j)] for j in np.linspace(0, N - 1, min(N, int(settings["n_batch_check"])))]; rows = batch_check(sel, lambda i: arr[i])
        BC.atomic_write(bcp, json.dumps(dict(tol=tol, batch=a.batch, rows=rows, max_abs_diff=max(r["max_abs_diff"] for r in rows)), indent=1))
    bc = json.load(open(bcp))
    if bc["max_abs_diff"] > tol: log(f"BATCH CHECK FAILED: max |batched - unbatched| = {bc['max_abs_diff']:.3g} > {tol}"); return EXIT_BATCH
    if not all(np.isfinite(arr[f]).all() for f in ("l0", "l1", "vmax", "psum")) or (arr["psum"] > 1.0 + 1e-4).any() or (arr["psum"] < 0).any(): log("NON-FINITE logits, or a summed label probability outside [0, 1]"); return EXIT_BATCH
    lp = os.path.join(out, "logits.npy"); BC.atomic_save_npy(lp, arr)
    files = [os.path.join(a.stimuli or BC.STIM_DIR, f) for f in BC.STIM_FILES] + [os.path.join(HERE, f) for f in BC.CODE_FILES] + [os.path.join(a.model, "tokenizer.json"), os.path.join(a.model, "config.json")]
    meta = dict(cfg, versions=BC.versions(), file_sha256={os.path.basename(p): BC.sha256_file(p) for p in files if os.path.isfile(p)}, safetensors_sizes={os.path.basename(p): os.path.getsize(p) for p in sorted(glob.glob(os.path.join(a.model, "*.safetensors")))},
                logits_sha256=BC.sha256_file(lp), preflight=pre, batch_check_max_abs_diff=bc["max_abs_diff"], forward_secs=round(prog["forward_secs"], 2), peak_memory_gb=prog.get("peak_memory_gb"),
                memory_limits_gb=dict(cache=settings["mlx_cache_limit_gb"], own_cap=cap), invocations=prog["invocations"], wall_secs_last_invocation=round(time.time() - t_start, 2), dtype="float32", cache="none",
                columns="l0, l1 = logits of the first and second label of the frame's label set (leading space); vmax = maximum logit over the vocabulary; vid = its token id; psum = summed probability of the two labels (log-sum-exp over the whole vocabulary, float32); rows = pass index (bis_prompts.py)",
                provenance=backend.provenance())
    BC.atomic_write(os.path.join(out, "meta.json"), json.dumps(meta, indent=1, default=str, sort_keys=True))
    BC.atomic_write(os.path.join(out, "done.json"), json.dumps(dict(logits_sha256=meta["logits_sha256"], set=a.set, n_passes=N, stimuli_sha256=stim_hash)))
    for k in range(nch): os.remove(os.path.join(out, "chunks", f"{k:05d}.npy"))
    for f in glob.glob(os.path.join(out, "chunks", "*.tmp")): os.remove(f)
    os.rmdir(os.path.join(out, "chunks")); log(f"done: {N} passes, {pre['tokens_total']} tokens"); return 0

def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0]); ap.add_argument("--model", required=True, help="model directory (tokenizer.json; weights for the MLX backend)")
    ap.add_argument("--model-key", required=True); ap.add_argument("--set", choices=BP.SETS, required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--fake", action="store_true"); ap.add_argument("--preflight-only", action="store_true"); ap.add_argument("--stimuli", default=None)
    ap.add_argument("--settings", default=None); ap.add_argument("--own-cap-gb", type=float, default=None, help="override of the per-model cap of bis_settings.json (tests)")
    ap.add_argument("--budget-hours", type=float, default=None, help="forward-pass hours this invocation may still use; exit 7 when used up")
    ap.add_argument("--start-token", choices=("yes", "no", "any"), default="any", help="whether the tokenizer file must prepend a start token (plan section 3: yes for Llama, no for the others); the orchestrator sets it")
    ap.add_argument("--allow-unmanifested", action="store_true", help="development only: stimuli folder whose files differ from MANIFEST.sha256")
    ap.add_argument("--device", choices=("gpu", "cpu"), default="gpu"); ap.add_argument("--fake-delay", type=float, default=0.0)
    s = BC.load_settings(); ap.add_argument("--batch", type=int, default=s["batch"]); ap.add_argument("--chunk", type=int, default=s["chunk"]); return ap.parse_args(argv)

if __name__ == "__main__": sys.exit(run(parse()))
