"""Helpers of the tests (not part of the experiment, not in the filed code hashes): tokenizer discovery, a synthetic observer written in the stored logit format, small fake backends."""
from __future__ import annotations
import glob, hashlib, json, os, sys
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
import bis_common as BC, bis_prompts as BP, bis_run as RUN

# the tokenizer.json each of the 16 models would be run with, as found on this machine (nothing is downloaded). Llama: three byte-different copies exist; each is checked. See README for which equals the pinned bytes.
PLAN_TOKENIZERS = {
    "pythia-160m": "scale_plan/tok/EleutherAI__pythia-160m", "pythia-410m": "scale_plan/tok/EleutherAI__pythia-410m", "pythia-1b": "scale_plan/tok/EleutherAI__pythia-1b", "pythia-2.8b": "scale_plan/tok/EleutherAI__pythia-2.8b",
    "pythia-6.9b": "scale_plan/tok/EleutherAI__pythia-6.9b", "pythia-12b": "scale_plan/tok/EleutherAI__pythia-12b",
    "Llama-3.2-1B": "scale_plan/tok/unsloth__Llama-3.2-1B", "Llama-3.2-3B": "scale_plan/tok/unsloth__Llama-3.2-3B", "Llama-3.1-8B": "scale_plan/tok/unsloth__Meta-Llama-3.1-8B",
    "Llama-3.1-8B (copy equal to the pinned file)": "scale_plan/tok/NousResearch__Meta-Llama-3.1-70B", "Llama-3.2-1B/3B (copy equal to the pinned file)": "scale_plan/tok/unsloth__Meta-Llama-3.1-70B",
    "granite-4.1-3b-base": "scale_plan/tok/ibm-granite__granite-4.1-3b-base", "granite-4.1-8b-base": "scale_plan/tok/ibm-granite__granite-4.1-8b-base", "granite-4.1-30b-base": "scale_plan/tok/ibm-granite__granite-4.1-30b-base",
    "OLMo-2-1124-7B": "scale_plan/tok/allenai__OLMo-2-1124-7B", "OLMo-2-1124-13B": "scale_plan/tok/allenai__OLMo-2-1124-13B", "OLMo-2-0425-1B": "scale_plan/tok/allenai__OLMo-2-0425-1B", "Olmo-3-1125-32B": "scale_plan/tok/allenai__Olmo-3-1125-32B",
    "Olmo-3-7B (outside the study)": "tokcheck/files/olmo3_7b", "Llama-3-8B (outside the study)": "tokcheck/files/llama3_8b_official",
}
OTHER_ROOTS = ("scale_plan/tok", "tokcheck/files", "sweep/_tiny_inputs", "study1/runs", "deeper/behaviour/pilot_lists/out/tokenizers", "review_reg2/tmp")

def is_pythia(name): return name.startswith("pythia")

def plan_tokenizers():
    """[(name, directory)] of the plan's tokenizers that exist, deduplicated by file content (the first name stands for the group; the others are listed in `same`)."""
    seen = {}; out = []
    for name, rel in PLAN_TOKENIZERS.items():
        d = os.path.join(BC.ROOT, rel); f = os.path.join(d, "tokenizer.json")
        if not os.path.isfile(f): continue
        h = BC.sha256_file(f)
        if h in seen: seen[h]["same"].append(name); continue
        seen[h] = dict(name=name, dir=d, sha=h, same=[]); out.append(seen[h])
    return out

def other_tokenizers():
    """Every other tokenizer.json found under the configured roots (and ~/models), deduplicated by content, minus those of the plan list."""
    known = {x["sha"] for x in plan_tokenizers()}; found = {}
    roots = [os.path.join(BC.ROOT, r) for r in OTHER_ROOTS] + [os.path.join(os.path.expanduser("~"), "models")]
    for r in roots:
        for f in sorted(glob.glob(os.path.join(r, "**", "tokenizer.json"), recursive=True)):
            try: h = BC.sha256_file(f)
            except OSError: continue
            if h not in known and h not in found: found[h] = dict(name=os.path.relpath(os.path.dirname(f), BC.ROOT) if f.startswith(BC.ROOT) else os.path.basename(os.path.dirname(f)), dir=os.path.dirname(f), sha=h, same=[])
    return list(found.values())

def preflight_report(tok, st, set_name, quick=False):
    """-> dict(ok, tokens_total, tokens_per_pass, n_passes, error). quick: only assignment 0 and order 0 (a quarter... an eighth of the passes)."""
    passes = st.pass_table(set_name)
    if quick: passes = [P for P in passes if P["assign"] == 0 and P["order"] == 0]
    try: ctxs, labels, sha = RUN.preflight(tok, st, passes)
    except BC.PreflightError as e: return dict(ok=False, error=str(e)[:200], n_passes=len(passes))
    n = sum(len(c) for c in ctxs); return dict(ok=True, n_passes=len(passes), tokens_total=n, tokens_per_pass=round(n / len(passes), 2), label_ids=labels, ids_sha256=sha)

# ------------------------------------------------------------------ synthetic observer in the stored format
def observer_Y(st, set_name, rng, p=0.0, noise=0.15, gains=(1.0, 1.3, 0.8, 1.1), label_bias=0.4, recency=0.3, scale=4.0, flat=False, anchor_flip=False):
    """Y of a power-mean observer, y quantised to 1/64: y = gain_f * scale * c(x) + label_bias * (assignment sign) + recency * (order ends on the high anchor) + noise, c = -1 at the low and +1 at the high anchor.
    -> dict pair -> (cells, frames, 2, orders) float64 (exactly what bisect_rule.label_model takes)."""
    Y = {}
    for j in st.pair_ids(set_name):
        a, b = st.pairs[j]["a"], st.pairs[j]["b"]; xs = np.array(st._by_pair[j], float)
        u = (lambda v: np.log(v)) if abs(p) < 1e-9 else (lambda v: (v ** p - 1) / p)
        c = 2 * (u(xs) - u(a)) / (u(b) - u(a)) - 1
        if flat: c = np.zeros_like(c)
        if anchor_flip: c = -c
        y = np.zeros((len(xs), st.n_frames, 2, st.n_orders))
        for f in range(st.n_frames):
            for s in range(2):
                for o in range(st.n_orders):
                    y[:, f, s, o] = gains[f % len(gains)] * scale * c + label_bias * (1 if s else -1) + recency * (1 if st.orders[o][-1] == "H" else -1) + rng.normal(0, noise, len(xs))
        Y[j] = np.round(y * 64) / 64
    return Y

def write_stored(st, set_name, Y, base=10.5):
    """Y -> the stored structured array (pass-index order) with l0, l1 such that l_high - l_low = y exactly. The column of the high label is derived by hand here (assignment 0: low anchor carries the first
    label, so the high anchor carries the second), not with the code under test."""
    cells = st.cells(set_name); arr = np.zeros(len(cells) * st.n_frames * 2 * st.n_orders, RUN.DTYPE); pos = {}
    for j in st.pair_ids(set_name): pos[j] = 0
    for c, (j, x) in enumerate(cells):
        k = pos[j]; pos[j] += 1
        for f in range(st.n_frames):
            for s in range(2):
                for o in range(st.n_orders):
                    y = Y[j][k, f, s, o]; hi, lo = np.float32(base + y / 2), np.float32(base - y / 2); i = st.pass_index(c, f, s, o)
                    l0, l1 = (lo, hi) if s == 0 else (hi, lo)
                    arr[i] = (l0, l1, np.float32(max(l0, l1) + 1), 0, np.float32(0.5))
    return arr

def write_run_dir(out, arr, st, set_name, key="obs"):
    """A finished run directory (as bis_run writes it) around the stored array, so that bis_analyze.run can be tested without a backend."""
    os.makedirs(out, exist_ok=True); lp = os.path.join(out, "logits.npy"); BC.atomic_save_npy(lp, arr); h = BC.sha256_file(lp)
    json.dump(dict(logits_sha256=h, set=set_name, n_passes=len(arr)), open(os.path.join(out, "done.json"), "w")); json.dump(dict(model_key=key, set=set_name), open(os.path.join(out, "run_config.json"), "w"))
    json.dump(dict(label_ids={"arb": [1, 2], "sem": [3, 4]}), open(os.path.join(out, "preflight.json"), "w")); return h

class FlakyBackend(RUN.FakeBackend):
    """Fake backend with switches for the failure tests."""
    def __init__(self, model_dir, die_after=None, mem=None, batch_dependent=False, with_memory=False, psum_dependent=False):
        super().__init__(model_dir); self.die_after, self.mem, self.batch_dependent, self.calls = die_after, mem, batch_dependent, 0; self.psum_dependent = psum_dependent; self._peak = 0.0
        if with_memory or mem is not None:
            self.own_memory_gb = lambda: self.mem if self.mem is not None else 1.5
            self.peak_memory_gb = lambda: 3.25
            self.clear = lambda: None
    def last(self, batch_ids, col_ids):
        self.calls += 1
        if self.die_after is not None and self.calls > self.die_after: raise KeyboardInterrupt("simulated kill")
        cols, mx, am, ps = super().last(batch_ids, col_ids)
        if self.batch_dependent and len(batch_ids) > 1: cols = cols + np.float32(0.5)
        if getattr(self, "psum_dependent", False) and len(batch_ids) > 1: ps = ps * np.float32(0.9)
        return cols, mx, am, ps

def run_args(out, model_dir, set_name="common", key="pythia-1b", **kw):
    argv = ["--model", model_dir, "--model-key", key, "--set", set_name, "--out", out, "--fake"]
    for k, v in kw.items():
        argv += [f"--{k.replace('_', '-')}"] + ([] if v is True else [str(v)])
    return RUN.parse(argv)
