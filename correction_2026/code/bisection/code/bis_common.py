"""Shared helpers of the bisection run code: paths, settings, atomic file writes, hashes, the tokenizer wrapper and the token checks.
Nothing here touches a model. Folder layout (relative to this file): ../stimuli (deposited lists, read only), ../sims (the frozen rule, read only), ../../../sweep (sweep helpers, read only)."""
from __future__ import annotations
import hashlib, json, os, re, sys
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
BIS = os.path.normpath(os.path.join(HERE, ".."))
ROOT = os.path.normpath(os.path.join(HERE, "..", "..", ".."))            # the consolidated folder
STIM_NAME, SIMS_NAME = "stimuli_v2", "sims_v2"            # version 2 (rule bisect-1.0); version 1 (stimuli/, sims/) is kept for disclosure and never read
STIM_DIR = os.path.join(BIS, STIM_NAME)
SIMS_DIR = os.path.join(BIS, SIMS_NAME)
SWEEP = os.path.join(ROOT, "sweep")
SETTINGS_FILE = os.path.join(HERE, "bis_settings.json")

CODE_FILES = ("bis_common.py", "bis_prompts.py", "bis_run.py", "bis_analyze.py", "bis_orchestrate.py", "bis_settings.json")
RULE_FILES = (f"{SIMS_NAME}/bisect_rule.py",)
STIM_FILES = ("make_stimuli.py", "pairs.csv", "probes.csv", "design.json", "EXAMPLE_PROMPTS.md", "frequencies.csv")
# files of other folders that are loaded (imported or read) when the run, the analysis or the orchestrator executes; relative to the consolidated folder
EXTERNAL_FILES = ("sweep/extract_sweep.py", "study1/extract_mlx.py", "study1/s1io.py", "study1/numwords.py", "study1/randinit_plan.py", "sweep/randinit_plan_sweep.py",
                  "sweep/sweep_orchestrate.py", "sweep/sweep_manifest.py", "sweep/layer_table.py", "sweep/layer_table.json", "sweep/format_check.py", "sweep/conformance_check.py",
                  "sweep/sweep_models.json", "sweep/pins.json")
BIS_REL = "deeper/bisection"


def load_settings(path=None):
    return json.load(open(path or SETTINGS_FILE))

def own_memory_cap_gb(key, settings=None):
    s = settings or load_settings(); caps = s["own_memory_cap_gb"]
    return float(caps[key] if key in caps else caps["default"])

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
    return h.hexdigest()

def code_hashes():
    """{path relative to the consolidated folder: sha256} of the run code, the frozen rule and the external files in use."""
    d = {f"{BIS_REL}/code/{f}": sha256_file(os.path.join(HERE, f)) for f in CODE_FILES}
    for f in RULE_FILES: d[f"{BIS_REL}/{f}"] = sha256_file(os.path.join(BIS, f))
    for f in EXTERNAL_FILES: d[f] = sha256_file(os.path.join(ROOT, f))
    return d

def stimulus_hashes(stim_dir=None):
    d = stim_dir or STIM_DIR
    return {f"{BIS_REL}/{STIM_NAME}/{f}": sha256_file(os.path.join(d, f)) for f in STIM_FILES}

def manifest_problems(stim_dir=None):
    """Problems of stimuli/MANIFEST.sha256 against the files. Empty list: every file named in the manifest matches."""
    d = stim_dir or STIM_DIR; mp = os.path.join(d, "MANIFEST.sha256")
    if not os.path.isfile(mp): return ["MANIFEST.sha256 missing"]
    P = []
    for line in open(mp).read().splitlines():
        if not line.strip(): continue
        h, name = line.split(None, 1); name = name.strip().lstrip("*"); fp = os.path.join(d, name)
        if not os.path.isfile(fp): P.append(f"missing {name}")
        elif sha256_file(fp) != h: P.append(f"changed {name}")
    return P

def frozen_report(sims_dir=None):
    """The files named in FROZEN.sha256 of the simulation folder (paths relative to the bisection folder) against the files on disk.
    -> dict(problems=[...], info=[...]). A file that differs is a PROBLEM unless settings["frozen_known_changes"] documents it AND its current hash is the documented one; then it is information only."""
    base = os.path.normpath(os.path.join(sims_dir or SIMS_DIR, "..")); fp = os.path.join(sims_dir or SIMS_DIR, "FROZEN.sha256"); known = load_settings().get("frozen_known_changes", {}); problems, info = [], []
    if not os.path.isfile(fp): return dict(problems=["FROZEN.sha256 missing"], info=[])
    for line in open(fp).read().splitlines():
        if not line.strip() or line.startswith("#"): continue
        h, name = line.split(None, 1); name = name.strip(); f = os.path.join(base, name)
        if not os.path.isfile(f): problems.append(f"missing {name}"); continue
        cur = sha256_file(f)
        if cur == h: continue
        k = known.get(name)
        if k and k["sha256_now"] == cur: info.append(f"{name} differs from the freeze as documented ({k['why']})")
        else: problems.append(f"changed {name}")
    return dict(problems=problems, info=info)

def versions():
    import importlib.metadata as im, numpy as np
    v = dict(python=sys.version.split()[0], numpy=np.__version__)
    for p in ("tokenizers", "mlx", "mlx-lm", "scipy"):
        try: v[p] = im.version(p)
        except Exception: pass
    return v

# ------------------------------------------------------------------ atomic writes
def atomic_save_npy(path, arr):
    import numpy as np
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        np.save(f, arr); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)

def atomic_write(path, text):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write(text); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)

# ------------------------------------------------------------------ tokenizer and token checks
class PreflightError(RuntimeError):
    pass

class CanonTok:
    """Wraps a `tokenizers.Tokenizer` (tokenizer.json as the file says, special tokens as the file adds them)."""
    def __init__(self, tk): self.tk, self._dec = tk, {}
    @classmethod
    def from_file(cls, path):
        import tokenizers; return cls(tokenizers.Tokenizer.from_file(path))
    def encode_offsets(self, text):
        e = self.tk.encode(text); return e.ids, e.offsets
    @property
    def start_token(self):
        """The id of the token the tokenizer file prepends to every text (e.g. <|begin_of_text|>), or None. Found by encoding a text and looking for a first token that covers no characters."""
        if not hasattr(self, "_start"):
            e = self.tk.encode("Number 128:"); self._start = e.ids[0] if e.offsets[0][0] == e.offsets[0][1] else None
        return self._start
    def decode_one(self, i):
        s = self._dec.get(i)
        if s is None: s = self._dec[i] = self.tk.decode([i], skip_special_tokens=False)
        return s

def overlap(offs, s, e):
    return [k for k, (a, b) in enumerate(offs) if a < e and b > s and b > a]

NUM_RE = re.compile(r"\d+")
def check_numerals(text, ids, offs, tok):
    """Every numeral of the text is exactly one token whose text (without a leading space) is the numeral."""
    j, n = 0, len(ids)
    for m in NUM_RE.finditer(text):
        s, e = m.span()
        while j < n and offs[j][1] <= s: j += 1
        k, ov = j, []
        while k < n and offs[k][0] < e:
            if offs[k][1] > offs[k][0]: ov.append(k)
            k += 1
        if len(ov) != 1: raise PreflightError(f"numeral {m.group()!r} at {s} spans {len(ov)} tokens in {text[max(0, s - 30):e + 10]!r}")
        if tok.decode_one(ids[ov[0]]).strip() != m.group(): raise PreflightError(f"token {tok.decode_one(ids[ov[0]])!r} is not numeral {m.group()!r}")

def context_ids(full_ids):
    """The forward pass runs on every token but the last (the label). THE function that fixes the answer position."""
    return full_ids[:-1]

def encode_pass(tok, ctx, labels):
    """Checks of one prompt. ctx = text up to the answer slot (ends with ':' or 'Output:'); the scored text is ctx + ' ' + label for each of the two labels.
    Every numeral is one token (in both full texts); each label is exactly the last token (a leading space may be inside it or be a token of the context);
    both labels give the same context ids. -> (context ids, (label token id 0, label token id 1))."""
    encs = []
    for lab in labels:
        text = ctx + " " + lab; ids, offs = tok.encode_offsets(text); s = len(text) - len(lab)
        check_numerals(text, ids, offs, tok)
        if tok.start_token is not None and ids[0] != tok.start_token: raise PreflightError("the start token the tokenizer file prescribes is missing")
        if tok.start_token is None and offs[0][0] == offs[0][1]: raise PreflightError("a token that covers no text starts the prompt")
        if overlap(offs, s, len(text)) != [len(ids) - 1] or tok.decode_one(ids[-1]).strip() != lab: raise PreflightError(f"label {lab!r} is not exactly one final token of {text[-40:]!r}")
        encs.append(ids)
    c0, c1 = context_ids(encs[0]), context_ids(encs[1])
    if c0 != c1: raise PreflightError(f"the two labels give different context ids for {ctx[-40:]!r}")
    if encs[0][-1] == encs[1][-1]: raise PreflightError("the two labels are the same token")
    if len(c0) < 2: raise PreflightError("empty context")
    return c0, (encs[0][-1], encs[1][-1])
