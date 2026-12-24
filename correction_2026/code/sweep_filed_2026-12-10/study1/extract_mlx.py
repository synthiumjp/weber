#!/usr/bin/env python
"""Study 1 hidden-state extraction (R1 number token, R2 later token, R3 next-token log-probs).

Written for mlx-lm 0.31.3 on the Studio (UNTESTED there: no mlx in WSL). The model forward sits behind `Backend`;
`FakeBackend` (numpy) implements the same interface so everything else (tokenise, verify, chunk, resume, write) runs anywhere.
Does not download anything. Contract and file layout: FORMAT.md.

Inputs
  --contexts  contexts.jsonl : one row per (item, slot): {"n": int, "slot": int, "carrier_id": int, "text": "... {N} ...", "context_id": str?}
              "{N}" is replaced by str(n); the number must be preceded by a space in `text` (separate space token, see tokcheck).
  --r3        r3_carriers.json : list of ~30 templates containing "{N}" (same sentence for every n). Prompt is truncated after the number.
Positions
  R1 = the single number token.  R2 = first token equal to --r2-token (string, encoded once; must be one token) after the number, else
  the token at number+--r2-offset. The R2 token id must be identical in every prompt (checked, abort otherwise).
Hidden-state index convention: h[0] = embedding output; h[l] = residual stream after block l (l = 1..n_blocks), BEFORE the final norm.
Determinism: fixed item order, fixed batch composition, right padding (causal => padding cannot change earlier positions), no sampling.
Resumable: progress.json lists finished chunks; arrays are fixed-shape .npy memmaps created once. --max-seconds stops cleanly (exit 3) after a chunk.
"""
from __future__ import annotations
import argparse, json, os, re, sys, time, zlib
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s1io, randinit_plan, numwords

EXIT_INCOMPLETE = 3


# ----------------------------------------------------------------------------------------------- backends
class Backend:
    """Interface. All methods deterministic."""
    n_hidden: int      # number of hidden-state indices: n_blocks + 1 (index 0 = embeddings)
    d: int
    vocab: int

    def encode(self, text: str) -> list[int]: ...
    def decode_id(self, i: int) -> str: ...
    def forward(self, batch_ids, positions, layers, logprob_pos=None):
        """batch_ids: list of id lists; positions: list (per prompt) of position lists (same length P for all);
        layers: list of hidden-state indices. Returns (H float32 (B,P,len(layers),d), LP float32 (B,V) log-softmax at logprob_pos[b] or None)."""
        ...
    def provenance(self, hash_weights=True) -> dict: ...


class FakeBackend(Backend):
    """Synthetic 'model': hidden state at (prompt, position, layer) = code(n) * sign_flip_layer * amp + structured noise.
    Noise has the numcode 'realistic' structure (low-rank anisotropic, per-item heteroscedastic, context x item interaction, iid) plus a
    carrier shift that is a function of the token prefix (so identical across items sharing a carrier). Everything is a pure function of
    the token ids, hence chunking/resume cannot change values."""
    LABELS = {"equidistant": ("code", "equidistant", None), "log_line": ("code", "log_line", None), "log_curved": ("code", "log_curved", None),
              "lin_line": ("code", "lin_line", None), "place_ordinal": ("code", "place_ordinal", None), "digits": ("code", "digits", None),
              "mix_curved_f0.6": ("code", "log_curved", 0.6), "mix_curved_f0.9": ("code", "log_curved", 0.9),
              "mix_curved.5+place.5": ("mix", {"log_curved": 0.5, "place_ordinal": 0.5}),
              # v5 test fakes: log + 50% identity; identity x n^-0.07 (item gain falling with n, no compressive geometry)
              "mix_curved_f0.5": ("code", "log_curved", 0.5), "id_n-0.07": ("gain", "equidistant", "n-0.07")}

    def __init__(self, spec):
        sys.path.insert(0, s1io.NUMCODE_PARENT)
        from numcode import synth
        self.spec = dict(spec)
        self.d = int(spec.get("d", 256))
        self.n_hidden = int(spec.get("n_hidden", 33))
        self.vocab = int(spec.get("vocab", 3000))
        self.seed = int(spec.get("seed", 0))
        self.snr = float(spec.get("snr", 1.0))
        self.r2_amp = float(spec.get("r2_amp", 0.7))
        self.temp = float(spec.get("temp", 2.0))
        self.share, self.rank, self.het, self.k, self.iscale, self.shift = 0.8, 8, 0.7, 2, 0.7, 1.0     # = NOISE_PROFILES["realistic"]
        nums = np.arange(1, 1000)
        self.Z = {}
        for band, lab in spec["codes"].items():
            kind = self.LABELS[lab]
            if kind[0] == "code":
                s = synth.make_code(kind[1], nums, d=self.d, n_ctx=1, snr=1.0, seed=self.seed + 11, floor_far=kind[2], shift=0.0)
            elif kind[0] == "gain":
                s = synth.make_code(kind[1], nums, d=self.d, n_ctx=1, snr=1.0, seed=self.seed + 11, shift=0.0, gain=nums.astype(float) ** -float(kind[2][2:]))
            else:
                s = synth.make_mixture(kind[1], nums, d=self.d, n_ctx=1, snr=1.0, seed=self.seed + 11, shift=0.0)
            self.Z[band] = s.truth["Z"].astype(np.float32)
        r = np.random.default_rng(self.seed + 5)
        self.sc = np.exp(self.het * r.standard_normal(999)); self.sc /= np.sqrt(np.mean(self.sc ** 2))
        self.W = r.standard_normal((self.d, self.vocab)).astype(np.float32)
        self._cache = {}

    def _rng(self, *key):
        return np.random.default_rng([self.seed & 0xFFFF, *[int(k) & 0xFFFFFFFF for k in key]])

    def _layer_consts(self, l):
        if ("L", l) not in self._cache:
            r = self._rng(1, l)
            flip = r.choice([-1.0, 1.0], self.d).astype(np.float32)
            U = np.linalg.qr(r.standard_normal((self.d, self.rank)))[0]
            a = 1.0 / np.arange(1, self.rank + 1)
            U = (U * (a * np.sqrt(self.d / (a ** 2).sum()))).astype(np.float32)
            self._cache[("L", l)] = (flip, U)
        return self._cache[("L", l)]

    def _cached(self, key, fn):
        if key not in self._cache:
            if len(self._cache) > 200000:
                self._cache.clear()
            self._cache[key] = fn()
        return self._cache[key]

    # tokenizer: numbers 1..999 are one token (id 1000+n) preceded by a separate space token
    def encode(self, text):
        out = []
        for t in re.findall(r"\d+|[A-Za-z']+|\s|[^\sA-Za-z\d']", text):
            if t.isdigit():
                if len(t) <= 3 and not t.startswith("0"):
                    out.append(1000 + int(t))
                else:
                    out.extend(1000 + int(t[i:i + 3]) if t[i:i + 3].isdigit() and not t[i:i+3].startswith("0") else 4 for i in range(0, len(t), 3))
            elif t.isspace():
                out.append(1)
            elif t.isalpha() or "'" in t:
                out.append(2000 + zlib.crc32(t.encode()) % 50000)
            else:
                out.append(3 + ord(t[0]) % 200)
        return out

    def decode_id(self, i):
        return f"<{i}>"

    def _band(self, l):
        return "early" if l <= s1io.EARLY_MAX else "late"

    def _hidden(self, n, prefix_hash, cell_hash, l, amp, tag):
        flip, U = self._layer_consts(l)
        Z = self.Z[self._band(l)][n - 1] * flip * amp
        r = self._rng(2, cell_hash, l, tag)
        e = r.standard_normal(self.d).astype(np.float32)
        lr = (r.standard_normal(self.rank).astype(np.float32) @ U.T)
        e = np.sqrt(1 - self.share) * e + np.sqrt(self.share) * lr
        e *= self.sc[n - 1] / self.snr
        A = self._cached(("A", prefix_hash), lambda: self._rng(3, prefix_hash).standard_normal(self.k).astype(np.float32))
        V = self._cached(("V", n, l), lambda: self._rng(4, n, l).standard_normal((self.k, self.d)).astype(np.float32))
        e = e + (self.iscale / self.snr / np.sqrt(self.k)) * (A @ V)
        sh = self._cached(("S", prefix_hash, l), lambda: (self.shift * self._rng(5, prefix_hash, l).standard_normal(self.d)).astype(np.float32))
        return Z + e + sh

    def forward(self, batch_ids, positions, layers, logprob_pos=None):
        B, P = len(batch_ids), len(positions[0])
        H = np.zeros((B, P, len(layers), self.d), np.float32)
        LP = None if logprob_pos is None else np.zeros((B, self.vocab), np.float32)
        for b, ids in enumerate(batch_ids):
            nums = [t - 1000 for t in ids if 1001 <= t <= 1999]
            assert len(nums) >= 1
            pn = [i for i, t in enumerate(ids) if 1001 <= t <= 1999][0]
            n = ids[pn] - 1000
            ph = zlib.crc32(np.asarray(ids[:pn], np.int32).tobytes())
            for pi, p in enumerate(positions[b]):
                ch = zlib.crc32(np.asarray(ids[:p + 1], np.int32).tobytes())
                amp, tag = (1.0, 0) if p == pn else (self.r2_amp, 1)
                for li, l in enumerate(layers):
                    H[b, pi, li] = self._hidden(n, ph, ch, l, amp, tag)
            if logprob_pos is not None:
                p = logprob_pos[b]
                ch = zlib.crc32(np.asarray(ids[:p + 1], np.int32).tobytes())
                h = self._hidden(n, ph, ch, self.n_hidden - 1, 1.0, 9)
                z = (h @ self.W) / np.sqrt(self.d) * self.temp
                z = z.astype(np.float64)
                z -= z.max()
                LP[b] = (z - np.log(np.exp(z).sum())).astype(np.float32)
        return H, LP

    def provenance(self, hash_weights=True):
        j = json.dumps(self.spec, sort_keys=True).encode()
        return dict(backend="fake", model_id="FAKE", model_sha=s1io.sha256_bytes(j), tokenizer_sha=s1io.sha256_bytes(b"fake-tokenizer-v1"),
                    spec=self.spec, mlx_lm=None, weight_dtype_param_counts={"float32": 0}, config_dtype="fake", config_quantization=None,
                    states_stored_dtype="float16", states_computed_then_cast="state -> float32 -> float16 on write")


SUPPORTED_MODEL_TYPES = {"llama": "verified on the Studio", "olmo3": "verified on the Studio", "qwen2": "same model.model.{embed_tokens,layers,norm} loop; lm_head only if untied"}
UNSUPPORTED_NOTES = {"gemma2": "Gemma-2's forward scales the embedding output by sqrt(hidden_size) (cast through bfloat16), uses soft-capped final logits and 4 norms per block; "
                               "the manual layer loop does none of this (every hidden state would be wrong, not just layer 0, because the embedding enters the residual stream), so extraction is refused until `_run` mirrors it"}


def check_model_type(path):
    """Abort for model types whose forward the manual layer loop (MLXBackend._run) is not known to reproduce."""
    p = os.path.join(path, "config.json")
    mt = json.load(open(p)).get("model_type") if os.path.exists(p) else None
    if mt not in SUPPORTED_MODEL_TYPES:
        raise SystemExit(f"ABORT: model_type {mt!r} is not supported by the manual layer loop (supported: {sorted(SUPPORTED_MODEL_TYPES)}). {UNSUPPORTED_NOTES.get(mt, '')}")
    return mt


class MLXBackend(Backend):
    """mlx-lm 0.31.3 backend (Llama/Olmo-style decoder: model.model.{embed_tokens,layers,norm}). UNTESTED here; `selfcheck()` compares the manual
    layer loop with the library's own forward and must pass before any extraction (run automatically by main)."""

    def __init__(self, path, dtype=None, random_init=None):
        import mlx.core as mx
        from mlx_lm import load
        self.mx, self.path = mx, path
        check_model_type(path)
        self.model, self.tok = load(path)
        self.compute_dtype = dtype or "bfloat16"
        self.random_init = None
        if random_init is not None:                     # D3 random-init baseline: every parameter is replaced, in float32
            if self.compute_dtype != "float32":
                raise ValueError("--random-init requires --mlx-dtype float32 (init is drawn in float32; bf16 compute is refused)")
            self.apply_random_init(random_init)
        elif self.compute_dtype == "float32":           # exact upcast of bf16 weights; avoids bf16 rounding in pairwise distances
            self.model.set_dtype(mx.float32)
        elif self.compute_dtype != "bfloat16":
            raise ValueError(f"unsupported MLX compute dtype {dtype!r}")
        self.inner = self.model.model
        self.n_blocks = len(self.inner.layers)
        self.n_hidden = self.n_blocks + 1
        self.d = int(self.inner.embed_tokens.weight.shape[-1]) if hasattr(self.inner.embed_tokens, "weight") else int(self.model.args.hidden_size)
        self.vocab = int(getattr(self.model.args, "vocab_size", 0))
        self.model.eval() if hasattr(self.model, "eval") else None

    def apply_random_init(self, seed):
        """Replace every parameter by the HF LlamaPreTrainedModel._init_weights scheme (see randinit_plan), deterministic in `seed`
        (MLX key = mx.random.key(seed), split once, one sub-key per parameter in sorted-name order). Prints the per-category summary."""
        mx = self.mx
        cfg = randinit_plan.read_init_config(self.path)
        ops = dict(is_array=lambda v: isinstance(v, mx.array), shape=lambda a: a.shape, dtype_str=lambda a: str(a.dtype).replace("mlx.core.", ""),
                   keys=lambda sd, n: list(mx.random.split(mx.random.key(int(sd)), n)),
                   normal=lambda shp, std, k: mx.random.normal(shape=shp, dtype=mx.float32, scale=std, key=k),
                   full=lambda shp, v: mx.full(shp, v, dtype=mx.float32),
                   stats=lambda a: (int(a.size), float(mx.mean(a)), float(mx.std(a))),
                   commit=lambda a: mx.eval(a))
        summ = randinit_plan.run_random_init(self.model.named_modules(), cfg, seed, ops)
        left = {k: str(v.dtype) for k, v in __import__("mlx.utils", fromlist=["tree_flatten"]).tree_flatten(self.model.parameters()) if v.dtype != mx.float32}
        if left:
            raise RuntimeError(f"parameters not float32 after random init: {list(left.items())[:5]}")
        self.random_init = dict(seed=int(seed), scheme=randinit_plan.SCHEME, initializer_range=cfg["initializer_range"],
                                tie_word_embeddings=cfg["tie_word_embeddings"], config_sha256=cfg["config_sha256"], summary=summ)
        for cat, c in sorted(summ.items()):
            log(f"random-init[{seed}] {cat}: {c['n_tensors']} tensors, {c['n_elements']} elements, mean {c['empirical_mean']:.6f}, std {c['empirical_std']:.6f} (expected {c['expected_std']})")
        return summ

    def encode(self, text):
        return list(self.tok.encode(text))        # tokenizer adds BOS if its template does; recorded in meta (bos_first)

    def decode_id(self, i):
        return self.tok.decode([i])

    def _run(self, batch_ids, keep):
        mx = self.mx
        T = max(len(x) for x in batch_ids)
        pad = np.zeros((len(batch_ids), T), np.int32)
        for b, x in enumerate(batch_ids):
            pad[b, :len(x)] = x
        x = mx.array(pad)
        h = self.inner.embed_tokens(x)
        from mlx_lm.models.base import create_attention_mask
        try:
            mask = create_attention_mask(h, None)
        except TypeError:
            mask = create_attention_mask(h)
        states = {0: h} if 0 in keep else {}
        for i, layer in enumerate(self.inner.layers, 1):
            h = layer(h, mask, None)
            if i in keep:
                states[i] = h
        return states, h

    def _logits(self, h):
        h = self.inner.norm(h)
        if hasattr(self.model, "lm_head"):
            return self.model.lm_head(h)
        return self.inner.embed_tokens.as_linear(h)

    def forward(self, batch_ids, positions, layers, logprob_pos=None):
        mx = self.mx
        states, hlast = self._run(batch_ids, set(layers))
        out = np.zeros((len(batch_ids), len(positions[0]), len(layers), self.d), np.float32)
        for li, l in enumerate(layers):
            s = states[l].astype(mx.float32)
            for b in range(len(batch_ids)):
                for pi, p in enumerate(positions[b]):
                    out[b, pi, li] = np.array(s[b, p])
        LP = None
        if logprob_pos is not None:
            rows = mx.stack([hlast[b, logprob_pos[b]] for b in range(len(batch_ids))])[:, None, :]
            lg = self._logits(rows).astype(mx.float32)[:, 0, :]
            LP = np.array(lg - mx.logsumexp(lg, axis=-1, keepdims=True))
        return out, LP

    def selfcheck(self, text="The meeting had about 120 people . The"):
        mx = self.mx
        ids = self.encode(text)
        _, hlast = self._run([ids], set())
        mine = np.array(self._logits(hlast).astype(mx.float32))[0, -1]
        ref = np.array(self.model(mx.array([ids])).astype(mx.float32))[0, -1]
        err = float(np.max(np.abs(mine - ref)))
        if not np.isfinite(err) or err > 0.5:           # bf16: logits agree to O(1e-2)
            raise RuntimeError(f"manual layer loop disagrees with model forward (max |dlogit| = {err}); do NOT extract")
        return err

    def provenance(self, hash_weights=True):
        import glob, importlib.metadata as md
        if self.random_init is not None:               # trained weights are irrelevant for a random-init model: not hashed (recorded)
            ri = self.random_init
            js = sorted(glob.glob(os.path.join(self.path, "*.json")))
            arch = s1io.sha256_bytes(json.dumps([(os.path.basename(f), s1io.sha256_file(f)) for f in js]).encode())
            tk = [f for f in ("tokenizer.json", "tokenizer.model") if os.path.exists(os.path.join(self.path, f))]
            return dict(backend="mlx", model_id=f"{self.path}#randinit-s{ri['seed']}",
                        model_sha=randinit_plan.random_init_model_sha(ri["config_sha256"], ri["seed"], ri["initializer_range"]),
                        weights_hashed=False, weights_hashed_note="random-init model: no trained weights are used, safetensors not hashed",
                        random_init=dict(seed=ri["seed"], scheme=ri["scheme"], initializer_range=ri["initializer_range"],
                                         tie_word_embeddings=ri["tie_word_embeddings"], config_sha256=ri["config_sha256"],
                                         arch_source_model_sha=arch, arch_source_hash_scope="*.json files of the model dir only (name, sha256); weights not hashed",
                                         rng="mlx.random.key(seed) -> split(n_params), sub-key i = i-th parameter in sorted (module path, name) order",
                                         summary=ri["summary"]),
                        tokenizer_sha=s1io.sha256_file(os.path.join(self.path, tk[0])) if tk else None,
                        mlx_lm=md.version("mlx-lm"), mlx=md.version("mlx"), **self.precision_info())
        files = sorted(glob.glob(os.path.join(self.path, "*.safetensors")) + glob.glob(os.path.join(self.path, "*.json")))
        parts = []
        for f in files:
            if f.endswith(".safetensors") and not hash_weights:
                parts.append((os.path.basename(f), os.path.getsize(f)))
            else:
                parts.append((os.path.basename(f), s1io.sha256_file(f)))
        tk = [f for f in ("tokenizer.json", "tokenizer.model") if os.path.exists(os.path.join(self.path, f))]
        return dict(backend="mlx", model_id=self.path, model_sha=s1io.sha256_bytes(json.dumps(parts).encode()), weights_hashed=hash_weights,
                    tokenizer_sha=s1io.sha256_file(os.path.join(self.path, tk[0])) if tk else None,
                    mlx_lm=md.version("mlx-lm"), mlx=md.version("mlx"), **self.precision_info())

    def precision_info(self):
        """Exact weight dtype / conversion (Fable minor 5): parameter count per in-memory dtype, the checkpoint's config.json dtype and
        quantization entries (a quantised MLX conversion has a 'quantization' key), and what the extraction does with the states."""
        out = dict(states_stored_dtype="float16", states_computed_then_cast="state -> float32 -> float16 on write",
                   compute_dtype=getattr(self, "compute_dtype", None))
        try:
            from mlx.utils import tree_flatten
            cnt = {}
            for _, v in tree_flatten(self.model.parameters()):
                k = str(v.dtype); cnt[k] = cnt.get(k, 0) + int(v.size)
            out["weight_dtype_param_counts"] = cnt
        except Exception as e:                      # recorded, not fatal
            out["weight_dtype_param_counts"] = f"unavailable: {e!r}"
        try:
            cfg = json.load(open(os.path.join(self.path, "config.json")))
            out["config_dtype"] = cfg.get("torch_dtype", cfg.get("dtype"))
            out["config_quantization"] = cfg.get("quantization", cfg.get("quantization_config"))
            out["config_model_type"] = cfg.get("model_type")
        except Exception as e:
            out["config_dtype"] = f"unavailable: {e!r}"
        return out


# ----------------------------------------------------------------------------------------------- prompts + verification
def load_contexts(path):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    return rows


def build_index(rows, nums):
    """-> text[n][slot], carrier[n,slot], ctxid[n,slot]; requires the same slot set for every item."""
    slots = sorted({r["slot"] for r in rows})
    by = {(r["n"], r["slot"]): r for r in rows}
    miss = [(n, s) for n in nums for s in slots if (n, s) not in by]
    if miss:
        raise SystemExit(f"contexts missing for {len(miss)} (n, slot) cells, e.g. {miss[:5]}")
    car = np.array([[by[(n, s)].get("carrier_id", s) for s in slots] for n in nums], np.int32)
    cid = [[by[(n, s)].get("context_id", f"{n}:{s}") for s in slots] for n in nums]
    txt = [[by[(n, s)]["text"] for s in slots] for n in nums]
    return slots, txt, car, cid


def locate(be, template, n, num_id, r2_ids, r2_offset):
    """Tokenise one prompt; return (ids, p_num, p_r2). Raises ValueError on any violation."""
    if any(ch.isdigit() for ch in template.split("{N}")[0]):
        raise ValueError("digit in the left context")   # then the first occurrence of the number token is n itself
    ids = be.encode(template.replace("{N}", str(n)))
    occ = [i for i, t in enumerate(ids) if t == num_id]
    if not occ:
        raise ValueError("number token occurs 0 times")
    pn = occ[0]
    # Prompts are cut after the readout (R1/R2: ids[:p_r2+1]; R3: ids[:p_num+1]), so a repeat of the token AFTER the cut is never seen by
    # the model (e.g. P10 "... {N} out of 1000" at n = 100 tokenises 1000 as "100"+"0"). A repeat at or before the cut aborts.
    if r2_ids is None and r2_offset is None:          # R3 prompts: no R2 position
        return ids, pn, None
    if r2_offset is not None:
        pr = pn + r2_offset
        if pr >= len(ids):
            raise ValueError("R2 offset beyond prompt")
    else:
        c = [i for i in range(pn + 1, len(ids)) if ids[i] in r2_ids]
        if not c:
            raise ValueError("R2 token not found after the number")
        pr = c[0]
    if any(o <= pr for o in occ[1:]):
        raise ValueError(f"number token occurs again at or before the R2 readout (positions {occ})")
    return ids, pn, pr


def locate_words(be, template, word):
    """Number-word mode. Returns (ids, span_start, span_last, r2). The left context (text before ' {N}', no trailing space) must be a token prefix of
    the full prompt, and so must left + ' ' + word (so the span end is exact: the last word token does not merge with what follows). R2 = span_last + 1.
    Raises ValueError on any violation."""
    left, right = template.split("{N}", 1)[0], None
    if any(ch.isdigit() for ch in left):
        raise ValueError("digit in the left context")
    if not left.endswith(" "):
        raise ValueError("the number slot must be preceded by a space")
    left = left[:-1]
    full = be.encode(template.replace("{N}", word))
    lids = be.encode(left)
    if full[:len(lids)] != lids:
        raise ValueError("left context is not a token prefix of the full prompt")
    upto = be.encode(left + " " + word)
    if full[:len(upto)] != upto:
        raise ValueError("left context + word is not a token prefix of the full prompt (word merges with the following text)")
    start, last = len(lids), len(upto) - 1
    if last < start:
        raise ValueError("empty word span")
    r2 = last + 1
    if r2 >= len(full):
        raise ValueError("no token after the word span")
    return full, start, last, r2


def preflight_words(be, nums, slots, txt, carrier):
    """Number-word preflight over ALL prompts: span location (see locate_words) and R2 token id constant WITHIN each carrier across all items.
    Returns dict like preflight() (positions (N,C,2) = (last span token, R2); spans (N,C,2) = (start, end exclusive))."""
    bad = [n for n in nums if n not in numwords.WORDS]
    if bad:
        raise SystemExit(f"ABORT: items without a number word: {bad[:10]}")
    N, C = len(nums), len(slots)
    pos = np.zeros((N, C, 2), np.int16); spans = np.zeros((N, C, 2), np.int16)
    r2by, errs, lens = {}, [], []
    for a, n in enumerate(nums):
        for s in range(C):
            try:
                ids, st, la, pr = locate_words(be, txt[a][s], numwords.WORDS[n])
            except ValueError as ex:
                errs.append((n, slots[s], str(ex)))
                continue
            pos[a, s] = (la, pr); spans[a, s] = (st, la + 1); lens.append(len(ids))
            r2by.setdefault(int(carrier[a, s]), set()).add(int(ids[pr]))
    if errs:
        raise SystemExit(f"ABORT: {len(errs)} prompts violate the word-span contract, e.g. {errs[:5]}")
    badc = {c: sorted(v)[:5] for c, v in r2by.items() if len(v) != 1}
    if badc:
        raise SystemExit(f"ABORT: R2 token id not constant within carrier(s) across the word items: {dict(list(badc.items())[:5])}")
    # reference carrier = slot 0: token span per item
    ref = {}
    for a, n in enumerate(nums):
        st, en = (int(x) for x in spans[a, 0])
        ids = be.encode(txt[a][0].replace("{N}", numwords.WORDS[n]))
        ref[str(n)] = dict(word=numwords.WORDS[n], n_tokens=en - st, ids=[int(t) for t in ids[st:en]], pieces=[be.decode_id(int(t)) for t in ids[st:en]])
    bos = be.encode("")
    return dict(positions=pos, spans=spans, r2_token_id={str(c): next(iter(v)) for c, v in sorted(r2by.items())}, r3_positions=None,
                bos_first=bool(len(bos) > 0), max_len=int(max(lens)), offsets=np.bincount((pos[:, :, 1] - pos[:, :, 0]).ravel()).tolist(),
                span_reference=dict(slot=int(slots[0]), per_item=ref), span_len_hist=np.bincount((spans[:, :, 1] - spans[:, :, 0]).ravel()).tolist())


def _digits_only(piece, first, merged_space_ok):
    """Span-token check for digit-split mode: pure digits; the first token may carry a leading space if the tokenizer merges it with the digit."""
    t = piece.lstrip(" \u2581\u0120") if (first and merged_space_ok) else piece
    return t.isdigit() and t.isascii()


def locate_digits(be, template, n, need_r2=True):
    """Digit-split mode: the number str(n) is a token SPAN of length >= 1. Returns (ids, start, last, r2 or None, space_in_span).
    Whitespace decision: if the space before {N} is its own token(s) in the full prompt (Llama/Olmo/Qwen/Gemma style), it belongs to the LEFT context and the
    span starts at the first digit token. If the tokenizer merges the space into the first digit token, that token is the span start (its decoded text may have a
    leading space) and space_in_span is True. Checks (ValueError otherwise): left context (with its trailing space where separable) is a token prefix of the
    full prompt; left + str(n) is a token prefix (exact span end); every span token decodes to digits only. R1 = last span token; R2 = last + 1."""
    pre = template.split("{N}", 1)[0]
    if any(ch.isdigit() for ch in pre):
        raise ValueError("digit in the left context")
    if not pre.endswith(" "):
        raise ValueError("the number slot must be preceded by a space")
    full = be.encode(template.replace("{N}", str(n)))
    stripped = be.encode(pre[:-1])
    spaced = be.encode(pre)
    space_in_span = False
    if len(spaced) > len(stripped) and full[:len(spaced)] == spaced:
        left = spaced                                   # space is its own token(s), left context
    elif full[:len(stripped)] == stripped:
        left, space_in_span = stripped, True            # space merged into the first number token
    else:
        raise ValueError("left context is not a token prefix of the full prompt")
    upto = be.encode(pre + str(n))
    if full[:len(upto)] != upto:
        raise ValueError("left context + number is not a token prefix of the full prompt (number merges with the following text)")
    start, last = len(left), len(upto) - 1
    if last < start:
        raise ValueError("empty number span")
    for k in range(start, last + 1):
        if not _digits_only(be.decode_id(int(full[k])), k == start, space_in_span):
            raise ValueError(f"span token {be.decode_id(int(full[k]))!r} is not digits only")
    r2 = last + 1
    if need_r2 and r2 >= len(full):
        raise ValueError("no token after the number span")
    return full, start, last, (r2 if need_r2 else None), space_in_span


def preflight_digits(be, nums, slots, txt, carrier, r3_templates=None):
    """Digit-split preflight over ALL prompts (no single-token requirement). positions (N,C,2) = (last digit token = R1, R2 token);
    num_spans (N,C,2) = (start, end exclusive); R2 token id constant within each carrier across all n; r3_positions = last digit token."""
    N, C = len(nums), len(slots)
    pos = np.zeros((N, C, 2), np.int16); spans = np.zeros((N, C, 2), np.int16)
    r2by, errs, lens, sp_in = {}, [], [], 0
    for a, n in enumerate(nums):
        for s in range(C):
            try:
                ids, st, la, pr, sis = locate_digits(be, txt[a][s], n)
            except ValueError as ex:
                errs.append((n, slots[s], str(ex)))
                continue
            pos[a, s] = (la, pr); spans[a, s] = (st, la + 1); lens.append(len(ids)); sp_in += int(sis)
            r2by.setdefault(int(carrier[a, s]), set()).add(int(ids[pr]))
    if errs:
        raise SystemExit(f"ABORT: {len(errs)} prompts violate the digit-span contract, e.g. {errs[:5]}")
    badc = {c: sorted(v)[:5] for c, v in r2by.items() if len(v) != 1}
    if badc:
        raise SystemExit(f"ABORT: R2 token id not constant within carrier(s) across n: {dict(list(badc.items())[:5])}")
    r3_pos = None
    if r3_templates:
        r3_pos = np.zeros((N, len(r3_templates)), np.int16)
        for a, n in enumerate(nums):
            for s, t in enumerate(r3_templates):
                try:
                    r3_pos[a, s] = locate_digits(be, t, n, need_r2=False)[2]
                except ValueError as ex:
                    raise SystemExit(f"ABORT: R3 prompt violates the digit-span contract (n={n}, template {s}): {ex}")
    ref = {}
    for a, n in enumerate(nums):
        st, en = (int(x) for x in spans[a, 0])
        ids = be.encode(txt[a][0].replace("{N}", str(n)))
        ref[str(n)] = dict(n_tokens=en - st, ids=[int(t) for t in ids[st:en]], pieces=[be.decode_id(int(t)) for t in ids[st:en]])
    bos = be.encode("")
    return dict(positions=pos, spans=spans, r2_token_id={str(c): next(iter(v)) for c, v in sorted(r2by.items())}, r3_positions=r3_pos,
                bos_first=bool(len(bos) > 0), max_len=int(max(lens)), offsets=np.bincount((pos[:, :, 1] - pos[:, :, 0]).ravel()).tolist(),
                span_reference=dict(slot=int(slots[0]), per_item=ref), span_len_hist=np.bincount((spans[:, :, 1] - spans[:, :, 0]).ravel()).tolist(),
                space_in_span_cells=sp_in)


def preflight(be, nums, slots, txt, r2_token, r2_offset, r3_templates=None, carrier=None):
    """Tokeniser-only pass over ALL prompts. Aborts (SystemExit) on any violation. Returns positions array and facts.
    R2 token id must be constant across all prompts with --r2-token; with --r2-offset it must be constant WITHIN each carrier id
    (crossed matched carriers have different tokens after N, e.g. '.' vs ' km'; PREREG 1.2, A14). carrier: (N,C) int array."""
    num_ids, bad = {}, []
    for n in nums:
        e = be.encode(str(n))
        # strip a leading BOS if the tokenizer adds one: compare with encode("") prefix
        bos = be.encode("")
        e = e[len(bos):] if e[:len(bos)] == bos else e
        if len(e) != 1:
            bad.append((n, e))
        else:
            num_ids[n] = e[0]
    if bad:
        raise SystemExit(f"ABORT: {len(bad)} items are not a single token, e.g. {bad[:5]}. Exclusions must be pre-registered; nothing extracted.")
    if len(set(num_ids.values())) != len(num_ids):
        raise SystemExit("ABORT: two numbers share a token id")
    r2_ids = None
    if r2_token is not None:
        bos = be.encode("")
        e = be.encode(r2_token)
        e = e[len(bos):] if e[:len(bos)] == bos else e
        if len(e) != 1:
            raise SystemExit(f"ABORT: R2 token {r2_token!r} is not a single token: {e}")
        r2_ids = {e[0]}
    elif r2_offset is None:
        raise SystemExit("ABORT: give --r2-token or --r2-offset")
    N, C = len(nums), len(slots)
    pos = np.zeros((N, C, 2), np.int16)
    r2seen, r2by, errs, lens = set(), {}, [], []
    for a, n in enumerate(nums):
        for s in range(C):
            try:
                ids, pn, pr = locate(be, txt[a][s], n, num_ids[n], r2_ids, r2_offset)
            except ValueError as ex:
                errs.append((n, slots[s], str(ex)))
                continue
            pos[a, s] = (pn, pr)
            r2seen.add(ids[pr]); lens.append(len(ids))
            if carrier is not None:
                r2by.setdefault(int(carrier[a, s]), set()).add(int(ids[pr]))
            if pr > pn and pr - pn > 40:
                errs.append((n, slots[s], "R2 more than 40 tokens after number"))
    if errs:
        raise SystemExit(f"ABORT: {len(errs)} prompts violate the position contract, e.g. {errs[:5]}")
    per_carrier = r2_token is None and carrier is not None
    if per_carrier:
        badc = {c: sorted(v)[:5] for c, v in r2by.items() if len(v) != 1}
        if badc:
            raise SystemExit(f"ABORT: R2 token id not constant within carrier(s): {dict(list(badc.items())[:5])}")
        r2_id = {str(c): next(iter(v)) for c, v in sorted(r2by.items())}
    elif len(r2seen) != 1:
        raise SystemExit(f"ABORT: R2 token id not constant across prompts: {sorted(r2seen)[:10]}")
    else:
        r2_id = int(next(iter(r2seen)))
    r3_pos = None
    if r3_templates:
        r3_pos = np.zeros((N, len(r3_templates)), np.int16)
        for a, n in enumerate(nums):
            for s, t in enumerate(r3_templates):
                ids, pn, _ = locate(be, t, n, num_ids[n], None, None)
                r3_pos[a, s] = pn
    bos = be.encode("")
    return dict(num_ids=[num_ids[n] for n in nums], positions=pos, r2_token_id=r2_id, r3_positions=r3_pos,
                bos_first=bool(len(bos) > 0), max_len=int(max(lens)), offsets=np.bincount((pos[:, :, 1] - pos[:, :, 0]).ravel().clip(0, 40)).tolist())


# ----------------------------------------------------------------------------------------------- main extraction
def make_arrays(root, shape, layers, readouts=("R1", "R2")):
    for r in readouts:
        os.makedirs(os.path.join(root, r), exist_ok=True)
        for l in layers:
            p = s1io.layer_path(root, r, l)
            if not os.path.exists(p):
                np.lib.format.open_memmap(p, mode="w+", dtype=np.float16, shape=shape).flush()


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["mlx", "fake", "torch"], required=True)
    ap.add_argument("--model", help="local model dir (mlx)")
    ap.add_argument("--fake-spec", help="json file or string (fake backend)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--contexts", required=True)
    ap.add_argument("--r3", help="json list of templates with {N}")
    ap.add_argument("--nums", default="1-999")
    ap.add_argument("--layers", default="default", help="'default' or comma list of hidden-state indices")
    ap.add_argument("--layers-per-band", type=int, default=4)
    ap.add_argument("--r2-token", default=None)
    ap.add_argument("--r2-offset", type=int, default=None)
    ap.add_argument("--chunk-items", type=int, default=20)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--topk", type=int, default=4096)
    ap.add_argument("--pilot-items", type=int, default=37)
    ap.add_argument("--max-seconds", type=float, default=None)
    ap.add_argument("--preflight-only", action="store_true")
    ap.add_argument("--skip-weight-sha", action="store_true")
    ap.add_argument("--no-selfcheck", action="store_true")
    ap.add_argument("--random-init", type=int, default=None, metavar="SEED", help="MLX only: replace all weights by the HF Llama init (D3), seeded; needs --mlx-dtype float32")
    ap.add_argument("--digit-split", action="store_true", help="digit-split tokenizers (Qwen2.5, Gemma-2): the number is a token SPAN; R1 = last digit token, R2 = first token after the span (--r2-offset 1), R3 cut after the last digit; no single-token requirement")
    ap.add_argument("--number-words", action="store_true", help="D2: insert the number WORD for each item; R2 only (first token after the word span); needs --r2-offset 1, no --r3")
    ap.add_argument("--mlx-dtype", choices=["float32", "bfloat16"], default="float32", help="MLX compute dtype (weights are bf16; float32 = exact upcast)")
    a = ap.parse_args(argv)
    t0 = time.time()
    root = a.out

    words = a.number_words
    digits = a.digit_split
    if digits and (words or a.r2_token is not None or a.r2_offset != 1):
        raise SystemExit("ABORT: --digit-split needs --r2-offset 1 (counted from the last digit token), no --r2-token, not combined with --number-words")
    if words and (a.r3 or a.r2_token is not None or a.r2_offset != 1):
        raise SystemExit("ABORT: --number-words reads R2 only: use --r2-offset 1 (counted from the last word token), no --r2-token, no --r3")
    if a.random_init is not None and a.backend != "mlx":
        raise SystemExit("ABORT: --random-init is implemented for --backend mlx only")
    if a.random_init is not None and a.mlx_dtype != "float32":
        raise SystemExit("ABORT: --random-init requires --mlx-dtype float32")
    os.makedirs(root, exist_ok=True)
    if a.backend == "fake":
        spec = json.load(open(a.fake_spec)) if os.path.exists(a.fake_spec) else json.loads(a.fake_spec)
        be = FakeBackend(spec)
    else:
        if a.backend == "torch":
            from backend_torch import TorchStreamBackend
            be = TorchStreamBackend(a.model)
        else:
            be = MLXBackend(a.model, dtype=a.mlx_dtype, random_init=a.random_init)
        if not a.no_selfcheck:
            log("selfcheck max|dlogit| =", be.selfcheck())
    if words and a.nums == "1-999":
        nums = list(numwords.WORD_ITEMS)
    elif "," in a.nums:                                   # explicit list, e.g. 7,42,99
        nums = [int(x) for x in a.nums.split(",")]
    else:
        lo, hi = (int(x) for x in a.nums.split("-"))
        nums = list(range(lo, hi + 1))
    rows = load_contexts(a.contexts)
    slots, txt, carrier, cid = build_index(rows, nums)
    r3t = json.load(open(a.r3)) if a.r3 else None
    if words:
        pf = preflight_words(be, nums, slots, txt, carrier)
        wr = {(r["n"], r["slot"]): r.get("word") for r in rows if r["n"] in set(nums)}
        if any(w is not None and w != numwords.WORDS[n] for (n, _), w in wr.items()):
            raise SystemExit("ABORT: 'word' field in the contexts file disagrees with numwords.WORDS")
        log("preflight OK (number words): items", len(nums), "contexts", len(slots), "span length hist", pf["span_len_hist"], "max prompt len", pf["max_len"])
    elif digits:
        pf = preflight_digits(be, nums, slots, txt, carrier, r3t)
        log("preflight OK (digit-split): items", len(nums), "contexts", len(slots), "span length hist", pf["span_len_hist"], "max prompt len", pf["max_len"])
    else:
        pf = preflight(be, nums, slots, txt, a.r2_token, a.r2_offset, r3t, carrier=carrier)
        log("preflight OK: items", len(nums), "contexts", len(slots), "R2 token id", pf["r2_token_id"], "max prompt len", pf["max_len"])
    last = be.n_hidden - 1
    layers = s1io.default_layers(last, a.layers_per_band) if a.layers == "default" else [int(x) for x in a.layers.split(",")]
    prov = be.provenance(hash_weights=not a.skip_weight_sha)
    meta = dict(format_version=s1io.FORMAT_VERSION, **prov, n_items=len(nums), n_ctx=len(slots), d=be.d, n_hidden=be.n_hidden, last_layer=last,
                layers=layers, bands=s1io.bands_from_layers(layers, last), band_definition=dict(early=[1, s1io.band_bounds(last)[0]], late=[s1io.band_bounds(last)[1], last]), layer_mapping=s1io.layer_mapping(last),
                hidden_state_convention="h[0]=embedding output; h[l]=residual stream after block l, before final norm",
                r2_token=a.r2_token, r2_offset=a.r2_offset, r2_token_id=pf["r2_token_id"], bos_first=pf["bos_first"],
                r2_offset_hist=pf["offsets"], contexts_sha=s1io.sha256_file(a.contexts), r3_sha=s1io.sha256_file(a.r3) if a.r3 else None,
                batch=a.batch, chunk_items=a.chunk_items, dtype="float16", n_r3=len(r3t) if r3t else 0, topk=a.topk, extract_version=1)
    if words:
        meta.update(number_words=True, number_words_list={str(n): numwords.WORDS[n] for n in nums}, readouts_stored=["R2"],
                    positions_note="positions.npy[...,0] = LAST token of the word span (R1 is not read, unused); [...,1] = R2 token (first token after the span); word_spans.npy = (start, end exclusive)",
                    word_span_reference=pf["span_reference"], word_span_len_hist=pf["span_len_hist"])
    if digits:
        meta.update(digit_split=True, num_span_reference=pf["span_reference"], num_span_len_hist=pf["span_len_hist"],
                    num_span_space_merged_cells=pf["space_in_span_cells"],
                    positions_note="positions.npy[...,0] = R1 = LAST digit token of the number span; [...,1] = R2 = first token after the span; num_spans.npy = (start, end exclusive); "
                                   "a space that is its own token belongs to the left context (not the span); R3 prompts are cut after the last digit token")
    prog_path = os.path.join(root, "progress.json")
    if os.path.exists(prog_path):
        old = s1io.load_meta(root)
        for k in ("model_sha", "tokenizer_sha", "contexts_sha", "layers", "n_items", "n_ctx", "d", "r3_sha", "batch", "chunk_items", "topk", "number_words", "digit_split"):
            if old.get(k) != meta.get(k) and not (k in ("number_words", "digit_split") and not old.get(k) and not meta.get(k)):
                raise SystemExit(f"ABORT: resume mismatch on {k}: {old.get(k)} vs {meta.get(k)}")
        prog = json.load(open(prog_path))
    else:
        s1io.atomic_json(os.path.join(root, "meta.json"), meta)
        np.save(os.path.join(root, "items.npy"), np.array(nums, np.int32))
        np.save(os.path.join(root, "carrier_ids.npy"), carrier)
        np.save(os.path.join(root, "positions.npy"), pf["positions"])
        if words:
            np.save(os.path.join(root, "word_spans.npy"), pf["spans"])
        if digits:
            np.save(os.path.join(root, "num_spans.npy"), pf["spans"])
        json.dump(dict(slots=slots, context_ids=cid), open(os.path.join(root, "context_ids.json"), "w"))
        prog = dict(done_chunks=[], r3_vocab=False, r3_done_chunks=[], complete=False)
        s1io.atomic_json(prog_path, prog)
    if a.preflight_only:
        log("preflight-only: wrote meta/items/carriers/positions")
        return 0
    N, C, d = len(nums), len(slots), be.d
    readouts = ("R2",) if words else ("R1", "R2")
    make_arrays(root, (N, C, d), layers, readouts)

    def out_of_time(est):
        return a.max_seconds is not None and (time.time() - t0) + est > a.max_seconds

    # ---- R1 / R2
    ci = a.chunk_items
    chunks = [list(range(s, min(N, s + ci))) for s in range(0, N, ci)]
    maps = {r: {l: s1io.open_layer(root, r, l, "r+") for l in layers} for r in readouts}
    est = 0.0
    for k, items in enumerate(chunks):
        if k in prog["done_chunks"]:
            continue
        if out_of_time(est):
            log("max-seconds reached; stopping before chunk", k); return EXIT_INCOMPLETE
        tc = time.time()
        jobs = [(i, s) for i in items for s in range(C)]
        for b0 in range(0, len(jobs), a.batch):
            jb = jobs[b0:b0 + a.batch]
            ids_l, pos_l = [], []
            for (i, s) in jb:
                pn, pr = (int(x) for x in pf["positions"][i, s])
                ids = be.encode(txt[i][s].replace("{N}", numwords.WORDS[nums[i]] if words else str(nums[i])))
                ids_l.append(ids[:pr + 1]); pos_l.append([pr] if words else [pn, pr])
            H, _ = be.forward(ids_l, pos_l, layers)
            for q, (i, s) in enumerate(jb):
                for li, l in enumerate(layers):
                    if not words:
                        maps["R1"][l][i, s] = H[q, 0, li].astype(np.float16)
                    maps["R2"][l][i, s] = H[q, -1, li].astype(np.float16)
        for r in maps.values():
            for m in r.values():
                m.flush()
        prog["done_chunks"].append(k); s1io.atomic_json(prog_path, prog)
        est = max(est, time.time() - tc)
        log(f"chunk {k + 1}/{len(chunks)} items {items[0] + 1}-{items[-1] + 1} {time.time() - tc:.1f}s")

    if "layer_stats" not in s1io.load_meta(root):
        write_layer_stats(root, layers, N, C, d, readouts)
        log("layer stats (mean norm, variance spectrum) written to meta.json")

    # ---- R3
    if r3t:
        rc = _run_r3(be, a, root, nums, r3t, pf, prog, prog_path, t0, out_of_time)
        if rc:
            return rc
    prog["complete"] = True
    s1io.atomic_json(prog_path, prog)
    log("complete", round(time.time() - t0, 1), "s")
    return 0


def layer_stats(root, layers, N, C, d, block=100, readouts=("R1", "R2")):
    """Per-layer, per-readout scale statistics from the stored (float16) states (Fable M4.3). Streams in item blocks.
    mean_norm = mean over all item x context cells of ||h||; var = per-dimension variance over all item x context cells (the TOTAL variance, not
    noise variance), the quantity used by the scale-dominant-dimension sensitivity analysis (analyze.py --std-dims).
    Returns (summary dict for meta.json, dict of full spectra for layer_stats.npz)."""
    summ, full = {}, {}
    for r in readouts:
        for l in layers:
            H = s1io.open_layer(root, r, l)
            s1 = np.zeros(d, np.float64); s2 = np.zeros(d, np.float64); nrm = 0.0
            for a0 in range(0, N, block):
                x = np.asarray(H[a0:a0 + block], dtype=np.float64).reshape(-1, d)
                s1 += x.sum(0); s2 += (x ** 2).sum(0); nrm += float(np.linalg.norm(x, axis=1).sum())
            m = N * C
            var = np.maximum(s2 / m - (s1 / m) ** 2, 0.0)
            v = np.sort(var)[::-1]; tot = float(v.sum())
            qs = [0, 1, 5, 25, 50, 75, 95, 99, 100]
            summ[f"{r}/L{l}"] = dict(
                mean_norm=nrm / m, mean_sq_norm=float(s2.sum() / m), total_variance=tot,
                top_var=[float(x) for x in v[:32]], top_dims=[int(x) for x in np.argsort(-var)[:8]],
                var_quantiles=dict(zip(map(str, qs), [float(x) for x in np.percentile(var, qs)])),
                top1_share=float(v[0] / tot) if tot > 0 else None, top3_share=float(v[:3].sum() / tot) if tot > 0 else None,
                participation_ratio=float(tot ** 2 / (v ** 2).sum()) if tot > 0 else None)
            full[f"{r}_L{l}_var"] = var.astype(np.float32)
    return summ, full


def write_layer_stats(root, layers, N, C, d, readouts=("R1", "R2")):
    summ, full = layer_stats(root, layers, N, C, d, readouts=readouts)
    np.savez_compressed(os.path.join(root, "layer_stats.npz"), **full)
    meta = s1io.load_meta(root)
    meta["layer_stats"] = summ
    meta["layer_stats_note"] = "per-layer mean norm and per-dimension TOTAL variance spectrum (summary here; full vectors in layer_stats.npz); computed from the stored float16 states after the pass"
    s1io.atomic_json(os.path.join(root, "meta.json"), meta)
    return summ


def _r3_ids(be, nums, templates, i, s, pn):
    ids = be.encode(templates[s].replace("{N}", str(nums[i])))
    return ids[:pn + 1], pn


def _lp_subset(LP, vocab_ids):
    """(B,V) log-probs -> (B,K+1): kept tokens plus an 'other' bucket log(1 - sum p_kept), rows normalised."""
    sub = LP[:, vocab_ids].astype(np.float64)
    m = sub.max(1, keepdims=True)
    lse = m[:, 0] + np.log(np.exp(sub - m).sum(1))
    other = np.log(np.maximum(-np.expm1(np.minimum(lse, -1e-12)), 1e-12))
    return np.concatenate([sub, other[:, None]], 1).astype(np.float32), np.exp(other)


def _run_r3(be, a, root, nums, templates, pf, prog, prog_path, t0, out_of_time):
    N, C3, K = len(nums), len(templates), a.topk
    vpath = os.path.join(root, "R3_vocab_ids.npy")
    if not prog["r3_vocab"]:
        # pilot: evenly spaced items x all carriers; keep the K tokens with the largest mean probability. Fixed before the main pass.
        pil = sorted(set(np.linspace(0, N - 1, a.pilot_items).round().astype(int).tolist()))
        acc = None; cnt = 0
        jobs = [(i, s) for i in pil for s in range(C3)]
        for b0 in range(0, len(jobs), a.batch):
            jb = jobs[b0:b0 + a.batch]
            ids_l, pos_l = [], []
            for (i, s) in jb:
                ids, pn = _r3_ids(be, nums, templates, i, s, int(pf["r3_positions"][i, s]))
                ids_l.append(ids); pos_l.append([pn])
            _, LP = be.forward(ids_l, pos_l, [], logprob_pos=[p[0] for p in pos_l])
            P = np.exp(LP.astype(np.float64)).sum(0)
            acc = P if acc is None else acc + P
            cnt += len(jb)
        vocab_ids = np.sort(np.argsort(-acc, kind="stable")[:K]).astype(np.int32)
        np.save(vpath, vocab_ids)
        prog["r3_vocab"] = True; s1io.atomic_json(prog_path, prog)
        log("R3 vocabulary fixed from pilot:", len(vocab_ids), "tokens; mean pilot mass kept", float(acc[vocab_ids].sum() / cnt))
    vocab_ids = np.load(vpath)
    fpath = os.path.join(root, "R3_format_mask.npy")
    if not os.path.exists(fpath):
        # Fable minor 2: tokens that continue/finish the number (digit-initial: 1000 = "100"+"0"; "," + 3 digits = thousands group). Flagged here so
        # analyze.py can report R3 mass on them and SKL with them removed and renormalised. Decided from the decoded token string only.
        dec = [be.decode_id(int(i)).lstrip() for i in vocab_ids]
        np.save(fpath, np.array([(t[:1].isdigit() or t[:1] == ",") for t in dec], dtype=bool))
    p = os.path.join(root, "R3_logp.npy")
    if not os.path.exists(p):
        np.lib.format.open_memmap(p, mode="w+", dtype=np.float32, shape=(N, C3, len(vocab_ids) + 1)).flush()
        np.lib.format.open_memmap(os.path.join(root, "R3_other_mass.npy"), mode="w+", dtype=np.float32, shape=(N, C3)).flush()
    M = np.load(p, mmap_mode="r+"); O = np.load(os.path.join(root, "R3_other_mass.npy"), mmap_mode="r+")
    ci = a.chunk_items
    chunks = [list(range(s, min(N, s + ci))) for s in range(0, N, ci)]
    est = 0.0
    for k, items in enumerate(chunks):
        if k in prog["r3_done_chunks"]:
            continue
        if out_of_time(est):
            log("max-seconds reached; stopping R3 before chunk", k); return EXIT_INCOMPLETE
        tc = time.time()
        jobs = [(i, s) for i in items for s in range(C3)]
        for b0 in range(0, len(jobs), a.batch):
            jb = jobs[b0:b0 + a.batch]
            ids_l, pos_l = [], []
            for (i, s) in jb:
                ids, pn = _r3_ids(be, nums, templates, i, s, int(pf["r3_positions"][i, s]))
                ids_l.append(ids); pos_l.append([pn])
            _, LP = be.forward(ids_l, pos_l, [], logprob_pos=[p_[0] for p_ in pos_l])
            sub, om = _lp_subset(LP, vocab_ids)
            for q, (i, s) in enumerate(jb):
                M[i, s] = sub[q]; O[i, s] = om[q]
        M.flush(); O.flush()
        prog["r3_done_chunks"].append(k); s1io.atomic_json(prog_path, prog)
        est = max(est, time.time() - tc)
        log(f"R3 chunk {k + 1}/{len(chunks)} {time.time() - tc:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
