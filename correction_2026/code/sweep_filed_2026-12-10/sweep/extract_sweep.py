#!/usr/bin/env python
"""Sweep extractor: study1/extract_mlx.py (FINAL, unchanged) with the architectures of the sweep added by a subclass of its MLXBackend.
Everything else (preflight, chunking, resume, file format, R1/R2 readouts, layer stats, --digit-split, --random-init plumbing) is the Study 1 code path.

Architectures (config `model_type`)           manual layer loop
  llama (Llama-3.x, Falcon3)                  as Study 1 (verified there for Llama); Falcon3 = LlamaForCausalLM with head_dim 256
  olmo2 (OLMo-2)                              model.model.{embed_tokens, layers, norm}; post-norm lives inside the library block
  olmo3                                       as Study 1
  qwen2                                       as Study 1
  phi3 (Phi-4-mini, Phi-4)                    model.model.{embed_tokens, layers, norm}; fused qkv / gate_up inside the block
  granite (Granite 4.1; config model_type "granite", see scale_plan/v03/granite/*.config.json)
                                              h0 = embed_tokens(x) * embedding_multiplier; blocks apply residual_multiplier and attention_multiplier
                                              themselves; logits = lm(norm(h)) / logits_scaling
  gpt_neox (Pythia)                           model.model.{embed_in, h, final_layer_norm, embed_out}; parallel attention inside the block; final LayerNorm
Hidden-state convention unchanged: h[0] = embedding output (after the Granite multiplier), h[l] = residual stream after block l, before the final norm.

selfcheck (run automatically, `--no-selfcheck` is refused): (a) final logits of the manual loop vs the library forward, max |dlogit| <= 1e-4 for float32
compute (the registered gate, plan 3.3/9.3; Study 1 code used 0.5 for bf16, kept for bf16 compute); (b) per-layer: every block output captured from the library's
own forward (wrapping each block) vs the manual loop's h[l], and the first block's input vs h[0]; max |dh| <= 1e-4 * max(1, max|h|). Both numbers go into meta.json
(`selfcheck`). Exit code 4 if it fails (the model is excluded, plan 9.3 v0.6).

Extra flags (translated to Study 1 flags before main runs): --layers table:TAG (explicit list from the filed table, sweep/layer_table.json), --layers all
(1..L, all-layer extraction of the <= 3B models). Layers of a 16- or 12-block model cannot use `--layers default` (R0 raises); use table:TAG.
Run: python -I extract_sweep.py --backend mlx --model DIR --mlx-dtype float32 --out OUT --contexts C.jsonl --r2-offset 1 --layers table:TAG [...]"""
from __future__ import annotations
import json, os, sys
for _v in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"): os.environ.pop(_v, None)       # every entry point that imports this module (extractor, padded probe, tiny tests, hand runs): no token, no Hub
os.environ.update(HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")     # (every load is from a local directory)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "study1"))
import numpy as np
import extract_mlx as EM
import s1io, randinit_plan_sweep as RPS
import layer_table

NEW_TYPES = {"olmo2": "model.model.{embed_tokens,layers,norm}", "phi3": "model.model.{embed_tokens,layers,norm}",
             "granite": "embedding_multiplier / logits_scaling in the loop; residual and attention multipliers inside the block",
             "gpt_neox": "model.model.{embed_in,h,final_layer_norm,embed_out}"}
EM.SUPPORTED_MODEL_TYPES.update({k: f"sweep extractor: {v}" for k, v in NEW_TYPES.items()})   # in-process only: study1/extract_mlx.py on disk is unchanged
TOL_LOGIT_F32, TOL_LOGIT_BF16, TOL_H = 1e-4, 0.5, 1e-4
EXIT_SELFCHECK = 4


CUSTOM_CODE_KEYS = ("model_file", "auto_map", "custom_pipelines", "trust_remote_code", "code_revision")      # mlx_lm.load_model executes the file named by `model_file`; HF configs name code via `auto_map`


def refuse_custom_code(path):
    """Before ANY load: a config.json (or tokenizer_config.json) that names code to execute is refused. No trust_remote_code is ever passed to a loader."""
    for f in ("config.json", "tokenizer_config.json"):
        fp = os.path.join(path, f)
        if not os.path.exists(fp): continue
        def walk(o, where):
            if isinstance(o, dict):
                for k, v in o.items():
                    if k in CUSTOM_CODE_KEYS: raise SystemExit(f"ABORT: {fp} contains the custom-code key {k!r} ({where}); loading would execute or fetch code; refused")
                    walk(v, where + "/" + k)
        walk(json.load(open(fp)), "")
        if f == "config.json" and any(str(v).endswith(".py") for v in json.load(open(fp)).values() if isinstance(v, str)): raise SystemExit(f"ABORT: {fp} names a .py file; refused")


class SelfcheckError(RuntimeError):
    pass


class SweepMLXBackend(EM.MLXBackend):
    """MLXBackend for all architectures of the sweep. Does not call the parent __init__ (it assumes model.model.embed_tokens / .layers)."""

    def __init__(self, path, dtype=None, random_init=None):
        import mlx.core as mx
        from mlx_lm import load
        self.mx, self.path = mx, path
        refuse_custom_code(path)
        self.model_type = EM.check_model_type(path)
        import glob
        if random_init is not None and not glob.glob(os.path.join(path, "*.safetensors")):
            # config-only random init: no weights are read (none are needed: every parameter is replaced). Weight-free directories are refused for normal runs.
            from pathlib import Path
            from mlx_lm.utils import _get_classes, load_tokenizer
            cfg = json.load(open(os.path.join(path, "config.json"))); cls, args_cls = _get_classes(cfg)
            self.model = cls(args_cls.from_dict(cfg)); self.tok = load_tokenizer(Path(path), {"trust_remote_code": False}); self.config_only = True
        else:
            if not glob.glob(os.path.join(path, "*.safetensors")): raise SystemExit(f"ABORT: {path} holds no *.safetensors (mlx_lm.load would try the Hub); not loading")
            self.model, self.tok = load(path, tokenizer_config={"trust_remote_code": False}); self.config_only = False
        self._init_canonical_tokenizer(path)
        self.compute_dtype = dtype or "bfloat16"
        self.random_init = None
        self._selfcheck = None
        if random_init is not None:
            if self.compute_dtype != "float32": raise ValueError("--random-init requires --mlx-dtype float32")
            self.apply_random_init(random_init)
        elif self.compute_dtype == "float32":
            self.model.set_dtype(mx.float32)
        elif self.compute_dtype != "bfloat16":
            raise ValueError(f"unsupported MLX compute dtype {dtype!r}")
        self.inner = self.model.model
        a = self.model.args
        self.emb_mult = float(getattr(a, "embedding_multiplier", 1.0)) if self.model_type == "granite" else 1.0
        self.logit_div = float(getattr(a, "logits_scaling", 1.0)) if self.model_type == "granite" else 1.0
        if self.model_type == "gpt_neox":
            self.embed, self.blocks, self.final_norm = self.inner.embed_in, self.inner.h, self.inner.final_layer_norm
        else:
            self.embed, self.blocks, self.final_norm = self.inner.embed_tokens, self.inner.layers, self.inner.norm
        self.n_blocks = len(self.blocks)
        if any(getattr(b, "use_sliding", False) for b in self.blocks):
            raise SystemExit("ABORT: sliding-window blocks in a llama-type model: the manual loop passes one causal mask; not supported")
        cfgj = json.load(open(os.path.join(path, "config.json")))
        self.sliding_window = int(cfgj["sliding_window"]) if cfgj.get("sliding_window") and "sliding_attention" in (cfgj.get("layer_types") or []) else None   # Olmo-3
        self.n_hidden = self.n_blocks + 1
        self.d = int(a.hidden_size)
        self.vocab = int(getattr(a, "vocab_size", 0))
        self.model.eval() if hasattr(self.model, "eval") else None

    # ---- manual loop
    def _embed(self, x):
        h = self.embed(x)
        return h * self.emb_mult if self.emb_mult != 1.0 else h

    def _run(self, batch_ids, keep):
        mx = self.mx
        T = max(len(x) for x in batch_ids)
        pad = np.zeros((len(batch_ids), T), np.int32)
        for b, x in enumerate(batch_ids): pad[b, :len(x)] = x
        if self.sliding_window is not None and T > self.sliding_window:
            raise SystemExit(f"ABORT: prompt of {T} tokens exceeds the sliding window {self.sliding_window}; the manual loop's single causal mask would be wrong")
        h = self._embed(mx.array(pad))
        from mlx_lm.models.base import create_attention_mask
        mask = create_attention_mask(h, None)
        states = {0: h} if 0 in keep else {}
        for i, layer in enumerate(self.blocks, 1):
            h = layer(h, mask, None)
            if i in keep: states[i] = h
        return states, h

    def _logits(self, h):
        h = self.final_norm(h)
        if self.model_type == "gpt_neox": lg = self.inner.embed_out(h)
        elif hasattr(self.model, "lm_head"): lg = self.model.lm_head(h)
        else: lg = self.embed.as_linear(h)
        return lg / self.logit_div if self.logit_div != 1.0 else lg

    # ---- selfcheck
    def _library_states(self, ids):
        """Block outputs (and the first block's input) captured from the LIBRARY forward by wrapping the block objects for one call."""
        mx = self.mx; rec = {}
        class Spy:
            def __init__(s, inner, i): s.inner, s.i = inner, i
            def __getattr__(s, name): return getattr(s.inner, name)          # e.g. Llama blocks expose use_sliding
            def __call__(s, x, *a, **k):
                if s.i == 1: rec[0] = x
                out = s.inner(x, *a, **k); rec[s.i] = out; return out
        orig = list(self.blocks)
        for i, b in enumerate(orig, 1): self.blocks[i - 1] = Spy(b, i)
        try:
            lg = self.model(mx.array([ids]))
            mx.eval(lg, *rec.values())
        finally:
            for i, b in enumerate(orig, 1): self.blocks[i - 1] = b
        return lg, rec

    def selfcheck(self, text="The meeting had about 120 people . The"):
        mx = self.mx
        ids = self.encode(text)
        lib_lg, lib = self._library_states(ids)
        states, hlast = self._run([ids], set(range(self.n_hidden)))
        mine = np.array(self._logits(hlast).astype(mx.float32))[0, -1]
        ref = np.array(lib_lg.astype(mx.float32))[0, -1]
        e_logit = float(np.max(np.abs(mine - ref)))
        e_h = 0.0
        for l in range(self.n_hidden):
            a = np.array(states[l].astype(mx.float32)); b = np.array(lib[l].astype(mx.float32))
            e_h = max(e_h, float(np.max(np.abs(a - b))) / max(1.0, float(np.max(np.abs(b)))))
        tol = TOL_LOGIT_F32 if self.compute_dtype == "float32" else TOL_LOGIT_BF16
        self._selfcheck = dict(max_abs_dlogit=e_logit, max_rel_dh=e_h, tol_logit=tol, tol_h=TOL_H, n_states=self.n_hidden, model_type=self.model_type,
                               compute_dtype=self.compute_dtype, text=text, n_tokens=len(ids))
        if not (np.isfinite(e_logit) and np.isfinite(e_h)) or e_logit > tol or e_h > (TOL_H if self.compute_dtype == "float32" else 1e-1):
            raise SelfcheckError(f"manual layer loop disagrees with the library forward: max |dlogit| = {e_logit} (tol {tol}), max rel |dh| = {e_h}; do NOT extract")
        return e_logit

    # ---- canonical tokenisation (reference-check finding: OLMo-2's tokenizer_config.json names tokenizer_class GPT2Tokenizer, and transformers 5.9 (the Studio's, used by mlx_lm) then REBUILDS the tokenizer
    # from vocab and merges with the generic GPT-2 pre-tokenizer instead of the dolma2 regex in tokenizer.json: 1000 -> '1','000' and '-page' -> '-','page'. transformers 5.14 and the tokenizers library read
    # tokenizer.json faithfully.) The extractor therefore encodes with the `tokenizers` library directly on the hash-verified tokenizer.json, whatever the transformers version.
    PROBES = ("The 1-page report was late.", "Her score on the test was 1000 out of 1000.", "It cost 12345 dollars, or 7 cents.", "He said: 'no' - twice. 100% sure")

    def _init_canonical_tokenizer(self, path):
        import tokenizers
        tj = os.path.join(path, "tokenizer.json")
        if not os.path.exists(tj): raise SystemExit(f"ABORT: {path} has no tokenizer.json: canonical tokenisation (tokenizers.Tokenizer.from_file) is not possible")
        self._canon = tokenizers.Tokenizer.from_file(tj)
        lib_diff = [t for t in self.PROBES if list(self.tok.encode(t)) != self._canon.encode(t).ids]
        self._tokenization = dict(source="tokenizers.Tokenizer.from_file(tokenizer.json)", tokenizers_version=tokenizers.__version__, tokenizer_json_sha256=s1io.sha256_file(tj),
                                  library_tokenizer_differs_on_probes=len(lib_diff), probes=len(self.PROBES),
                                  note="extractor ids = the tokenizers library on tokenizer.json (the trained tokenizer); mlx_lm's tokenizer is not used for ids")
        if lib_diff: print(f"NOTE: mlx_lm's tokenizer differs from the canonical tokenisation on {len(lib_diff)} of {len(self.PROBES)} probes; canonical ids are used", file=sys.stderr)

    def encode(self, text):
        return list(self._canon.encode(text).ids)      # adds BOS only if tokenizer.json's post-processor does (recorded in meta as bos_first)

    def provenance(self, hash_weights=True):
        p = super().provenance(hash_weights)
        p["tokenization"] = self._tokenization
        p["selfcheck"] = self._selfcheck
        ri = self.random_init
        if ri is not None and "pad_row" in ri:      # v2 scheme: the keys conformance_check.check_meta_randinit compares with the filed table (super().provenance builds random_init from a fixed key list)
            p["random_init"].update(pad_row=ri["pad_row"], model_type=ri["model_type"])
        p["sweep_extractor"] = dict(file="sweep/extract_sweep.py", model_type=self.model_type, emb_mult=self.emb_mult, logit_div=self.logit_div)
        return p

    # ---- random init (new architectures; Llama keeps the Study 1 scheme via the parent)
    def apply_random_init(self, seed):
        mx = self.mx
        if self.model_type == "llama": return super().apply_random_init(seed)
        cfg = RPS.read_init_config_v2(self.path)
        def zero_row(a, r):
            m = mx.arange(a.shape[0]) == r
            return mx.where(m[:, None], mx.zeros_like(a), a)
        ops = dict(is_array=lambda v: isinstance(v, mx.array), shape=lambda a: a.shape, dtype_str=lambda a: str(a.dtype).replace("mlx.core.", ""),
                   keys=lambda sd, n: list(mx.random.split(mx.random.key(int(sd)), n)),
                   normal=lambda shp, std, k: mx.random.normal(shape=shp, dtype=mx.float32, scale=std, key=k), full=lambda shp, v: mx.full(shp, v, dtype=mx.float32),
                   stats=lambda a: (int(a.size), float(mx.mean(a)), float(mx.std(a))), commit=lambda a: mx.eval(a), zero_row=zero_row)
        summ = RPS.run_random_init_v2(self.model.named_modules(), cfg, seed, ops)
        left = {k: str(v.dtype) for k, v in __import__("mlx.utils", fromlist=["tree_flatten"]).tree_flatten(self.model.parameters()) if v.dtype != mx.float32}
        if left: raise RuntimeError(f"parameters not float32 after random init: {list(left.items())[:5]}")
        pad = summ.pop("_pad_row")
        self.random_init = dict(seed=int(seed), scheme=RPS.SCHEME_V2, initializer_range=cfg["initializer_range"], tie_word_embeddings=cfg["tie_word_embeddings"],
                                config_sha256=cfg["config_sha256"], summary=summ, pad_row=pad, model_type=cfg["model_type"])
        for cat, c in sorted(summ.items()):
            EM.log(f"random-init[{seed}] {cat}: {c['n_tensors']} tensors, {c['n_elements']} elements, mean {c['empirical_mean']:.6f}, std {c['empirical_std']:.6f} (expected {c['expected_std']})")
        return summ


_orig_layer_mapping = s1io.layer_mapping

def _layer_mapping_sweep(last):
    """study1/extract_mlx.py calls s1io.layer_mapping(last) for meta even when --layers is explicit; for last = 12 and 16 the registered rule R0 raises there (plan 3.3), which
    would abort every extraction of Llama-3.2-1B, OLMo-2-0425-1B, pythia-1b and pythia-160m. In the sweep the mapping is the FILED table (R0, or the fallback RD where R0 raises)."""
    try:
        return _orig_layer_mapping(last)
    except ValueError:
        r = layer_table.rd(last)
        return dict(reference_depth=s1io.REF_DEPTH, reference_layers=s1io.REF_LAYERS, relative_depth=[l / s1io.REF_DEPTH for l in s1io.REF_LAYERS], mapped_layers=r,
                    model_last_layer=last, rule="RD fallback (R0 raises for this depth; plan 3.3, sweep/layer_table.json)")

s1io.layer_mapping = _layer_mapping_sweep


def _patch_gpt_neox_gelu():
    """Reference check finding (refcheck/results): mlx_lm's GPT-NeoX MLP uses the tanh-approximate GELU (`nn.gelu_approx`), the Pythia config says hidden_act = "gelu" (exact, erf) as transformers implements it;
    the difference is about 5e-4 relative in the hidden states. In-process patch to the exact GELU when the config says "gelu" (the model module is the library's; nothing on disk changes)."""
    import mlx.nn as nn
    from mlx_lm.models import gpt_neox as G
    if getattr(G.MLP, "_sweep_exact_gelu", False): return
    def call(self, x): return self.dense_4h_to_h(nn.gelu(self.dense_h_to_4h(x)))
    G.MLP.__call__ = call; G.MLP._sweep_exact_gelu = True
try: _patch_gpt_neox_gelu()
except ImportError: pass                         # no MLX (WSL test environment): nothing to patch


def _patch_su_rope_short_factor():
    """Reference check finding (refcheck/results): mlx_lm's SuScaledRoPE (Phi-3 / Phi-4-mini, rope type longrope) always uses long_factor; transformers uses short_factor for sequences up to
    original_max_position_embeddings (4096 for Phi-4-mini; every prompt here has under 60 tokens), which gives hidden-state differences of order 0.1-0.2 relative. In-process patch: the frequencies use short_factor.
    The registered extraction never exceeds 4096 positions (asserted in the reference check by prompt length)."""
    import mlx.core as mx
    from mlx_lm.models import rope_utils as RU
    if getattr(RU.SuScaledRoPE, "_sweep_short_factor", False): return
    orig = RU.SuScaledRoPE.__init__
    def init(self, dims, base=10000.0, max_position_embeddings=131072, original_max_position_embeddings=4096, short_factor=1.0, long_factor=1.0, short_mscale=None, long_mscale=None):
        orig(self, dims, base, max_position_embeddings, original_max_position_embeddings, short_factor, long_factor, short_mscale, long_mscale)
        self._freqs = mx.array(short_factor, dtype=mx.float32) * (base ** (mx.arange(0, dims, 2, dtype=mx.float32) / dims))
    RU.SuScaledRoPE.__init__ = init; RU.SuScaledRoPE._sweep_short_factor = True
try: _patch_su_rope_short_factor()
except ImportError: pass


def _translate_layers(argv):
    """--layers table:TAG | all  ->  --layers 1,2,.. (Study 1 flag). Needs --model (for L) when 'all'."""
    argv = list(argv)
    if "--no-selfcheck" in argv: raise SystemExit("ABORT: --no-selfcheck is refused by the sweep extractor")
    if "--layers" in argv:
        i = argv.index("--layers"); v = argv[i + 1]
        if v.startswith("table:"):
            e = layer_table.entry(v[6:]); argv[i + 1] = ",".join(str(x) for x in e["layers"])
        elif v == "all":
            m = argv[argv.index("--model") + 1]; L = int(json.load(open(os.path.join(m, "config.json")))["num_hidden_layers"])
            argv[i + 1] = ",".join(str(x) for x in range(1, L + 1))
    return argv


class _NPFloat32Storage:
    """Stand-in for the `np` name inside study1/extract_mlx.py (in-process only; the FINAL file on disk is untouched) that maps float16 to float32: the state files are then created and written as float32
    (`make_arrays`, and the `.astype(np.float16)` of the writes). Used only with --store-fp32 (registration section 4: fallback when the fp16 storage gate fails)."""
    def __getattr__(self, name): return np.float32 if name == "float16" else getattr(np, name)


def main(argv=None):
    argv = _translate_layers(sys.argv[1:] if argv is None else argv)
    store32 = "--store-fp32" in argv
    if store32:
        argv = [x for x in argv if x != "--store-fp32"]; EM.np = _NPFloat32Storage()
    EM.MLXBackend = SweepMLXBackend              # extract_mlx.main looks the class up in its module globals
    try:
        rc = EM.main(argv)
    except SelfcheckError as e:
        print("SELFCHECK FAILED:", e, file=sys.stderr); return EXIT_SELFCHECK
    finally:
        if store32: EM.np = np
    if store32:                                  # meta.json said float16 (study1 code path); record what was stored
        mp = os.path.join(argv[argv.index("--out") + 1], "meta.json"); m = json.load(open(mp))
        m.update(dtype="float32", states_stored_dtype="float32", states_computed_then_cast="state -> float32 (stored as float32, no cast to float16)",
                 fp32_storage=dict(reason="fp16 storage gate failed (a value non-finite or above 6e4 in float16); same format otherwise (registration section 4)"))
        json.dump(m, open(mp, "w"), indent=1)
    return rc


if __name__ == "__main__":
    sys.exit(main())
