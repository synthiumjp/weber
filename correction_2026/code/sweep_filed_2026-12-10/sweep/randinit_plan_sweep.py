"""Random-init plans for the new architectures of the sweep (OLMo-2, Olmo-3, Granite; Llama stays with study1/randinit_plan.py, which is FINAL and untouched).
MLX-free logic; the MLX specifics are injected through `ops` exactly as in study1/randinit_plan.py, whose classification and traversal are reused unchanged.

Scheme `hf_pretrained_init_weights_v2` = the HF `PreTrainedModel._init_weights` used by Olmo2/Olmo3/GraniteForCausalLM (transformers 4.5x):
  Linear weight, Embedding weight, lm_head weight (if untied) ~ N(0, config.initializer_range); Linear bias = 0; RMSNorm weight = 1;
  the embedding row `config.pad_token_id` is set to ZERO after the draw (HF builds nn.Embedding(vocab, d, padding_idx=pad_token_id) and its _init_weights
  zeroes that row). study1/randinit_plan.py aborts on pad_token_id; OLMo-2 and Olmo-3 configs carry 100277 and Granite 100256, hence this module.
  Granite: tied embeddings (the single embedding matrix is drawn once, the library applies embedding_multiplier / logits_scaling at run time, so no
  multiplier enters the init); initializer_range comes from config.json (0.1 in Granite 4.1).
Registered per architecture: seeds {0, 1, 2}; MLX key mx.random.key(seed), split once, one sub-key per parameter in sorted (module path, name) order.
Fidelity to HF's init is checked by category statistics (mean, std per category, constant norm weights, zero pad row), not by comparing draws with torch."""
from __future__ import annotations
import hashlib, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "study1"))
import randinit_plan as RP

SCHEME_V2 = "hf_pretrained_init_weights_v2"
SUPPORTED = ("olmo2", "olmo3", "granite")
RandInitError = RP.RandInitError

def read_init_config_v2(model_dir):
    p = os.path.join(model_dir, "config.json")
    if not os.path.exists(p): raise RandInitError(f"{p} missing: initializer_range cannot be read")
    raw = open(p, "rb").read(); cfg = json.loads(raw)
    if cfg.get("model_type") not in SUPPORTED: raise RandInitError(f"model_type {cfg.get('model_type')!r} is not covered by the v2 plan {SUPPORTED}")
    if "initializer_range" not in cfg: raise RandInitError("config.json has no initializer_range (refusing to assume the HF default)")
    if cfg.get("quantization") or cfg.get("quantization_config"): raise RandInitError("quantized checkpoint: random init is defined for the unquantized architecture only")
    pad = cfg.get("pad_token_id")
    if pad is not None and not (0 <= int(pad) < int(cfg["vocab_size"])): raise RandInitError(f"pad_token_id {pad} outside the vocabulary")
    return dict(initializer_range=float(cfg["initializer_range"]), tie_word_embeddings=bool(cfg.get("tie_word_embeddings", False)),
                config_sha256=hashlib.sha256(raw).hexdigest(), model_type=cfg["model_type"], pad_token_id=None if pad is None else int(pad), vocab_size=int(cfg["vocab_size"]))

def random_init_model_sha_v2(cfg, seed):
    return hashlib.sha256(json.dumps(dict(config_sha256=cfg["config_sha256"], seed=int(seed), scheme=SCHEME_V2, initializer_range=cfg["initializer_range"],
                                          pad_token_id=cfg["pad_token_id"]), sort_keys=True).encode()).hexdigest()

def run_random_init_v2(named_modules, cfg, seed, ops):
    """ops as in randinit_plan.run_random_init plus zero_row(arr, row) -> new array with that row set to 0. Returns the per-category summary (+ pad row record)."""
    mods = list(named_modules)
    summ = RP.run_random_init(mods, dict(initializer_range=cfg["initializer_range"], tie_word_embeddings=cfg["tie_word_embeddings"]), seed, ops)
    pad = cfg.get("pad_token_id")
    emb = [e for e in RP.collect_entries(mods, ops["is_array"]) if e[2] == "Embedding"]
    if len(emb) != 1: raise RandInitError(f"expected exactly one Embedding module, found {len(emb)}")
    name, mod, _, pname, arr = emb[0]
    if pad is not None:
        new = ops["zero_row"](arr, pad); ops["commit"](new); setattr(mod, pname, new)
        if ops["dtype_str"](new) != "float32": raise RandInitError("embedding not float32 after zeroing the pad row")
    summ["_pad_row"] = dict(pad_token_id=pad, zeroed=pad is not None, embedding=name)
    return summ
