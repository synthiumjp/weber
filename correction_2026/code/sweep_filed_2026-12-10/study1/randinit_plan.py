"""Random-init baseline (POSTFILING_DECISIONS D3): Hugging Face LlamaPreTrainedModel._init_weights scheme, MLX-free logic.

The MLX specifics (RNG, array ops) are injected via `ops`, so the category logic and the traversal are testable with numpy fakes.
Categories: linear_weight, lm_head_weight, embedding_weight ~ Normal(0, initializer_range); rmsnorm_weight = 1; bias = 0.
Any parameter that falls in no category aborts (RandInitError)."""
from __future__ import annotations
import hashlib, json, os

SCHEME = "hf_llama_init_weights"
NORMAL_CATS = ("linear_weight", "lm_head_weight", "embedding_weight")


class RandInitError(RuntimeError):
    pass


def classify_param(full_name, module_type, pname, shape):
    """(module path, module class name, parameter name, shape) -> category. Raises RandInitError for anything unknown."""
    last = full_name.split(".")[-1] if full_name else ""
    if pname == "bias":
        if module_type == "Linear":
            return "bias"
        raise RandInitError(f"bias in unsupported module {module_type} ({full_name})")
    if pname == "weight":
        if module_type == "Linear":
            if len(shape) != 2:
                raise RandInitError(f"Linear weight {full_name} has shape {shape}")
            return "lm_head_weight" if last == "lm_head" else "linear_weight"
        if module_type == "Embedding":
            if len(shape) != 2:
                raise RandInitError(f"Embedding weight {full_name} has shape {shape}")
            return "embedding_weight"
        if module_type == "RMSNorm":
            if len(shape) != 1:
                raise RandInitError(f"RMSNorm weight {full_name} has shape {shape}")
            return "rmsnorm_weight"
    raise RandInitError(f"parameter {full_name}.{pname} (module type {module_type}, shape {tuple(shape)}) fits no init category")


def read_init_config(model_dir):
    p = os.path.join(model_dir, "config.json")
    if not os.path.exists(p):
        raise RandInitError(f"{p} missing: initializer_range cannot be read")
    raw = open(p, "rb").read()
    cfg = json.loads(raw)
    if "initializer_range" not in cfg:
        raise RandInitError("config.json has no initializer_range (refusing to assume the HF default)")
    if cfg.get("quantization") or cfg.get("quantization_config"):
        raise RandInitError("quantized checkpoint: random init is defined for the unquantized architecture only")
    if cfg.get("pad_token_id") is not None:
        raise RandInitError("config has pad_token_id: HF zeroes that embedding row; not implemented, aborting")
    return dict(initializer_range=float(cfg["initializer_range"]), tie_word_embeddings=bool(cfg.get("tie_word_embeddings", False)),
                config_sha256=hashlib.sha256(raw).hexdigest(), model_type=cfg.get("model_type"))


def random_init_model_sha(config_sha256, seed, initializer_range):
    """Provenance hash of the random-init model: config + seed + scheme (never equal to the trained model's sha)."""
    return hashlib.sha256(json.dumps(dict(config_sha256=config_sha256, seed=int(seed), scheme=SCHEME,
                                          initializer_range=initializer_range), sort_keys=True).encode()).hexdigest()


def collect_entries(named_modules, is_array):
    """-> sorted list of (full_name, module, module_type, pname, array). Direct parameters only (arrays not starting with '_'), each (module, pname) once."""
    seen, out = set(), []
    for name, mod in named_modules:
        if id(mod) in seen:
            continue
        seen.add(id(mod))
        for pname, v in mod.items():
            if is_array(v) and not pname.startswith("_"):
                out.append((name, mod, type(mod).__name__, pname, v))
    out.sort(key=lambda e: (e[0], e[3]))
    return out


def run_random_init(named_modules, cfg, seed, ops):
    """Replace every parameter in place. ops: is_array(v), shape(v), dtype_str(v), keys(seed, n) -> list, normal(shape, std, key), full(shape, val),
    stats(arr) -> (size, mean, std), commit(arrs) (evaluate). Returns the per-category summary (also checks empirical std)."""
    entries = collect_entries(list(named_modules), ops["is_array"])
    if not entries:
        raise RandInitError("no parameters found (traversal failed)")
    plan = [(e, classify_param(e[0], e[2], e[3], tuple(ops["shape"](e[4])))) for e in entries]
    has_head = any(c == "lm_head_weight" for _, c in plan)
    if cfg["tie_word_embeddings"] and has_head:
        raise RandInitError("config says tie_word_embeddings=true but the model has an lm_head")
    if not cfg["tie_word_embeddings"] and not has_head:
        raise RandInitError("config says tie_word_embeddings=false but the model has no lm_head")
    if not any(c == "embedding_weight" for _, c in plan) or not any(c == "rmsnorm_weight" for _, c in plan):
        raise RandInitError("model has no embedding or no RMSNorm parameters: unexpected architecture")
    std0 = cfg["initializer_range"]
    keys = ops["keys"](seed, len(plan))
    summ = {}
    for i, ((name, mod, mtype, pname, old), cat) in enumerate(plan):
        shp = tuple(ops["shape"](old))
        if cat in NORMAL_CATS:
            new = ops["normal"](shp, std0, keys[i])
        elif cat == "rmsnorm_weight":
            new = ops["full"](shp, 1.0)
        else:
            new = ops["full"](shp, 0.0)
        ops["commit"](new)
        setattr(mod, pname, new)
        if ops["dtype_str"](new) != "float32":
            raise RandInitError(f"{name}.{pname} is {ops['dtype_str'](new)}, expected float32")
        n, m, s = ops["stats"](new)
        c = summ.setdefault(cat, dict(n_tensors=0, n_elements=0, _s1=0.0, _s2=0.0, expected_mean=0.0 if cat != "rmsnorm_weight" else 1.0,
                                      expected_std=std0 if cat in NORMAL_CATS else 0.0))
        c["n_tensors"] += 1; c["n_elements"] += int(n); c["_s1"] += m * n; c["_s2"] += (s * s + m * m) * n
    for cat, c in summ.items():
        mean = c.pop("_s1") / c["n_elements"]; ex2 = c.pop("_s2") / c["n_elements"]
        c["empirical_mean"], c["empirical_std"] = mean, max(ex2 - mean * mean, 0.0) ** 0.5
        if cat in NORMAL_CATS:
            if abs(c["empirical_std"] / std0 - 1) > 0.02 or abs(c["empirical_mean"]) > 0.05 * std0 + 1e-6:
                raise RandInitError(f"{cat}: empirical std {c['empirical_std']:.5f} / mean {c['empirical_mean']:.5f} off from N(0,{std0})")
        elif abs(c["empirical_mean"] - c["expected_mean"]) > 1e-9 or c["empirical_std"] > 1e-9:
            raise RandInitError(f"{cat}: not constant {c['expected_mean']}")
    return summ
