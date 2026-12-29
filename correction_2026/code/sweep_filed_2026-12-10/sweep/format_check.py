"""Check an extraction root against study1/FORMAT.md (format_version 1). Pure numpy; used by the tiny-model tests and by the orchestrator after every extraction.
validate_root(root, expect_layers=None, expect_items=None, readouts=("R1","R2")) -> list of problems (empty = OK)."""
import json, os
import numpy as np
FP16_GATE = 6e4
META_KEYS = ["format_version", "backend", "model_id", "model_sha", "weights_hashed", "tokenizer_sha", "n_items", "n_ctx", "d", "n_hidden", "last_layer", "layers", "bands",
             "band_definition", "hidden_state_convention", "r2_token", "r2_offset", "r2_token_id", "bos_first", "r2_offset_hist", "contexts_sha", "batch", "chunk_items", "dtype",
             "topk", "layer_mapping", "weight_dtype_param_counts", "config_dtype", "config_model_type", "states_stored_dtype", "layer_stats", "selfcheck"]

def validate_root(root, expect_layers=None, expect_items=None, readouts=("R1", "R2"), model_backend="mlx"):
    P = []
    def need(f):
        if not os.path.exists(os.path.join(root, f)): P.append(f"missing {f}"); return False
        return True
    if not (need("meta.json") and need("items.npy") and need("carrier_ids.npy") and need("positions.npy") and need("context_ids.json") and need("progress.json")): return P
    m = json.load(open(os.path.join(root, "meta.json")))
    for k in META_KEYS:
        if k not in m and not (k in ("selfcheck", "weight_dtype_param_counts", "config_dtype", "config_model_type") and model_backend != "mlx"): P.append(f"meta missing {k}")
    if P: return P
    N, C, d, layers = m["n_items"], m["n_ctx"], m["d"], m["layers"]
    items = np.load(os.path.join(root, "items.npy")); car = np.load(os.path.join(root, "carrier_ids.npy")); pos = np.load(os.path.join(root, "positions.npy"))
    if items.dtype != np.int32 or items.shape != (N,): P.append(f"items.npy {items.dtype} {items.shape}")
    if expect_items is not None and items.tolist() != list(expect_items): P.append("items differ from the expected list")
    if car.dtype != np.int32 or car.shape != (N, C): P.append(f"carrier_ids {car.dtype} {car.shape}")
    if pos.dtype != np.int16 or pos.shape != (N, C, 2): P.append(f"positions {pos.dtype} {pos.shape}")
    elif not np.all(pos[:, :, 1] > pos[:, :, 0]): P.append("R2 position not after R1 position")
    cj = json.load(open(os.path.join(root, "context_ids.json")))
    if len(cj["context_ids"]) != N or len(cj["slots"]) != C: P.append("context_ids.json shape")
    if expect_layers is not None and list(layers) != list(expect_layers): P.append(f"meta layers {layers} != expected {list(expect_layers)}")
    tk = m.get("tokenization") or {}
    if tk.get("source") != "tokenizers.Tokenizer.from_file(tokenizer.json)" or not tk.get("tokenizer_json_sha256"): P.append("meta: tokenization record missing (ids must be the canonical tokenizers-library encoding of tokenizer.json)")
    fp32 = bool(m.get("fp32_storage"))                 # sweep fallback (registration section 4): the same format stored as float32, marked in meta by extract_sweep.py --store-fp32
    sdt, want_dt = ("float32", np.float32) if fp32 else ("float16", np.float16)
    if m["dtype"] != sdt or m["states_stored_dtype"] != sdt: P.append(f"dtype not {sdt}")
    if m["last_layer"] != m["n_hidden"] - 1: P.append("last_layer/n_hidden")
    if any(l < 1 or l > m["last_layer"] for l in layers): P.append("layer outside 1..last (layer 0 is never sampled)")
    for r in readouts:
        for l in layers:
            f = f"{r}/L{l:02d}.npy"
            if not need(f): continue
            a = np.load(os.path.join(root, f), mmap_mode="r")
            if a.dtype != want_dt or a.shape != (N, C, d): P.append(f"{f}: {a.dtype} {a.shape} != {sdt} {(N, C, d)}"); continue
            bad = False                                   # fp16 storage gate (registration section 4): full scan, any non-finite value or |x| > 6e4 excludes the model
            for i0 in range(0, N, 64):
                x = np.asarray(a[i0:i0 + 64], np.float32)
                if not np.all(np.isfinite(x)) or (not fp32 and float(np.max(np.abs(x))) > FP16_GATE): bad = True; break
            if bad: P.append(f"{f}: fp32 storage gate (non-finite value)" if fp32 else f"{f}: fp16 storage gate (non-finite value or |x| > 6e4)")
            if not np.any(np.asarray(a[: min(N, 8)], np.float32) != 0): P.append(f"{f}: first rows are all zero (never written?)")
    ls = m.get("layer_stats", {})
    for r in readouts:
        for l in layers:
            if f"{r}/L{l}" not in ls and f"{r}/L{l:02d}" not in ls: P.append(f"layer_stats lacks {r}/L{l}")
    pr = json.load(open(os.path.join(root, "progress.json")))
    if not pr.get("complete"): P.append("progress.json: complete is not true")
    sc = m.get("selfcheck")
    if model_backend == "mlx" and sc is not None and sc["max_abs_dlogit"] > sc["tol_logit"]: P.append("selfcheck above tolerance")
    return P

if __name__ == "__main__":
    import sys
    p = validate_root(sys.argv[1]); print("OK" if not p else "\n".join(p)); sys.exit(1 if p else 0)
