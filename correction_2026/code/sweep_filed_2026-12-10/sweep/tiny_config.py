"""Shrink a REAL config.json (layers, width, heads, MLP) into a tiny test config of the same architecture. Pure python, no model code.
Everything that defines the architecture (model_type, norms, multipliers, rope settings, tie_word_embeddings, pad/bos ids, vocab_size) is kept, so the tiny
model works with the real tokenizer; only sizes change: hidden 64 (Phi-3: 128), 4 blocks, 4 heads, 2 kv heads where the real model uses GQA, MLP 128, head_dim 16
(Phi-3: 32; partial_rotary_factor keeps the rotary dimension even), sliding_window >= 64 (so that the manual loop's single causal mask is exact on the short test prompts)."""
import copy, json

def shrink(cfg, layers=4, hidden=None, heads=4):
    c = copy.deepcopy(cfg); mt = c["model_type"]
    hidden = hidden or (128 if mt == "phi3" else 64)
    kv_real = c.get("num_key_value_heads"); heads_real = c["num_attention_heads"]
    c["hidden_size"] = hidden; c["num_attention_heads"] = heads; c["num_hidden_layers"] = layers
    if "num_key_value_heads" in c:
        c["num_key_value_heads"] = heads if kv_real in (None, heads_real) else max(1, heads // 2)
    if "head_dim" in c and c["head_dim"] is not None: c["head_dim"] = hidden // heads
    c["intermediate_size"] = 2 * hidden if mt != "gpt_neox" else 4 * hidden
    if "max_position_embeddings" in c: c["max_position_embeddings"] = 512
    if "layer_types" in c: c["layer_types"] = c["layer_types"][:layers]
    if c.get("sliding_window"): c["sliding_window"] = max(64, 0)
    rs = c.get("rope_scaling")
    if isinstance(rs, dict) and ("long_factor" in rs or "short_factor" in rs):          # Phi-3 longrope: one factor per rotary frequency pair
        hd = hidden // heads; rot = int(hd * c.get("partial_rotary_factor", 1.0)); n = rot // 2
        rs["long_factor"] = rs["long_factor"][:n]; rs["short_factor"] = rs["short_factor"][:n]
        c["original_max_position_embeddings"] = 256; c["max_position_embeddings"] = 512
    if isinstance(rs, dict) and rs.get("rope_type") == "yarn":
        rs["original_max_position_embeddings"] = 256
    c.pop("auto_map", None)
    return c

def check_shrunk(c):
    """Cheap consistency checks (the tiny model must be buildable)."""
    hd = c.get("head_dim") or c["hidden_size"] // c["num_attention_heads"]
    assert c["hidden_size"] % c["num_attention_heads"] == 0
    assert c["num_attention_heads"] % c.get("num_key_value_heads", c["num_attention_heads"]) == 0
    if "partial_rotary_factor" in c: assert int(hd * c["partial_rotary_factor"]) % 2 == 0
    if "rotary_pct" in c: assert int(hd * c["rotary_pct"]) % 2 == 0, (hd, c["rotary_pct"])
    if c.get("rope_scaling") and "long_factor" in c["rope_scaling"]:
        assert len(c["rope_scaling"]["long_factor"]) == int(hd * c.get("partial_rotary_factor", 1.0)) // 2
    return True

if __name__ == "__main__":
    import sys
    c = shrink(json.load(open(sys.argv[1]))); check_shrunk(c); print(json.dumps(c, indent=1))
