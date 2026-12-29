#!/usr/bin/env python
"""CPU PyTorch layer-streaming backend for the Study 1 extractor (`--backend torch --model <dir>`).

The whole batch is pushed through the network one decoder block at a time: for block i the matching transformers `Olmo3DecoderLayer` (model_type olmo3) or `LlamaDecoderLayer` (model_type llama: no sliding window, tied/untied lm_head per config)
(layer_idx=i, so sliding vs full attention follows config.layer_types) is built on the meta device, its tensors are read from the safetensors
shards (model.safetensors.index.json), upcast to float32, applied to the whole batch, and freed. Only embed_tokens, the final norm and lm_head
stay resident (kept in their stored dtype, bf16 for the real checkpoint, and upcast to float32 on use; bf16 -> f32 is exact, so this is the
same arithmetic as holding float32 copies, at half the RAM). Weights are re-read on every forward() call: run the extractor with a large --batch
(a whole chunk per call, e.g. --batch >= chunk_items * n_contexts).

Contract (same as MLXBackend): h[0] = embedding output, h[l] = residual stream after block l, BEFORE the final norm. Compute dtype float32.
Right padding; causal attention, so padded positions cannot influence earlier ones. Masks are built here (causal, and for sliding layers a band of
width config.sliding_window; with prompts shorter than the window the band is inactive, the code is exercised for T > window in the tiny-model test).
Only HF modules do the math (decoder layer, rotary embedding incl. yarn for full-attention layers, RMSNorm).
"""
from __future__ import annotations
import glob, json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s1io
from extract_mlx import Backend

REVISION = "a81bae42db3975be1671e27b9c9a56da1a9f980f"
NUM_THREADS = 8
MAX_MICRO_TOKENS = 2048          # tokens per micro-batch inside a layer (bounds MLP activation memory)


class TorchStreamBackend(Backend):
    def __init__(self, path, revision=REVISION, num_threads=NUM_THREADS):
        from transformers import AutoConfig, AutoTokenizer
        torch.set_num_threads(num_threads)
        self.path, self.revision = path, revision
        self.cfg = AutoConfig.from_pretrained(path, local_files_only=True)
        self.cfg._attn_implementation = "sdpa"
        self.model_type = self.cfg.model_type
        if self.model_type not in ("olmo3", "llama"):
            raise ValueError(f"unsupported model_type {self.model_type!r} (olmo3 and llama only)")
        self.tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        idx = os.path.join(path, "model.safetensors.index.json")
        if os.path.exists(idx):
            self.wmap = json.load(open(idx))["weight_map"]
        else:
            from safetensors import safe_open
            with safe_open(os.path.join(path, "model.safetensors"), "pt") as f:
                self.wmap = {k: "model.safetensors" for k in f.keys()}
        self.n_blocks = int(self.cfg.num_hidden_layers)
        self.n_hidden = self.n_blocks + 1
        self.d = int(self.cfg.hidden_size)
        self.vocab = int(self.cfg.vocab_size)
        self.eps = float(self.cfg.rms_norm_eps)
        self.stats = dict(forward_calls=0, seconds=0.0, load_seconds=0.0)
        self.selfcheck_info = None
        self.embed = self._get("model.embed_tokens.weight")         # stored dtype
        self.norm_w = self._get("model.norm.weight").float()
        self.lm_head = self._get("lm_head.weight") if "lm_head.weight" in self.wmap else self.embed
        self.rotary = self._mod("Rotary")(self.cfg)
        self.norm = self._mod("RMSNorm")(self.d, eps=self.eps)
        self.norm.weight.data = self.norm_w.clone()

    # -------------------------------------------------------------------------------- model-type dispatch
    def _mod(self, what):
        """HF class by model_type: what in DecoderLayer / Rotary / RMSNorm / ForCausalLM."""
        import importlib
        pre = "Olmo3" if self.model_type == "olmo3" else "Llama"
        m = importlib.import_module(f"transformers.models.{self.model_type}.modeling_{self.model_type}")
        return getattr(m, pre + {"Rotary": "RotaryEmbedding"}.get(what, what))

    @staticmethod
    def _layer_types(cfg, n=None):
        lt = list(getattr(cfg, "layer_types", None) or ["full_attention"] * int(cfg.num_hidden_layers))
        return lt if n is None else lt[:n]

    def _rope(self, h, pos, lt):
        return self.rotary(h, pos, lt) if self.model_type == "olmo3" else self.rotary(h, pos)

    # -------------------------------------------------------------------------------- weights
    def _get(self, name):
        from safetensors import safe_open
        with safe_open(os.path.join(self.path, self.wmap[name]), "pt") as f:
            return f.get_tensor(name)

    def _load_layer(self, i, cfg=None):
        from safetensors import safe_open
        t0 = time.time()
        with torch.device("meta"):
            layer = self._mod("DecoderLayer")(cfg or self.cfg, layer_idx=i)
        keys = list(layer.state_dict().keys())
        by_shard = {}
        for k in keys:
            by_shard.setdefault(self.wmap[f"model.layers.{i}.{k}"], []).append(k)
        sd = {}
        for shard, ks in by_shard.items():
            with safe_open(os.path.join(self.path, shard), "pt") as f:
                for k in ks:
                    sd[k] = f.get_tensor(f"model.layers.{i}.{k}").float()
        layer.load_state_dict(sd, strict=True, assign=True)
        layer.eval()
        self.stats["load_seconds"] += time.time() - t0
        return layer

    # -------------------------------------------------------------------------------- tokenizer
    def encode(self, text):
        return list(self.tok.encode(text))

    def decode_id(self, i):
        return self.tok.decode([i])

    # -------------------------------------------------------------------------------- forward
    def _masks(self, lens, T):
        B = len(lens)
        i = torch.arange(T)[:, None]; j = torch.arange(T)[None, :]
        allow_full = j <= i
        allow_slid = allow_full & (j > i - int(getattr(self.cfg, 'sliding_window', None) or T))
        neg = torch.finfo(torch.float32).min
        out = {}
        for name, a in (("full_attention", allow_full), ("sliding_attention", allow_slid)):
            m = torch.zeros(T, T).masked_fill(~a, neg)
            out[name] = m[None, None].expand(B, 1, T, T)
        return out

    def _run(self, batch_ids, keep, n_blocks=None, cfg=None):
        """Streaming pass. Returns (states {idx: (B,T,d) tensor for idx in keep}, h_last (B,T,d) pre-final-norm, lens)."""
        cfg = cfg or self.cfg
        n_blocks = self.n_blocks if n_blocks is None else n_blocks
        B = len(batch_ids)
        lens = [len(x) for x in batch_ids]
        T = max(lens)
        pad = torch.zeros(B, T, dtype=torch.long)
        for b, x in enumerate(batch_ids):
            pad[b, :len(x)] = torch.tensor(x)
        with torch.no_grad():
            h = self.embed[pad].float()
            pos = torch.arange(T)[None, :]
            pe = {lt: self._rope(h, pos.expand(B, -1), lt) for lt in set(self._layer_types(cfg, n_blocks))}
            masks = self._masks(lens, T)
            states = {0: h.clone()} if 0 in keep else {}
            mb = max(1, MAX_MICRO_TOKENS // T)
            for i in range(n_blocks):
                layer = self._load_layer(i, cfg)
                lt = self._layer_types(cfg)[i]
                outs = []
                for b0 in range(0, B, mb):
                    sl = slice(b0, b0 + mb)
                    cos, sin = pe[lt]
                    outs.append(layer(h[sl], attention_mask=masks[lt][sl], position_ids=pos.expand(h[sl].shape[0], -1),
                                      position_embeddings=(cos[sl], sin[sl])))
                h = torch.cat(outs, 0)
                del layer, outs
                if i + 1 in keep:
                    states[i + 1] = h.clone()
        return states, h, lens

    def _logits_rows(self, rows):
        """rows (B,d) pre-norm float32 -> (B,V) float32 logits; lm_head upcast chunk-wise."""
        with torch.no_grad():
            x = self.norm(rows)
            V = self.lm_head.shape[0]
            step = 16384
            return torch.cat([x @ self.lm_head[v0:v0 + step].float().T for v0 in range(0, V, step)], 1)

    def forward(self, batch_ids, positions, layers, logprob_pos=None):
        t0 = time.time()
        keep = set(int(l) for l in layers)
        nb = self.n_blocks if (logprob_pos is not None or not keep) else min(self.n_blocks, max(keep))
        if logprob_pos is not None:
            nb = self.n_blocks
        states, hlast, _ = self._run(batch_ids, keep, nb)
        B, P = len(batch_ids), len(positions[0])
        out = np.zeros((B, P, len(layers), self.d), np.float32)
        for li, l in enumerate(layers):
            s = states[int(l)]
            for b in range(B):
                out[b, :, li] = s[b, list(positions[b])].numpy()
        LP = None
        if logprob_pos is not None:
            rows = torch.stack([hlast[b, logprob_pos[b]] for b in range(B)])
            lg = self._logits_rows(rows)
            LP = torch.log_softmax(lg.double(), -1).float().numpy()
        self.stats["forward_calls"] += 1
        self.stats["seconds"] += time.time() - t0
        return out, LP

    # -------------------------------------------------------------------------------- selfcheck
    def selfcheck(self, texts=("The meeting had about 120 people . The", "The capital of France is", "1, 2, 3, 4,"), n_ref_blocks=None):
        """Streaming forward truncated to the first k blocks (k = index of the first full-attention layer + 1, so >= 1 full layer) vs an
        independent HF Olmo3ForCausalLM built with num_hidden_layers=k and the real weights of those blocks, embed, final norm, lm_head.
        Streaming runs first and is freed, then the reference is built (RAM). The reference keeps the embedding/lm_head rows only for the
        token ids it needs (all prompt ids + streaming top-300 ids per prompt; rows are the real rows, logits compared on that subset).
        Single prompts and one padded batch. Returns max |dlogit| over everything; details in self.selfcheck_info."""
        import copy
        lt = self._layer_types(self.cfg)
        k = n_ref_blocks or (lt.index("full_attention") + 1 if "full_attention" in lt else min(4, self.n_blocks))
        cfg = copy.deepcopy(self.cfg)
        cfg.num_hidden_layers = k
        if self.model_type == "olmo3":
            cfg.layer_types = lt[:k]
        elif getattr(cfg, "layer_types", None):
            cfg.layer_types = lt[:k]
        cfg.tie_word_embeddings = False
        enc = [self.encode(t) for t in texts]
        groups = [[e] for e in enc] + [enc]                                       # 3 singles + 1 padded batch (all 3 together, right padded)
        stream = []                                                              # per group: (h (B,T,k+1,d) pre-norm, logits_last (B,V))
        ids_need = set(i for e in enc for i in e)
        for g in groups:
            states, hlast, lens = self._run(g, set(range(k + 1)), k)
            Hs = torch.stack([states[l] for l in range(k + 1)], 2)
            lg = torch.stack([self._logits_rows(hlast[b, lens[b] - 1][None])[0] for b in range(len(g))])
            stream.append((Hs, lg, lens))
            for row in lg:
                ids_need |= set(torch.topk(row, 300).indices.tolist())
            del states, hlast
        sub = sorted(ids_need)
        remap = {t: j for j, t in enumerate(sub)}
        sub_t = torch.tensor(sub)
        cfg.vocab_size = len(sub); cfg.pad_token_id = None
        with torch.device("meta"):
            ref = self._mod("ForCausalLM")(cfg)
        sd = {"model.embed_tokens.weight": self.embed[sub_t].float(), "model.norm.weight": self.norm_w.clone(),
              "lm_head.weight": self.lm_head[sub_t].float()}
        for i in range(k):
            for kk, v in self._load_layer(i, cfg).state_dict().items():
                sd[f"model.layers.{i}.{kk}"] = v
        ref.load_state_dict(sd, strict=True, assign=True)
        ref.model.rotary_emb = self._mod("Rotary")(cfg)          # non-persistent buffers are not materialised from the meta device
        ref.eval()
        cap = {}
        hk = ref.model.layers[-1].register_forward_hook(lambda m, a, o: cap.__setitem__("pre", o))
        dh_max = dl_max = 0.0
        info = dict(n_ref_blocks=k, layer_types=self._layer_types(cfg), per_group=[])
        with torch.no_grad():
            for g, (Hs, lg, lens) in zip(groups, stream):
                T = max(lens)
                ids = torch.zeros(len(g), T, dtype=torch.long)
                att = torch.zeros(len(g), T, dtype=torch.long)
                for b, x in enumerate(g):
                    ids[b, :len(x)] = torch.tensor([remap[t] for t in x]); att[b, :len(x)] = 1
                o = ref(input_ids=ids, attention_mask=att, output_hidden_states=True)
                hs = list(o.hidden_states[:-1]) + [cap["pre"]]                     # last HF entry is post-norm; use the pre-norm residual
                dh = dl = 0.0
                for b, x in enumerate(g):
                    n = len(x)
                    for l in range(k + 1):
                        dh = max(dh, float((hs[l][b, :n] - Hs[b, :n, l]).abs().max()))
                    dl = max(dl, float((o.logits[b, n - 1] - lg[b][sub_t]).abs().max()))
                info["per_group"].append(dict(n_prompts=len(g), max_dh=dh, max_dlogit=dl))
                dh_max, dl_max = max(dh_max, dh), max(dl_max, dl)
        hk.remove()
        info.update(max_dh=dh_max, max_dlogit=dl_max, prompts=list(texts), logits_compared_on_vocab_subset=len(sub))
        self.selfcheck_info = info
        if not np.isfinite(dl_max) or dl_max > 1e-3 or dh_max > 1e-3:
            raise RuntimeError(f"streaming forward disagrees with HF reference: {info}; do NOT extract")
        return dl_max

    # -------------------------------------------------------------------------------- provenance
    def provenance(self, hash_weights=True):
        import importlib.metadata as md
        shas = {}
        sums = os.path.join(self.path, "SHA256SUMS")
        if os.path.exists(sums) and os.path.getsize(sums) > 0:
            for line in open(sums):
                p = line.split()
                if len(p) >= 2:
                    shas[p[1].lstrip("*")] = p[0]
            src = "SHA256SUMS"
        else:
            src = "hashed" if hash_weights else "sizes-only"
            for f in sorted(glob.glob(os.path.join(self.path, "*.safetensors"))):
                shas[os.path.basename(f)] = s1io.sha256_file(f) if hash_weights else os.path.getsize(f)
        for f in sorted(glob.glob(os.path.join(self.path, "*.json"))):
            shas.setdefault(os.path.basename(f), s1io.sha256_file(f))
        tk = [f for f in ("tokenizer.json", "tokenizer.model") if os.path.exists(os.path.join(self.path, f))]
        return dict(backend="torch-stream-cpu", model_id=self.path, model_revision=self.revision, weights_hashed=(src != "sizes-only"),
                    weight_sha_source=src, weight_shas=shas, model_sha=s1io.sha256_bytes(json.dumps(sorted(shas.items())).encode()),
                    tokenizer_sha=s1io.sha256_file(os.path.join(self.path, tk[0])) if tk else None,
                    compute_dtype="float32", weights_stored_dtype=str(self.embed.dtype).replace("torch.", ""),
                    torch=torch.__version__, transformers=md.version("transformers"), torch_threads=torch.get_num_threads(),
                    attn_implementation="sdpa", selfcheck=self.selfcheck_info,
                    states_stored_dtype="float16", states_computed_then_cast="state -> float32 -> float16 on write")
