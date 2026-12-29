"""Shared on-disk format helpers for Study 1 (see FORMAT.md). No model code, no heavy imports."""
from __future__ import annotations
import hashlib, json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NUMCODE_PARENT = os.path.join(os.path.dirname(HERE), "numcode")   # directory that contains the `numcode` package

FORMAT_VERSION = 1
EARLY_MAX = 8          # early band = hidden states 1 .. 8 (layer 0 = embedding output is excluded: not identifiable at R2, PREREG A13)
LATE_MIN = 16          # late band  = hidden state 16 .. last (= n_blocks)


REF_DEPTH = 32                       # Llama-3-8B: 32 blocks, hidden states 0..32
REF_LAYERS = [1, 3, 5, 8, 16, 21, 27, 32]   # fixed sampled layers (PREREG 1.4 decision 3, amendment A13): early {1,3,5,8}, late {16,21,27,32}; layer 0 (embedding output) is degenerate and never sampled


def band_bounds(last: int):
    """Early band = 0..round(8 last/32), late = round(16 last/32)..last (identical to 0..8 / 16..32 for 32 blocks)."""
    return int(round(EARLY_MAX * last / REF_DEPTH)), int(round(LATE_MIN * last / REF_DEPTH))


def band_of(layer: int, last: int):
    e, l = band_bounds(last)
    if layer <= e:
        return "early"
    if l <= layer <= last:
        return "late"
    return None


def default_layers(last: int, per_band: int = 4):
    """Fixed sampled layers. For last == 32 exactly REF_LAYERS. Other depths: the same RELATIVE depths (l * last / 32, rounded, last kept; a mapping to layer 0 is an error, PREREG A13);
    the list is recorded in meta['layer_mapping'] and must be copied into the amendment. per_band is kept for API compatibility (must be 4)."""
    assert per_band == 4
    out = []
    for l in REF_LAYERS:
        m = last if l == REF_DEPTH else int(round(l * last / REF_DEPTH))
        if m < 1:
            raise ValueError(f"depth {last}: relative-depth mapping puts layer {l} at {m}; layer 0 (embedding output) is not identifiable (PREREG A13)")
        if m in out:
            raise ValueError(f"depth {last}: relative-depth mapping collides at {m}")
        out.append(m)
    return out


def layer_mapping(last: int):
    return dict(reference_depth=REF_DEPTH, reference_layers=REF_LAYERS, relative_depth=[l / REF_DEPTH for l in REF_LAYERS],
                mapped_layers=default_layers(last), model_last_layer=last)


def bands_from_layers(layers, last):
    out = {"early": [], "late": []}
    for l in layers:
        b = band_of(l, last)
        if b:
            out[b].append(int(l))
    return out


def sha256_file(path, block=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(block)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sha256_bytes(b: bytes):
    return hashlib.sha256(b).hexdigest()


def atomic_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def layer_path(root, readout, layer):
    return os.path.join(root, readout, f"L{layer:02d}.npy")


def open_layer(root, readout, layer, mode="r"):
    return np.load(layer_path(root, readout, layer), mmap_mode=mode)


def load_meta(root):
    with open(os.path.join(root, "meta.json")) as f:
        return json.load(f)


def load_array(root, name):
    return np.load(os.path.join(root, name))
