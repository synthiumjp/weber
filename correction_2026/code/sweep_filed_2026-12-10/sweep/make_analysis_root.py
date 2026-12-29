#!/usr/bin/env python
"""Analysis root from an extraction root: (a) restrict to the FILED layers of the model (needed for all-layer extractions: analyze.py averages every layer listed in
meta['bands'], so an all-layer root would silently change the registered band), (b) optionally restrict to the M555 grid (1..557 minus 531, 541; same selection as
scale_plan/v02/make_subset_root.py). Arrays are COPIED row/layer-wise into DST (never written into SRC); meta.json is rewritten with the filed layers and bands and a
provenance note.  python -I make_analysis_root.py SRC DST --tag LAYER_TABLE_TAG [--grid m555|g999] [--readouts R1,R2]"""
import argparse, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "study1"))
import layer_table, s1io

def make(src, dst, tag, grid="g999", readouts=("R1", "R2")):
    e = layer_table.entry(tag); layers = e["layers"]; meta = json.load(open(f"{src}/meta.json"))
    if not set(layers) <= set(meta["layers"]): raise SystemExit(f"ABORT: filed layers {layers} not all in the extraction root's layers {meta['layers']}")
    items = np.load(f"{src}/items.npy")
    keep = np.arange(len(items)) if grid == "g999" else np.array([i for i, n in enumerate(items.tolist()) if n <= 557 and n not in (531, 541)])
    if grid == "m555" and len(keep) != 555: raise SystemExit(f"ABORT: M555 needs items 1..557 (got {len(keep)} usable items)")
    os.makedirs(dst, exist_ok=False)
    np.save(f"{dst}/items.npy", items[keep]); np.save(f"{dst}/carrier_ids.npy", np.load(f"{src}/carrier_ids.npy")[keep])
    cj = json.load(open(f"{src}/context_ids.json")); cj["context_ids"] = [cj["context_ids"][i] for i in keep]; json.dump(cj, open(f"{dst}/context_ids.json", "w"))
    last = meta["last_layer"]; bands = s1io.bands_from_layers(layers, last)
    m = dict(meta); m.update(layers=layers, bands=bands, n_items=int(len(keep)), source_root=os.path.abspath(src), source_layers=meta["layers"],
                       analysis_root_note=f"layers restricted to the filed table entry {tag}; grid {grid}", grid_subset=None if grid == "g999" else "items 1..557 minus 531, 541 (M555)")
    json.dump(m, open(f"{dst}/meta.json", "w"), indent=1); json.dump({"complete": True, "note": "analysis root"}, open(f"{dst}/progress.json", "w"))
    for ro in readouts:
        if not os.path.isdir(f"{src}/{ro}"): continue
        os.makedirs(f"{dst}/{ro}")
        for l in layers:
            mm = np.load(f"{src}/{ro}/L{l:02d}.npy", mmap_mode="r"); np.save(f"{dst}/{ro}/L{l:02d}.npy", np.ascontiguousarray(mm[keep]))
    return dst

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("src"); ap.add_argument("dst"); ap.add_argument("--tag", required=True); ap.add_argument("--grid", default="g999", choices=["g999", "m555"])
    ap.add_argument("--readouts", default="R1,R2"); a = ap.parse_args()
    print("done", make(a.src, a.dst, a.tag, a.grid, tuple(a.readouts.split(","))))
