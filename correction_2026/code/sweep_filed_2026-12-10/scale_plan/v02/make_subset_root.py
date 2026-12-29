"""Make a read-only SUBSET extraction root (items 1..557 minus 531, 541 = the Pythia grid) from a stored Study 1 root. Copies nothing but the selected item rows.
usage: make_subset_root.py SRC_ROOT DST_ROOT   (run on the machine holding SRC_ROOT; the source is only read)"""
import json, os, sys, shutil
import numpy as np
src, dst = sys.argv[1], sys.argv[2]
os.makedirs(dst, exist_ok=False)
items = np.load(f"{src}/items.npy"); keep = np.array([i for i, n in enumerate(items.tolist()) if n <= 557 and n not in (531, 541)])
meta = json.load(open(f"{src}/meta.json"))
np.save(f"{dst}/items.npy", items[keep]); np.save(f"{dst}/carrier_ids.npy", np.load(f"{src}/carrier_ids.npy")[keep])
cj = json.load(open(f"{src}/context_ids.json")); cj["context_ids"] = [cj["context_ids"][i] for i in keep]; json.dump(cj, open(f"{dst}/context_ids.json", "w"))
meta["n_items"] = int(len(keep)); meta["grid_subset"] = "items 1..557 minus 531, 541 (Pythia grid), selected from the stored Study 1 root by make_subset_root.py"; meta["source_root"] = src
json.dump(meta, open(f"{dst}/meta.json", "w"), indent=1)
json.dump({"complete": True, "note": "subset root"}, open(f"{dst}/progress.json", "w"))
for ro in ("R1", "R2"):
    os.makedirs(f"{dst}/{ro}")
    for f in sorted(os.listdir(f"{src}/{ro}")):
        mm = np.load(f"{src}/{ro}/{f}", mmap_mode="r"); np.save(f"{dst}/{ro}/{f}", np.ascontiguousarray(mm[keep]))
print("done", dst, len(keep))
