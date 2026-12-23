"""Weber-fraction arm, step 1 (read-only on stored states; run where the states are). For one model x readout x band: per layer, orthonormal basis Q (d x r) = top-r right singular vectors of the
centred carrier-mean states of ALL 999 items (the axis coordinate of any ln-probe lies in this span, so projecting the 30 x 999 per-carrier states loses only directions that cannot enter the axis
coordinate when r is large; r sensitivity is checked offline by truncating columns). Saves Zp (999, nc, L, r) float32, items, layers, evr (explained variance ratio by column).
usage: alpha_extract_dense.py ROOT OUT.npz READOUT BAND [R=300]"""
import sys, json, numpy as np
root, out, ro, band = sys.argv[1:5]; R = int(sys.argv[5]) if len(sys.argv) > 5 else 300
meta = json.load(open(f"{root}/meta.json")); items = np.load(f"{root}/items.npy").astype(int); layers = meta["bands"][band]
Zs, ev = [], []
for l in layers:
    H = np.array(np.load(f"{root}/{ro}/L{l:02d}.npy", mmap_mode="r"), dtype=np.float32); n, nc, d = H.shape
    C = H.astype(np.float64).mean(1); Cc = C - C.mean(0)
    U, S, Vt = np.linalg.svd(Cc, full_matrices=False); Q = Vt[:R].T.astype(np.float32)
    Zs.append((H.reshape(n * nc, d) @ Q).reshape(n, nc, R)); ev.append((S[:R] ** 2) / np.sum(S ** 2)); del H
np.savez(out, Zp=np.stack(Zs, 2), items=items, layers=np.array(layers), evr=np.array(ev))
print("saved", out, np.stack(Zs, 2).shape)
