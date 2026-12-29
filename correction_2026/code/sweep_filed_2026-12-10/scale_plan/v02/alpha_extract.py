"""Alpha arm, step 1 (run where the stored states are; read-only): per model x readout x layer take the magnitude subset, project exactly into the orthonormal basis of the
subset's span (every estimator is rotation invariant, as in alpha_power/power.py), and also compute the ln-probe axis projection of ALL items (local-gain check).
usage: alpha_extract.py ROOT OUT.npz READOUT BAND [SET=M26|M100]   -> Z (n,nc,L,k) float32 ; Pall (L, 999) ; w-training magnitudes
"""
import os, sys, json
import numpy as np
root, out, ro, band = sys.argv[1:5]; SET = sys.argv[5] if len(sys.argv) > 5 else "M26"
meta = json.load(open(f"{root}/meta.json")); items = np.load(f"{root}/items.npy").astype(int)
M26 = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 20, 30, 40, 50, 60, 70, 80, 90, 100, 150, 200, 300, 500, 700, 999]    # preprint grid; 1000 -> 999 (largest stored item)
if SET == "M26": M = M26
else:
    M = sorted(set(int(round(x)) for x in np.geomspace(1, 999, 140)))[:100] if SET == "M100" else None
ix = {int(v): i for i, v in enumerate(items.tolist())}; sel = [ix[m] for m in M]
LN = np.log(np.array(M, float)); layers = meta["bands"][band]
def lnprobe_axis(Cz, ln, ridge=1e-3):       # same as alpha_power/power.py
    Kc = Cz @ Cz.T; al = np.linalg.solve(Kc + ridge * np.trace(Kc) / len(Cz) * np.eye(len(Cz)), ln - ln.mean()); w = Cz.T @ al; return w / np.linalg.norm(w)
Zs, Pall = [], []
for l in layers:
    mm = np.load(f"{root}/{ro}/L{l:02d}.npy", mmap_mode="r")
    H = np.array(mm, dtype=np.float32)                       # (999, nc, d)
    n, nc, d = H.shape
    Y = H[sel].astype(np.float64).reshape(len(sel) * nc, d)  # rows
    Q, _ = np.linalg.qr(Y.T)                                  # d x r
    Z = (Y @ Q).reshape(len(sel), nc, -1)
    C = H.astype(np.float64).mean(1)                          # (999, d) carrier means of all items
    Cs = C[sel]; Cz = Cs - Cs.mean(0); w = lnprobe_axis(Cz, LN)
    Pall.append((C - Cs.mean(0)) @ w)
    Zs.append(Z.astype(np.float32)); del H, Y, Q
k = min(z.shape[2] for z in Zs); Zs = [z[:, :, :k] for z in Zs]
np.savez_compressed(out, Z=np.stack(Zs, 2), Pall=np.array(Pall), M=np.array(M), items=items, layers=np.array(layers))
print("saved", out, np.stack(Zs, 2).shape)
