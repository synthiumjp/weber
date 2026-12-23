"""Synthetic validation of the REAL 4-layer projected route: for one code and replicate, build a synthetic Study-1-format root (555 items = Pythia grid, 30 contexts, 4 layers, d per layer, float16),
then run analyze.py (R2, band early, --dev K=20 power-K=20, otherwise registered settings: B=24, max_cal_dim 2048, so the calibration surrogate is 4 x 512 random-projected dimensions) on it.
The four layers carry the same code with independent embeddings and realistic noise (layer correlation is not modelled: stated limit).
usage: synth_route.py LABEL REP OUTBASE [D=4096] [K=20]     (run where analyze.py and numcode are: sys.path below)"""
import os, sys, json, shutil, subprocess, time
import numpy as np
HOME = os.environ.get("CONSOLIDATED_ROOT") or os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))   # repo root (override: CONSOLIDATED_ROOT)
sys.path.insert(0, HOME + "/numcode"); sys.path.insert(0, HOME + "/study1")
from numcode import codes5
label, rep, base = sys.argv[1], int(sys.argv[2]), sys.argv[3]; D = int(sys.argv[4]) if len(sys.argv) > 4 else 4096; K = int(sys.argv[5]) if len(sys.argv) > 5 else 20
G557 = np.array([n for n in range(1, 558) if n not in (531, 541)]); root = f"{base}/root_{label}_{rep}"; outd = f"{base}/out_{label}_{rep}"
if os.path.exists(f"{outd}/results.json"): sys.exit(0)
shutil.rmtree(root, ignore_errors=True); os.makedirs(f"{root}/R2")
src = HOME + "/study1/runs/full_20261206/Meta-Llama-3-8B/primary"
meta = json.load(open(f"{src}/meta.json")); layers = [1, 3, 5, 8]; truth = None
for li, l in enumerate(layers):
    H, Z, info = codes5.make_dataset(label, 100 * rep + li, 3, 1.0, c=30, d=D, nums=G557); truth = info["truth"]
    np.save(f"{root}/R2/L{l:02d}.npy", H.astype(np.float16)); del H
n = len(G557); np.save(f"{root}/items.npy", G557.astype(np.int32)); np.save(f"{root}/carrier_ids.npy", np.tile(np.arange(30, dtype=np.int32), (n, 1)))
json.dump({"slots": [], "context_ids": [[f"S{j}" for j in range(30)] for _ in range(n)]}, open(f"{root}/context_ids.json", "w"))
meta.update(n_items=n, n_ctx=30, d=D, bands={"early": layers, "late": []}, layers=layers, model_id=f"synthetic/{label}", synthetic=True, note="synthetic root for route validation; not a model")
meta["layer_stats"] = {}; json.dump(meta, open(f"{root}/meta.json", "w"), indent=1); json.dump({"complete": True}, open(f"{root}/progress.json", "w"))
os.makedirs(outd, exist_ok=True); t0 = time.time()
r = subprocess.run([sys.executable, HOME + "/study1/analyze.py", "--root", root, "--out", outd, "--readouts", "R2", "--bands", "early", "--K", str(K), "--power-K", str(K), "--dev", "--no-descriptive"], capture_output=True, text=True)
open(f"{outd}/stdout.log", "w").write(r.stdout[-4000:] + "\n" + r.stderr[-4000:])
shutil.rmtree(root, ignore_errors=True)
c = json.load(open(f"{outd}/results.json"))["cells"]["R2/early"]; v = c["verdict"]["ctx"]
json.dump(dict(label=label, rep=rep, truth=truth, d=D, K=K, verdict=v["verdict"], a_fe=v["a_fe"], a_ref=v["a_ref"], ratio=v["a_over_a_ref"], tau_a=v["tau_a_used"], power=v.get("power_at_s_ref"), secs=time.time() - t0), open(f"{base}/row_{label}_{rep}.json", "w"))
print(label, rep, v["verdict"], round(v["a_over_a_ref"], 2), round(time.time() - t0), "s", flush=True)
