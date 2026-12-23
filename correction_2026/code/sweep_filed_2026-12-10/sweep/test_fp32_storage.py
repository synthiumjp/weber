#!/usr/bin/env python
"""fp32 storage fallback (registration section 4, fp16 gate): the frozen analysis code (study1/analyze.py, FINAL) must read float32 state files unchanged and give the SAME results as for the float16 files holding
the same values. Fake-backend extraction (study1/extract_mlx.py, FINAL) -> float16 root; a float32 copy of R1/R2 (exact cast, meta dtype fields as the sweep extractor writes them with --store-fp32);
analyze.py on both (dev settings, K = 2, B = 8: a plumbing test, not a registered run); results of the cell must be identical; (the format_check and orchestrator side is in test_sweep_logic.py; the extraction side in test_tiny_arch.py).
python -I test_fp32_storage.py WORKDIR"""
import json, os, shutil, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); S1 = os.path.join(HERE, "..", "study1"); sys.path.insert(0, HERE); sys.path.insert(0, S1)
import numpy as np
import make_contexts
work = sys.argv[1] if len(sys.argv) > 1 else "/tmp/fp32_storage_test"; shutil.rmtree(work, ignore_errors=True); os.makedirs(work)
ctx, r3 = os.path.join(work, "c.jsonl"), os.path.join(work, "r3.json"); make_contexts.write(ctx, r3, 8)
spec = os.path.join(work, "s.json"); json.dump(dict(d=64, codes=dict(early="log_curved", late="log_curved"), seed=5, snr=1.0), open(spec, "w"))
r16 = os.path.join(work, "r16")
p = subprocess.run([sys.executable, "-I", os.path.join(S1, "extract_mlx.py"), "--backend", "fake", "--fake-spec", spec, "--out", r16, "--contexts", ctx, "--r3", r3, "--r2-token", ".", "--topk", "512"], capture_output=True, text=True)
assert p.returncode == 0, p.stderr[-500:]
r32 = os.path.join(work, "r32"); shutil.copytree(r16, r32)
meta = json.load(open(os.path.join(r32, "meta.json")))
for ro in ("R1", "R2"):
    for f in os.listdir(os.path.join(r32, ro)):
        a = np.load(os.path.join(r32, ro, f)); assert a.dtype == np.float16; np.save(os.path.join(r32, ro, f), a.astype(np.float32))
meta.update(dtype="float32", states_stored_dtype="float32", fp32_storage=dict(reason="test"))
json.dump(meta, open(os.path.join(r32, "meta.json"), "w"))
res = {}
for nm, r in (("fp16", r16), ("fp32", r32)):
    out = os.path.join(work, "out_" + nm)
    q = subprocess.run([sys.executable, "-I", os.path.join(S1, "analyze.py"), "--root", r, "--out", out, "--dev", "--readouts", "R2", "--bands", "early", "--K", "2", "--B", "8", "--power-K", "4", "--power-B", "8", "--power-refs", "0.5", "--no-descriptive"],
                       capture_output=True, text=True, env=dict(os.environ, OMP_NUM_THREADS="1"))
    assert q.returncode == 0, q.stderr[-800:]
    res[nm] = json.load(open(os.path.join(out, "results.json")))["cells"]["R2/early"]
c16, c32 = res["fp16"], res["fp32"]
for k in ("stats", "verdict"):
    assert json.dumps(c16[k], sort_keys=True) == json.dumps(c32[k], sort_keys=True), k
print("ok: analyze.py (FINAL, unchanged) gives identical R2/early stats and verdict from float32 and float16 files holding the same values; a_fe", c32["stats"]["a_fe"])
print("FP32 STORAGE TESTS PASSED")
