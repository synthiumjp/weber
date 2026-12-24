"""Test of padded_probe.analyze on synthetic states (WSL, seconds), and of padded_probe.extract with a tiny random model (Studio, with --mlx).
Synthetic states: plain item embedding = u*ln n + v*[n >= 100]*J + context noise; padded = same ln-n axis (so the manipulation check must pass) + a constant format offset.
Checks: (a) manipulation check passes (r2 >= 0.5); (b) a jump injected at the plain 99|100 boundary raises comparison (4) well above the 009|010 pad comparison and its CI excludes 0;
(c) with NO jump and an axis-free padded code the manipulation check fails and the comparisons are flagged not interpreted.
python -I test_padded_probe.py WORKDIR [--mlx INPUTS_DIR CONTEXTS]"""
import json, os, shutil, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
import padded_probe as PP
class A: pass
def synth(work, jump, padded_axis=True, seed=0, C=30, d=96, L=2):
    rng = np.random.default_rng(seed); ks = PP.keys(); X = np.zeros((len(ks), C, L, d), np.float16); u = rng.normal(size=d); v = rng.normal(size=d); f = rng.normal(size=d); w = rng.normal(size=d)
    ctx = rng.normal(size=(C, d)) * 0.5
    for i, k in enumerate(ks):
        n = int(k[2:]); sig = u * np.log(n) * 1.0
        if k.startswith("p:") and n >= 100: sig = sig + v * jump
        if k.startswith("z:"): sig = (sig if padded_axis else w * rng.normal()) + f * 2.0
        if k.startswith("p:") and n >= 100: sig = sig + 0.0
        for l in range(L): X[i, :, l, :] = (sig[None] + ctx + rng.normal(size=(C, d)) * 0.8).astype(np.float16)
    os.makedirs(work, exist_ok=True); np.save(os.path.join(work, "R2.npy"), X)
    json.dump(dict(keys=ks, layers=[1, 3], tag="synthetic", bands="early", n_ctx=C, d=d), open(os.path.join(work, "meta.json"), "w"))
def run(work, **kw):
    a = A(); a.states = work; a.out = os.path.join(work, "res"); a.B = 40; a.seed = 0; return PP.analyze(a)
if __name__ == "__main__":
    work = sys.argv[1]; shutil.rmtree(work, ignore_errors=True)
    synth(os.path.join(work, "s1"), jump=1.5); r = run(os.path.join(work, "s1")); c = {x["name"][:3]: x for x in r["comparisons"]}
    assert r["manipulation_check"]["carries_axis"], r["manipulation_check"]
    assert c["(4)"]["ci"][0] > 0.2 and c["(4)"]["lnR"] > c["(1)"]["lnR"] + 0.2 and c["(4)"]["lnR"] > c["(2)"]["lnR"], (c["(4)"], c["(1)"])
    print("ok: manipulation check passes (padded r2 %.2f); injected plain jump: ln R(4) %.2f [%.2f, %.2f] vs pad 009|010 %.2f" % (r["manipulation_check"]["padded_r2"], c["(4)"]["lnR"], *c["(4)"]["ci"], c["(1)"]["lnR"]))
    assert r["direction_probe"]["plain_cv_accuracy"] > 0.9; print("ok: 2- vs 3-digit direction cv accuracy %.2f, padded share on 3-digit side %.2f" % (r["direction_probe"]["plain_cv_accuracy"], r["direction_probe"]["share_padded_on_3digit_side"]))
    synth(os.path.join(work, "s2"), jump=0.0, padded_axis=False); r2 = run(os.path.join(work, "s2"))
    assert not r2["manipulation_check"]["carries_axis"] and not any(x["interpreted"] for x in r2["comparisons"]); print("ok: axis-free padded code -> manipulation check fails (r2 %.2f), comparisons not interpreted" % r2["manipulation_check"]["padded_r2"])
    if "--mlx" in sys.argv:
        i = sys.argv.index("--mlx"); inp, ctxf = sys.argv[i + 1], sys.argv[i + 2]
        import test_tiny_arch as T
        m = os.path.join(work, "tiny"); T.build_tiny(os.path.join(inp, "Meta-Llama-3-8B"), m)
        e = A(); e.model = m; e.tag = "Meta-Llama-3-8B"; e.contexts = ctxf; e.out = os.path.join(work, "tiny_states"); e.bands = "early"; e.mlx_dtype = "float32"
        import layer_table; saved = layer_table.entry; layer_table.entry = lambda tag: dict(early=[1, 2], late=[3, 4])         # the tiny model has 4 blocks
        PP.extract(e); layer_table.entry = saved
        X = np.load(os.path.join(e.out, "R2.npy")); assert X.shape == (len(PP.keys()), 30, 2, 64) and np.isfinite(X.astype(np.float32)).all() and np.any(X != 0)
        pos = np.load(os.path.join(e.out, "positions.npy")); assert np.all(pos[:, :, 1] == pos[:, :, 0] + 1)
        a = A(); a.states = e.out; a.out = os.path.join(work, "tiny_res"); a.B = 5; a.seed = 0; PP.analyze(a); print("ok: tiny-model extract + analyze run end to end, shape", X.shape)
    print("PADDED PROBE TESTS PASSED")
