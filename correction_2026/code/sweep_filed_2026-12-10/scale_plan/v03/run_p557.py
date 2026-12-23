"""v6 task 5: full v5 rule at d = 4096, G999 x 30 contexts, realistic noise, snr 1, K per kind, calibration surrogate = random projection of the data to max_cal_dim = 2048
(study1 route: analyze.project_for_cal, one layer). Statistics and bootstrap CIs on the full d = 4096 data. Reports wall time per stage and, with /usr/bin/time -v, peak RSS.
usage: run_v6_d4096.py TAG SPLIT R0:R1 label[,label] KMAX KPOW WORKERS [MAXCAL=2048]  -> out/v6_full_<TAG>.jsonl (same row format as run_v6_full, plus d)"""
import os, sys, json, time
os.environ["OMP_NUM_THREADS"] = "1"; os.environ["OPENBLAS_NUM_THREADS"] = "1"; os.environ["MKL_NUM_THREADS"] = "1"
ROOT = os.environ.get("CONSOLIDATED_ROOT") or os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))   # repo root (override: CONSOLIDATED_ROOT)
sys.path.insert(0, os.path.join(ROOT, "numcode")); sys.path.insert(0, os.path.join(ROOT, "study1"))
import numpy as np, resource
sys.path.insert(0, os.path.join(ROOT, "numcode", "validation")); import memgate; memgate.wait(int(os.environ.get("V6_NEED_MB", 3500)))
from numcode import CVDist, codes5, h1rule, noisecal as nc, ampctl as ac
import numpy as np
G557 = np.array([n for n in range(1, 558) if n not in (531, 541)])   # Pythia grid (Study 2 carrier check)
G999 = G557          # every use below is the Pythia grid
import analyze as an
tag, split = sys.argv[1], int(sys.argv[2]); r0, r1 = [int(x) for x in sys.argv[3].split(":")]; labels = sys.argv[4].split(",")
KMAX, KP, W = int(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7]); MCD = int(sys.argv[8]) if len(sys.argv) > 8 else 2048
D_ = int(os.environ.get("D", 2048)); snr = 1.0
OUT = os.path.join(ROOT, "scale_plan", "v03", "out", f"p557_{tag}.jsonl")
done = set()
if os.path.exists(OUT):
    for l in open(OUT):
        r = json.loads(l); done.add((r["label"], r["rep"]))
rss = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
for rep in range(r0, r1):
    for lab in labels:
        if (lab, rep) in done:
            continue
        t0 = time.time()
        H, Z, info = codes5.make_dataset(lab, rep, split, snr, d=D_, nums=G557)
        tg = time.time() - t0; rss_gen = rss()
        cv = CVDist(H, dtype=np.float32)
        st = h1rule.h1_stats(cv, G999, B=24, seed=rep + 5, modes=("raw", "fe"))
        dl, Lv = ac.eps_c_diffs(ac.D_from_C(ac.cv_gram(cv)), G999)
        pf = dict(p_flip=ac.signflip_p(dl, 4000, seed=rep), c_L1=float(dl[Lv == 1].mean()), c_L2=float(dl[Lv == 2].mean()))
        t1 = time.time(); del cv; rss_stats = rss()
        Hc = an.project_for_cal(H, MCD, 17); del H
        Hc = Hc.astype(np.float32); t2 = time.time()
        sd = info["seeds"][0] % 100003
        fit, nulls = h1rule.calibrate_v6(Hc, G999, K=KMAX, seed=sd, workers=W)
        t3 = time.time(); del Hc; rss_calib = rss()
        thr = {rule: h1rule.thresholds_v5(nulls, "fe", rule) for rule in ("z3", "max")}
        pw = h1rule.power_v6(fit, G999, thr["z3"], 0.5, K=KP, B=24, seed=sd, workers=W)
        row = dict(variant=None, d=D_, max_cal_dim=MCD, label=lab, snr=snr, rep=rep, split=split, truth=info["truth"], group=info["group"], K=KMAX, Kpow=KP,
                   point=st["point"], ci=st["ci"], thr=thr, **pf, fit=dict(power=fit.power, r=fit.meta["r"], bulk=fit.bulk),
                   nulls={l: [{k: float(v) for k, v in r.items()} for r in rs] for l, rs in nulls.items()}, pow_rows=pw,
                   secs=dict(generate=round(tg, 1), stats=round(t1 - t0 - tg, 1), project=round(t2 - t1, 1), calib=round(t3 - t2, 1), power=round(time.time() - t3, 1), total=round(time.time() - t0, 1)),
                   peak_rss_gb=round(rss(), 2), rss_after=dict(generate=round(rss_gen, 2), stats=round(rss_stats, 2), calib=round(rss_calib, 2)))
        with open(OUT, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(lab, rep, row["secs"], row["peak_rss_gb"], flush=True)
