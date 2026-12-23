#!/usr/bin/env python3
"""Recompute numbers of the paper (Sections 4.1 to 4.3, Appendices A.1 and A.2, Table 2) from the files of
this repository, and print: paper value / recomputed value / match.

Standard library only. Run from anywhere:   python3 -I check_tables.py

Every "recomputed" value is derived here from files under correction_2026/results, correction_2026/reanalyses
and m3_pilot/stimuli. Only the "paper" column is typed in. Items that cannot be recomputed from the files
shipped here are listed at the end, with the reason.
"""
import csv
import json
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results", "sweep")
RE = os.path.join(HERE, "reanalyses", "recheck_2026-12-20")
STIM = os.path.join(HERE, "..", "m3_pilot", "stimuli", "m3_discrimination_stimuli.json")

summary = json.load(open(os.path.join(R, "summary.json")))
cells = list(csv.DictReader(open(os.path.join(R, "outcome_by_model_and_place.csv"))))
steps = list(csv.DictReader(open(os.path.join(R, "step_at_100.csv"))))


# ---------------------------------------------------------------- statistics
def binom_cdf(k, n, p):
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(0, k + 1))


def clopper_pearson(k, n, alpha=0.05):
    """Exact two-sided interval, by bisection on the binomial tail."""
    def solve(f, target):
        lo, hi = 0.0, 1.0
        for _ in range(200):
            mid = (lo + hi) / 2
            if f(mid) > target:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2
    lower = 0.0 if k == 0 else solve(lambda p: -(1 - binom_cdf(k - 1, n, p)), -alpha / 2)
    upper = 1.0 if k == n else solve(lambda p: binom_cdf(k, n, p), alpha / 2)
    return lower, upper


def _fix(v):
    return v if abs(v) > 1e-300 else 1e-300


def _betacf(a, b, x):
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 / _fix(1.0 - qab * x / qap)
    h = d
    for m in range(1, 500):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 / _fix(1.0 + aa * d)
        c = _fix(1.0 + aa / c)
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 / _fix(1.0 + aa * d)
        c = _fix(1.0 + aa / c)
        de = d * c
        h *= de
        if abs(de - 1.0) < 1e-14:
            break
    return h


def betai(a, b, x):
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
                  + a * math.log(x) + b * math.log(1 - x))
    if x < (a + 1) / (a + b + 2):
        return bt * _betacf(a, b, x) / a
    return 1 - bt * _betacf(b, a, 1 - x) / b


def t_cdf(t, df):
    p = 0.5 * betai(df / 2, 0.5, df / (df + t * t))
    return 1 - p if t > 0 else p


def t_quantile(q, df):
    lo, hi = 0.0, 100.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if t_cdf(mid, df) < q:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


# ---------------------------------------------------------------- reporting
rows = []


def report(item, paper, got, ok=None, note=""):
    if ok is None:
        ok = str(paper) == str(got)
    rows.append((item, str(paper), str(got), "yes" if ok else "NO", note))


def rng(x, d=2):
    return f"{min(x):.{d}f} to {max(x):.{d}f}"


def sel(**kw):
    return [r for r in cells if all(r[k] == v for k, v in kw.items())]


REG = dict(position="token_after_number", layers="early", range="1-557")  # registered cell

# ================================================================ 4.1 and Table 1
reg = sel(**REG)
n_models = len(reg)
x = sum(r["outcome"] == "compressed" for r in reg)
hs1 = summary["hs1"]
report("4.1 registered models", 17, n_models)
report("4.1 models meeting the criterion (token after number, early, 1-557)", 11, x)
x_json = sum(r["status"] == "compressive" for r in hs1["rows"] if r["role"] == "T1" and not r["seen"])
report("4.1 same count from summary.json (independent file)", 11, x_json)
report("Table 1: number needed for a general claim (k)", 15, hs1["k"])
fams = {}
for r in reg:
    f = fams.setdefault(r["family"], [0, 0])
    f[1] += 1
    f[0] += r["outcome"] == "compressed"
majority = all(a * 2 > b for a, b in fams.values())
report("4.1 more than half in every family", "no", "yes" if majority else "no")
report("Table 1: both conditions met", "no", "yes" if (x >= hs1["k"] and majority) else "no")
lo, hi = clopper_pearson(x, n_models)
report("4.1 exact 95% interval for 11 of 17", "0.38 to 0.86", f"{lo:.2f} to {hi:.2f}")
for fam, paper in (("Llama", "4 of 4"), ("OLMo", "3 of 4"), ("Granite", "2 of 3"), ("Pythia", "2 of 6")):
    report(f"4.1 family count, {fam}", paper, f"{fams[fam][0]} of {fams[fam][1]}")
py = [float(r["ratio_to_reference"]) for r in reg if r["family"] == "Pythia"]
report("4.1 Pythia estimates (fraction of reference)", "0.07 to 0.40", rng(py))
other_c = [float(r["ratio_to_reference"]) for r in reg if r["family"] != "Pythia" and r["outcome"] == "compressed"]
report("4.1 compressed non-Pythia models (fraction of reference)", "1.34 to 2.18", rng(other_c))
margin = {r["key"]: r["margin"] for r in hs1["rows"]}
below = [r["model"] for r in reg if r["family"] == "Pythia" and r["outcome"] != "compressed"
         and margin[r["model"]] > 0 and float(r["ratio_to_reference"]) < 0.25]
report("4.1 Pythia models above the noise threshold but below 0.25", 3, len(below),
       note="operational reading of 'reliably above zero': margin over noise threshold > 0 and ratio < 0.25: " + ", ".join(below))
b2 = summary["hs2"]["m555"]["primary"]
tq = t_quantile(0.975, b2["df"])
ci = (b2["b"] - tq * b2["se"], b2["b"] + tq * b2["se"])
report("4.1 size question: models used", 19, b2["n"])
report("4.1 size question: change per tenfold in parameters", -0.15, round(b2["b"], 2))
report("4.1 size question: 95% interval", "-0.56 to 0.27", f"{ci[0]:.2f} to {ci[1]:.2f}",
       note=f"from b, se and df={b2['df']} (t={tq:.3f}); stored interval {b2['ci'][0]:.2f} to {b2['ci'][1]:.2f}")

# ================================================================ Table 2
t3 = {("token_after_number", "early"): "After the number, early layers (registered)",
      ("token_after_number", "late"): "After the number, late layers",
      ("number_itself", "early"): "At the number, early layers",
      ("number_itself", "late"): "At the number, late layers"}
paper_t3 = {("token_after_number", "early"): (11, 1, 5), ("token_after_number", "late"): (15, 2, 0),
            ("number_itself", "early"): (3, 10, 4), ("number_itself", "late"): (13, 3, 1)}
for key, label in t3.items():
    sub = sel(position=key[0], layers=key[1], range="1-557")
    got = tuple(sum(r["outcome"] == o for r in sub) for o in ("compressed", "cannot_tell", "below_criterion"))
    report(f"Table 2: {label} (compressed, cannot tell, below), n={len(sub)}", paper_t3[key], got)
g = {k: sum(r["outcome"] == "compressed" for r in sel(position=k[0], layers=k[1], range="1-999")) for k in t3}
ng = len(sel(position="token_after_number", layers="early", range="1-999"))
nonpy = [r for r in reg if r["family"] != "Pythia"]
c_nonpy = sum(r["outcome"] == "compressed" for r in nonpy)
report("4.1 1-999: models in the comparison", 11, ng)
report("4.1 1-999: registered row", "9 of 11", f"{g[('token_after_number','early')]} of {ng}")
report("4.1 same 11 models on 1-557, registered row", "9 of 11", f"{c_nonpy} of {len(nonpy)}")
report("4.1 1-999: both late-layer rows", "4 of 11 and 4 of 11",
       f"{g[('token_after_number','late')]} of {ng} and {g[('number_itself','late')]} of {ng}")
report("4.1 models outside Pythia in the registered row", "9 of 11", f"{c_nonpy} of {len(nonpy)}")

# the outcome CSV against the per-model result files written by the registered analysis
def category(v):
    return "compressed" if v.startswith("compressive") else "cannot_tell" if v.startswith("place-or-format") else "below_criterion"


agree = 0
for r in cells:
    grid = {"1-557": "m555", "1-999": "g999"}[r["range"]]
    pos = "R2" if r["position"] == "token_after_number" else "R1"
    d = json.load(open(os.path.join(R, "per_model", f"{r['model']}_{grid}.json")))
    agree += category(d["cells"][f"{pos}/{r['layers']}"]["verdict"]["ctx"]["verdict"]) == r["outcome"]
report("Table 2 and 1-999 rows: outcomes that agree with the per-model files", f"{len(cells)} of {len(cells)}", f"{agree} of {len(cells)}")

# ================================================================ 4.2
wf = summary["wf"]
regkeys = [r["key"] for r in hs1["rows"] if r["role"] == "T1" and not r["seen"]]
cs = [f"{m}|{c}" for m in regkeys for c in ("R2_early", "R2_late")]
report("4.2 model x layer-band cells (17 models)", 34, len(cs))
for tgt, paper in (("ln", "-0.20 to 0.13"), ("sqrt", "-0.68 to -0.48"), ("lin", "-1.09 to -0.70")):
    report(f"4.2 slope range, {tgt} readout", paper, rng([wf[k][tgt]["wf"] for k in cs]),
           note="paper writes sqrt as -0.48 to -0.68 and lin as -0.70 to -1.09 (same ranges)")
report("4.2 decoder-free slope range", "-0.015 to 0.022", rng([wf[k]["decoder_free"]["slope"] for k in cs], 3))

sim = open(os.path.join(R, "simulated_constant_spread.md")).read()
report("4.2 simulated code with constant spread: slope with ln, sqrt, n", "-0.03, -0.50, -0.89",
       ", ".join(f"{float(re.search(r'C_rich [|] ' + t + r' [|] (-?[0-9.]+)', sim).group(1)):.2f}" for t in ("ln", "sqrt", "lin")),
       note="read from a stored simulation report")

# ================================================================ 4.3
tally = summary["hs3_tally"]
npres = sum(r["step_present"] == "True" for r in steps)
report("4.3 models in the step test", 11, len(steps))
report("4.3 models with the step at 100 (all criteria)", 10, npres)
report("4.3 same count from summary.json hs3_tally", 10, tally["X"])
exc = [r["model"] for r in steps if r["step_present"] != "True"]
gsize = {r["model"]: float(re.search(r"-(\d+)b-", r["model"]).group(1)) for r in steps if r["family"] == "Granite"}
report("4.3 the exception", "largest Granite model",
       "largest Granite model" if exc and exc == [max(gsize, key=gsize.get)] else ", ".join(exc),
       note="exception found: " + ", ".join(exc))
report("4.3 Bonferroni over 11 tests, models passing (other hundreds)", 5,
       sum(r["passes_bonferroni_t_H"] == "True" for r in steps))
bj = json.load(open(os.path.join(RE, "hs3_recheck_summary.json")))
report("4.3 same count from the recheck summary", 5, bj["count_bonf_tH"])
gran = summary["randinit"]["Granite"]
report("4.3 untrained Granite copies meeting the step criteria", "1 of 3", f"{gran['n_present']} of {gran['K']}")

# ================================================================ 3.1 behaviour
g6 = json.load(open(os.path.join(RE, "g6_recheck.json")))
accs = [round(100 * g6["raw_by_ratio"][k]["acc"]) for k in ("1.05", "1.1", "1.2", "1.5", "2.0", "3.0")]
report("A.1 accuracy at ratios 1.05, 1.1, 1.2, 1.5, 2, 3 (%)", "75, 72, 75, 77, 83, 89", ", ".join(map(str, accs)))
txt = open(os.path.join(RE, "a20_recheck.out")).read()
rat = re.findall(r"ratio a_fe/a_ref recomputed (-?[\d.]+)", txt)
report("A.1 compressed component at the number, late layers, 1-557 / 1-999 (Llama-3-8B-Instruct)", "0.03 / -0.02",
       " / ".join(f"{float(v):.2f}" for v in rat), note="read from a stored script output, not recomputed from hidden states")

# ================================================================ Table 3 and 3.2: decision-task prompts
if os.path.exists(STIM):
    trials = json.load(open(STIM))["trials"]
    cross_more = other_more = n_cross = n_other = n_dec = 0
    for t in trials:
        p = t["prompts"]["order1"]
        a, b = re.findall(r"[AB]\) (\S+?)(?: or|\?)", p["prompt"])
        larger, smaller = (b, a) if p["correct"] == "B" else (a, b)
        more = len(larger.split(".")[0]) > len(smaller.split(".")[0])
        if t["position_collapsed"] == "cross_boundary":
            n_cross += 1
            cross_more += more
        else:
            n_other += 1
            other_more += more
        n_dec += ("." in a) or ("." in b)
    report("Table 3: crossing pairs where the larger number has more digits before the point", "299 of 300", f"{cross_more} of {n_cross}")
    report("Table 3: other pairs where the larger number has more digits before the point", "2 of 600", f"{other_more} of {n_other}")
    report("A.2 pairs in the decision task shown with a decimal", "880 of 900", f"{n_dec} of {len(trials)}")
else:
    print("m3_pilot/stimuli/m3_discrimination_stimuli.json not found; prompt checks skipped")

# ---------------------------------------------------------------- print
w = [min(max(len(r[i]) for r in rows), m) for i, m in ((0, 86), (1, 26), (2, 30))]
print(f"{'item':<{w[0]}} | {'paper':<{w[1]}} | {'recomputed':<{w[2]}} | match")
print("-" * (sum(w) + 16))
for item, paper, got, ok, note in rows:
    print(f"{item:<{w[0]}} | {paper:<{w[1]}} | {got:<{w[2]}} | {ok}")
    if note:
        print(f"{'':<{w[0]}}   note: {note}")
bad = [r for r in rows if r[3] != "yes"]
print(f"\n{len(rows) - len(bad)} of {len(rows)} items match.")
for r in bad:
    print("  NOT MATCHING:", r[0], "| paper:", r[1], "| recomputed:", r[2])

print("""
Not recomputable from the files in this repository
- The per-model result files start from hidden states, which are not included. The per-model files behind the
  slopes in 4.2 and the step in 4.3 are not included either; those numbers come from summary.json.
- Appendix A.1 geometry with 999 numbers (0.03 and -0.02 are only read from a stored output), the simulation
  detection rates, Appendix A.2 (re-analysis of the six models), Appendix A.3 and Section 4.4: scripts and outputs are in
  reanalyses/ and results/bisection/, but they are not rerun here.
- The Mistral figure (98.8% of 413 pairs, and the scoring tie in 1,500 trials) comes from raw trial files of
  the first preprint, in results/paradigm_b of this repository; it is not recomputed here.
- 'Reliably above zero' in 4.1 uses the stated operational reading.""")
sys.exit(1 if bad else 0)
