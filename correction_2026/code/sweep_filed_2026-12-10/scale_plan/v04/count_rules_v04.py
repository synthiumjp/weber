"""v0.4: exact (no Monte Carlo) size and power of the H-S1 count rule, and the pre-registered k(N) table calibrated at within-family rho = 0.2.
Model (same as count_rules_v03.py): each family f with n_f new models has X_f ~ BetaBinomial(n_f, p, rho) (rho = intra-family correlation; rho = 0 is Binomial).
Rule: claim iff X = sum X_f >= k AND in every family with >= 3 models strictly more than half are compressive (families with < 3 models exempt).
k(composition) = smallest k whose exact size at p0 = 0.6, rho = 0.2 is <= 0.05. Size and power are then reported at rho = 0, 0.2, 0.4.
Usage: python -I count_rules_v04.py   (writes count_rules_v04.md and .json beside this file; seconds on one core)"""
import itertools, json, os, functools
import numpy as np
from scipy import stats
HERE = os.path.dirname(os.path.abspath(__file__))
FULL = (4, 4, 6, 3)  # Llama, OLMo, Pythia, Granite (new confirmatory models)
FAM = ("Llama", "OLMo", "Pythia", "Granite")

@functools.lru_cache(None)
def pmf(n, p, rho):
    x = np.arange(n + 1)
    if rho <= 0: return tuple(stats.binom.pmf(x, n, p))
    return tuple(stats.betabinom.pmf(x, n, p * (1 - rho) / rho, (1 - p) * (1 - rho) / rho))

@functools.lru_cache(None)
def dist(fs, p, rho, conj=True):
    """pmf over total X of the event 'family clause satisfied' (conj=True) or of X alone (conj=False)"""
    fs = tuple(n for n in fs if n > 0)
    out = np.zeros(sum(fs) + 1)
    for xs in itertools.product(*[range(n + 1) for n in fs]):
        if conj and not all((2 * x > n) or n < 3 for n, x in zip(fs, xs)): continue
        out[sum(xs)] += np.prod([pmf(n, p, rho)[x] for n, x in zip(fs, xs)])
    return tuple(out)

def tail(fs, p, rho, k, conj=True): return float(sum(dist(tuple(fs), p, rho, conj)[k:]))
def k_cal(fs, rho_cal=0.2, a=0.05, p0=0.6):
    for k in range(sum(fs) + 1):
        if tail(fs, p0, rho_cal, k) <= a: return k
    return None
def row(fs, k=None):
    k = k_cal(fs) if k is None else k
    r = dict(fams=list(fs), N=sum(fs), k=k)
    if k is None: return r
    for rho in (0.0, 0.2, 0.4):
        r[f"size_rho{rho}"] = tail(fs, 0.6, rho, k)
        for p in (0.8, 0.9, 0.95): r[f"pow{p}_rho{rho}"] = tail(fs, p, rho, k)
    return r

if __name__ == "__main__":
    out = {}; L = []
    # (a) reproduction of the review's table (registered v0.3 k vs k calibrated at rho = 0.2)
    L += ["## A. Reproduction of the review's exact numbers (conjunction included)", "",
          "| design (Llama/OLMo/Pythia/Granite) | rule | size rho 0 / 0.2 / 0.4 | power p=0.9 rho 0 / 0.2 / 0.4 | power p=0.95 rho 0.2 |", "|---|---|---|---|---|"]
    for fs, k, tag in (((4, 4, 6, 3), 14, "v0.3 k=14"), ((4, 4, 6, 3), 15, "**v0.4 k=15**"), ((4, 4, 6), 12, "v0.3 k=12"), ((4, 4, 6), 13, "k=13"),
                       ((4, 4, 2, 3), 12, "k=12"), ((4, 4, 3), 10, "k=10"), ((4, 4, 3), 11, "k=11"), ((4, 4), 8, "k=8")):
        r = row(fs, k); out[f"A|{fs}|{k}"] = r
        L.append(f"| {fs} N={sum(fs)} | {tag} | {r['size_rho0.0']:.3f} / {r['size_rho0.2']:.3f} / {r['size_rho0.4']:.3f} | {r['pow0.9_rho0.0']:.2f} / {r['pow0.9_rho0.2']:.2f} / {r['pow0.9_rho0.4']:.2f} | {r['pow0.95_rho0.2']:.2f} |")
    # (b) all compositions reachable by dropping models from (4,4,6,3), N = 10..17
    comps = {}
    for fs in itertools.product(*[range(n + 1) for n in FULL]):
        if 10 <= sum(fs) <= 17: comps[fs] = row(fs)
    L += ["", "## B. k(N) calibrated at rho = 0.2, every composition reachable by exclusions from 4/4/6/3 (N = 17 .. 10)", "",
          "Columns: N; composition Llama/OLMo/Pythia/Granite; k; exact size at p0 = 0.6 for rho = 0 / 0.2 / 0.4; power at true rate 0.9 for rho = 0 / 0.2 / 0.4. Families with fewer than 3 models are exempt from the majority clause.", ""]
    L += ["### B1. Summary by N (min-max over compositions)", "", "| N | n compositions | k (min-max) | size rho=0.2 (min-max) | size rho=0.4 (min-max) | power p=0.9 rho=0.2 (min-max) |", "|---|---|---|---|---|---|"]
    for N in range(17, 9, -1):
        rs = [r for fs, r in comps.items() if sum(fs) == N and r["k"] is not None]
        ks = [r["k"] for r in rs]; s2 = [r["size_rho0.2"] for r in rs]; s4 = [r["size_rho0.4"] for r in rs]; p9 = [r["pow0.9_rho0.2"] for r in rs]
        L.append(f"| {N} | {len(rs)} | {min(ks)}-{max(ks)} | {min(s2):.3f}-{max(s2):.3f} | {min(s4):.3f}-{max(s4):.3f} | {min(p9):.2f}-{max(p9):.2f} |")
        out[f"B1|{N}"] = dict(n=len(rs), kmin=min(ks), kmax=max(ks), size02=[min(s2), max(s2)], size04=[min(s4), max(s4)], pow09_02=[min(p9), max(p9)])
    NAMED = [  # (N, composition, what it corresponds to)
        ((4, 4, 6, 3), "full set"),
        ((3, 4, 6, 3), "Llama-3.2-3B refused (or any one Llama model excluded)"), ((4, 3, 6, 3), "one OLMo model excluded (e.g. Olmo-3-32B)"),
        ((4, 4, 5, 3), "one Pythia model excluded"), ((4, 4, 6, 2), "one Granite model excluded (e.g. 30B)"),
        ((3, 3, 6, 3), "Llama-70B and one OLMo excluded"), ((4, 4, 4, 3), "Pythia 12b and 6.9b excluded"), ((4, 4, 6, 0), "Granite family dropped (selfcheck or licence)"),
        ((3, 4, 6, 0), "Granite dropped and one Llama excluded"), ((0, 4, 6, 3), "all Llama declined"),
        ((3, 3, 3, 2), "minimum viable set with the 70B (Llama 3.2-1B, 3.1-8B, 3.1-70B; OLMo 2-1B, 2-7B, 2-13B; Pythia 160m, 1b, 6.9b; Granite 3B, 8B)"),
        ((2, 3, 3, 2), "minimum viable set without the 70B")]
    L += ["", "### B2. Named compositions", "", "| N | Llama/OLMo/Pythia/Granite | k | size rho 0 / 0.2 / 0.4 | power p=0.9 rho 0 / 0.2 / 0.4 | power p=0.8 rho 0.2 | case |", "|---|---|---|---|---|---|---|"]
    seen = set()
    for fs, what in NAMED:
        if (fs, what) in seen: continue
        seen.add((fs, what)); r = row(fs)
        if r["k"] is None: L.append(f"| {sum(fs)} | {'/'.join(map(str, fs))} | none | - | - | - | {what} |"); continue
        out[f"B2|{fs}"] = r
        L.append(f"| {r['N']} | {'/'.join(map(str, fs))} | {r['k']} | {r['size_rho0.0']:.3f} / {r['size_rho0.2']:.3f} / {r['size_rho0.4']:.3f} | {r['pow0.9_rho0.0']:.2f} / {r['pow0.9_rho0.2']:.2f} / {r['pow0.9_rho0.4']:.2f} | {r['pow0.8_rho0.2']:.2f} | {what} |")
    L += ["", "### B3. Every composition with N = 13 .. 17", "", "| N | L/O/P/G | k | size rho 0 / 0.2 / 0.4 | power p=0.9 rho 0 / 0.2 / 0.4 |", "|---|---|---|---|---|"]
    for fs in sorted([f for f in comps if 13 <= sum(f) <= 17], key=lambda f: (-sum(f), f)):
        r = comps[fs]; out[f"B3|{fs}"] = r
        L.append(f"| {r['N']} | {'/'.join(map(str, fs))} | {r['k']} | {r['size_rho0.0']:.3f} / {r['size_rho0.2']:.3f} / {r['size_rho0.4']:.3f} | {r['pow0.9_rho0.0']:.2f} / {r['pow0.9_rho0.2']:.2f} / {r['pow0.9_rho0.4']:.2f} |")
    # (c) interim stop probabilities, first six models, stop iff <= 3 compressive (no family clause)
    L += ["", "## C. Interim look: P(stop) = P(X <= 3 of 6), beta-binomial per family, rho = 0 / 0.2 / 0.4", "", "| first-six composition | p = 0.9 | p = 0.8 | p = 0.6 |", "|---|---|---|---|"]
    for name, fs in (("order 1 (Pythia 2, OLMo 2, Llama 1, Granite 1)", (2, 2, 1, 1)), ("Granite family dropped: Pythia 2, OLMo 2, Llama 1, + pythia-410m (Pythia 3, OLMo 2, Llama 1)", (3, 2, 1)),
                     ("all Llama declined: Pythia 2, OLMo 2, Granite 1, + pythia-410m (Pythia 3, OLMo 2, Granite 1)", (3, 2, 1))):
        cells = []
        for p in (0.9, 0.8, 0.6):
            cells.append(" / ".join(f"{sum(dist(fs, p, rho, False)[:4]):.3f}" for rho in (0.0, 0.2, 0.4)))
        out[f"C|{name}"] = cells; L.append(f"| {name} | " + " | ".join(cells) + " |")
    # (d) H-S3 tally (descriptive): P(X >= 10 of 11) and P(X >= 7 of 8) at per-model pass rate, independent models
    L += ["", "## D. H-S3 descriptive tally: probability that at least 10 of 11 (or 8 of 8) G999 models are 'present', independent models, per-model pass rate q", "", "| per-model pass rate q | P(X>=10 of 11) | P(X=8 of 8) |", "|---|---|---|"]
    for q in (0.75, 0.80, 0.85, 0.90, 0.94):
        L.append(f"| {q} | {stats.binom.sf(9, 11, q):.2f} | {q**8:.2f} |"); out[f"D|{q}"] = [float(stats.binom.sf(9, 11, q)), q ** 8]
    open(os.path.join(HERE, "count_rules_v04.md"), "w").write("\n".join(L) + "\n"); json.dump(out, open(os.path.join(HERE, "count_rules_v04.json"), "w"), indent=1)
    print("\n".join(L))
