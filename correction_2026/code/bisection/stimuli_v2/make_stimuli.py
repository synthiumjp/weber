#!/usr/bin/env python
"""Stimuli of the bisection experiment. Deterministic: fixed pair list, probes drawn with a fixed seed. No model, no tokenizer.
Writes pairs.csv, probes.csv, design.json, EXAMPLE_PROMPTS.md and MANIFEST.sha256 next to this file.
Pass index: (pair, probe, frame, assignment, order). Version 2. 38 pairs: 30 fit pairs and 2 descriptive pairs across 100 for every model (common set); 6 more fit pairs (36 in all) for the models with single-token numerals to 999 (extended set)."""
import csv, hashlib, json, math, os, random
HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 20261219
MAX_PROBES = 64                      # interior probes per pair (all interior integers when there are fewer)
EXCLUDED = (531, 541)                # not single tokens for the Pythia tokenizer; never used as anchor or probe

# family, low anchor a, high anchor b.  R125/R2/R3/R4 (and R6, R8): equal ratio (R125 to within 0.2%); D240: equal difference 240. X100: across 100, description only.
# Common set (numerals at most 557): every model. Extended set (R6, R8; numerals up to 984): the ten models whose tokenizer has every numeral to 999 as one token.
PAIRS = [
    ("R125", 131, 164), ("R125", 167, 209), ("R125", 213, 266), ("R125", 271, 339), ("R125", 334, 418), ("R125", 427, 534),
    ("R2", 107, 214), ("R2", 156, 312), ("R2", 189, 378), ("R2", 247, 494),
    ("R3", 128, 384), ("R3", 142, 426), ("R3", 161, 483), ("R3", 184, 552),
    ("R4", 108, 432), ("R4", 113, 452), ("R4", 126, 504), ("R4", 132, 528), ("R4", 136, 544), ("R4", 139, 556),
    ("D240", 127, 367), ("D240", 163, 403), ("D240", 218, 458), ("D240", 313, 553),
    ("X100", 39, 196), ("X100", 57, 228),
    ("R6", 133, 798), ("R6", 137, 822), ("R6", 152, 912),
    ("R8", 116, 928), ("R8", 119, 952), ("R8", 123, 984),
    # version 2: six more ratio-1.25 pairs (appended, so that the probes of the pairs above are the same as in version 1)
    ("R125", 117, 146), ("R125", 149, 186), ("R125", 191, 239), ("R125", 241, 301), ("R125", 302, 377), ("R125", 379, 473),
]
EXTENDED = ("R6", "R8")
FIT_FAMILIES = ("R125", "R2", "R3", "R4", "D240", "R6", "R8")

TEMPLATES = {            # (demonstration line, separator between demonstrations, query up to the answer slot)
    "T1": ("Number {n}: {lab}", "\n", "Number {n}:"),
    "T2": ("Input: {n}\nOutput: {lab}", "\n\n", "Input: {n}\nOutput:"),
}
LABELS = {"arb": ("red", "blue"), "sem": ("low", "high")}
FRAMES = [("T1", "arb"), ("T1", "sem"), ("T2", "arb"), ("T2", "sem")]
# Orders of the 8 demonstrations (4 per anchor). L = low anchor, H = high anchor. o1 is the complement of o0 and o3 of o2, so every position holds each anchor in 2 of the 4 orders;
# the last demonstration is H, L, L, H and the first is L, H, L, H.
ORDERS = ["LHHLHLLH", "HLLHLHHL", "LHLHHLHL", "HLHLLHLH"]


def near_hundred(v):
    return min(v % 100, 100 - v % 100)

def check_pairs():
    """Constraints on the list: anchors are not multiples of 5, not 531 or 541, no anchor is used twice; for every fit pair of ratio 2 or more the geometric and the arithmetic mean
    lie at least 15 from a multiple of 100."""
    anchors = [v for _, a, b in PAIRS for v in (a, b)]
    assert len(set(anchors)) == len(anchors), "anchor used twice"
    for fam, a, b in PAIRS:
        assert a % 5 and b % 5 and a not in EXCLUDED and b not in EXCLUDED and len(set(str(a))) > 1 and len(set(str(b))) > 1, (a, b)
        m = means(a, b)
        if fam != "X100" and b / a >= 2: assert near_hundred(m["gm"]) >= 15 and near_hundred(m["am"]) >= 15, (fam, a, b, m)

def means(a, b):
    return dict(hm=2 * a * b / (a + b), gm=math.sqrt(a * b), am=(a + b) / 2)

def probes_for(a, b, rng):
    """Interior probes: all integers strictly between the anchors when there are at most MAX_PROBES of them, otherwise one integer drawn at random from each of MAX_PROBES
    equal-width bins. 531 and 541 are never drawn."""
    inner = [x for x in range(a + 1, b) if x not in EXCLUDED]
    if len(inner) <= MAX_PROBES: return inner
    out = []
    for k in range(MAX_PROBES):
        lo = a + 1 + (b - a - 1) * k / MAX_PROBES; hi = a + 1 + (b - a - 1) * (k + 1) / MAX_PROBES
        cand = [x for x in range(math.ceil(lo), math.ceil(hi)) if x not in EXCLUDED]
        out.append(rng.choice(cand))
    return sorted(set(out))

def label_of(anchor_is_high, labset, assign):
    """assign 0: the low anchor carries the first label of the set (red / low); assign 1: swapped."""
    lo_lab, hi_lab = LABELS[labset] if assign == 0 else LABELS[labset][::-1]
    return hi_lab if anchor_is_high else lo_lab

def prompt(a, b, x, frame, assign, order):
    """-> (context text up to the answer slot, label of the low anchor, label of the high anchor). The scored tokens are ' ' + label."""
    tmpl, labset = FRAMES[frame]; line, sep, query = TEMPLATES[tmpl]
    demos = [line.format(n=(b if c == "H" else a), lab=label_of(c == "H", labset, assign)) for c in ORDERS[order]]
    return sep.join(demos) + sep + query.format(n=x), label_of(False, labset, assign), label_of(True, labset, assign)

def build():
    check_pairs(); rng = random.Random(SEED); pairs, probes = [], []
    for j, (fam, a, b) in enumerate(PAIRS):
        m = means(a, b); pr = probes_for(a, b, rng)
        pairs.append(dict(pair=j, family=fam, a=a, b=b, ratio=round(b / a, 4), diff=b - a, hm=round(m["hm"], 2), gm=round(m["gm"], 2), am=round(m["am"], 2), n_interior=len(pr), in_fit=int(fam != "X100"), set="extended" if fam in EXTENDED else "common"))
        for x in [a] + pr + [b]: probes.append(dict(pair=j, x=x, kind="anchor" if x in (a, b) else "interior"))
    return pairs, probes

def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()

def main():
    pairs, probes = build()
    for name, rows in (("pairs.csv", pairs), ("probes.csv", probes)):
        with open(os.path.join(HERE, name), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    ext = {p["pair"] for p in pairs if p["set"] == "extended"}; per = len(FRAMES) * 2 * len(ORDERS)
    n_common = sum(r["pair"] not in ext for r in probes) * per; n_pass = len(probes) * per
    json.dump(dict(version=2, seed=SEED, max_probes=MAX_PROBES, templates=TEMPLATES, labels=LABELS, frames=FRAMES, orders=ORDERS, n_pairs=len(pairs), n_probe_cells=len(probes), n_passes_common_set=n_common, n_passes_with_extended_set=n_pass,
                   excluded=EXCLUDED), open(os.path.join(HERE, "design.json"), "w"), indent=1)
    j = 10; a, b = PAIRS[j][1], PAIRS[j][2]; x = 241; assert (a, b) == (128, 384) and any(r["pair"] == j and r["x"] == x for r in probes)
    with open(os.path.join(HERE, "EXAMPLE_PROMPTS.md"), "w") as f:
        f.write("# Example prompts, one per frame\n\nPair 128 and 384, probe 241, assignment 0 (low anchor carries the first label), order 0 (`LHHLHLLH`). The model is run on the text shown; "
                "the two scored tokens are the labels with a leading space. Assignment 1 swaps the two labels. Then one example of assignment 1 with order 1.\n")
        for fr in range(4):
            t, lo, hi = prompt(a, b, x, fr, 0, 0)
            f.write(f"\n## Frame {fr + 1}: template {FRAMES[fr][0]}, labels {FRAMES[fr][1]}\n\n```\n{t}\n```\n\nScored: logit(\" {hi}\") − logit(\" {lo}\") (label of the high anchor minus label of the low anchor).\n")
        t, lo, hi = prompt(a, b, x, 1, 1, 1)
        f.write(f"\n## Frame 2, assignment 1 (labels swapped), order 1 (`HLLHLHHL`)\n\n```\n{t}\n```\n\nScored: logit(\" {hi}\") − logit(\" {lo}\").\n")
    with open(os.path.join(HERE, "MANIFEST.sha256"), "w") as f:
        for name in ("make_stimuli.py", "pairs.csv", "probes.csv", "design.json", "EXAMPLE_PROMPTS.md", "frequencies.csv"): f.write(f"{sha(os.path.join(HERE, name))}  {name}\n")
    print(n_common, "passes (common set);", n_pass, "with the extended set;", len(probes), "probe cells")
    for p in pairs: print(p)

if __name__ == "__main__":
    main()
