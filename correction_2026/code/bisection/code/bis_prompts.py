#!/usr/bin/env python
"""Every prompt of the bisection experiment, built from the deposited stimuli (design.json, pairs.csv, probes.csv) and nothing else. No counts are written here: frames, labels, orders,
templates, pairs and probes all come from the files.

Stimulus set of a model: "common" (pairs whose `set` is common: every model) or "extended" (all pairs: models whose tokenizer has every numeral as one token).
Pass index (deterministic): cells = rows of probes.csv of the set's pairs in file order (pair, probe ascending, anchors included); then
    index = ((cell * n_frames + frame) * 2 + assignment) * n_orders + order
Assignment 0: the low anchor carries the first label of the set (red / low); assignment 1: swapped. The scored quantity of a pass is
y = logit(label of the HIGH anchor) - logit(label of the LOW anchor) at the answer position.

Command line: `python -I -B bis_prompts.py --example` prints the text of EXAMPLE_PROMPTS.md as this code builds it; `--check` compares it with the file (exit 1 if different);
`--count` prints cells and passes per set."""
from __future__ import annotations
import argparse, csv, json, os, sys
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import bis_common as BC

SETS = ("common", "extended")
N_ASSIGN = 2


class Stimuli:
    """The deposited design. `set_name` selects the pairs: common = pairs with set == common; extended = all pairs."""
    def __init__(self, stim_dir=None):
        d = stim_dir or BC.STIM_DIR; self.dir = d
        self.design = json.load(open(os.path.join(d, "design.json")))
        self.templates = {k: tuple(v) for k, v in self.design["templates"].items()}
        self.labels = {k: tuple(v) for k, v in self.design["labels"].items()}
        self.frames = [tuple(f) for f in self.design["frames"]]
        self.orders = list(self.design["orders"])
        self.pairs = []
        for r in csv.DictReader(open(os.path.join(d, "pairs.csv"))):
            self.pairs.append(dict(pair=int(r["pair"]), family=r["family"], a=int(r["a"]), b=int(r["b"]), in_fit=int(r["in_fit"]), set=r["set"], ratio=float(r["ratio"]), diff=int(r["diff"])))
        self.probes = [dict(pair=int(r["pair"]), x=int(r["x"]), kind=r["kind"]) for r in csv.DictReader(open(os.path.join(d, "probes.csv")))]
        self.sha256 = {f: BC.sha256_file(os.path.join(d, f)) for f in ("design.json", "pairs.csv", "probes.csv")}
        self.manifest_problems = BC.manifest_problems(d)
        for i, p in enumerate(self.pairs):
            if p["pair"] != i: raise ValueError("pairs.csv: pair indices must be 0..n-1 in order")
        for o in self.orders:
            if sorted(set(o)) != ["H", "L"] or o.count("H") != o.count("L"): raise ValueError(f"order {o!r}: not balanced between the two anchors")
        for fr in self.frames:
            if fr[0] not in self.templates or fr[1] not in self.labels: raise ValueError(f"frame {fr} names an unknown template or label set")
        self.n_frames, self.n_orders = len(self.frames), len(self.orders)
        self._by_pair = {}
        for r in self.probes: self._by_pair.setdefault(r["pair"], []).append(r["x"])
        for j, xs in self._by_pair.items():
            p = self.pairs[j]
            if xs != sorted(set(xs)) or xs[0] != p["a"] or xs[-1] != p["b"]: raise ValueError(f"probes of pair {j}: must ascend from the low to the high anchor")

    # ---- sets, cells, passes
    def pair_ids(self, set_name):
        if set_name not in SETS: raise ValueError(f"unknown stimulus set {set_name!r}")
        return [p["pair"] for p in self.pairs if set_name == "extended" or p["set"] == "common"]

    def cells(self, set_name):
        """[(pair, x)] in file order for the pairs of the set."""
        ids = set(self.pair_ids(set_name)); return [(r["pair"], r["x"]) for r in self.probes if r["pair"] in ids]

    def n_passes(self, set_name): return len(self.cells(set_name)) * self.n_frames * N_ASSIGN * self.n_orders

    def design_for_rule(self, set_name):
        """The `design` argument of bisect_rule.label_model: dicts pair, family, a, b, xs (ascending, anchors included), in_fit; pairs in file order."""
        return [dict(pair=p["pair"], family=p["family"], a=p["a"], b=p["b"], xs=list(self._by_pair[p["pair"]]), in_fit=p["in_fit"]) for p in self.pairs if p["pair"] in set(self.pair_ids(set_name))]

    def pass_table(self, set_name):
        """List of dicts (index = list position): cell, pair, x, a, b, frame, assign, order."""
        cells = self.cells(set_name); out = []
        for c, (j, x) in enumerate(cells):
            a, b = self.pairs[j]["a"], self.pairs[j]["b"]
            for f in range(self.n_frames):
                for s in range(N_ASSIGN):
                    for o in range(self.n_orders): out.append(dict(cell=c, pair=j, x=x, a=a, b=b, frame=f, assign=s, order=o))
        return out

    def pass_index(self, cell, frame, assign, order): return ((cell * self.n_frames + frame) * N_ASSIGN + assign) * self.n_orders + order

    # ---- text
    def label_of(self, anchor_is_high, labset, assign):
        lo_lab, hi_lab = self.labels[labset] if assign == 0 else self.labels[labset][::-1]
        return hi_lab if anchor_is_high else lo_lab

    def prompt(self, a, b, x, frame, assign, order):
        """-> (context text up to the answer slot, label of the low anchor, label of the high anchor). The scored tokens are ' ' + label."""
        tmpl, labset = self.frames[frame]; line, sep, query = self.templates[tmpl]
        demos = [line.format(n=(b if c == "H" else a), lab=self.label_of(c == "H", labset, assign)) for c in self.orders[order]]
        return sep.join(demos) + sep + query.format(n=x), self.label_of(False, labset, assign), self.label_of(True, labset, assign)

    def pass_prompt(self, P): return self.prompt(P["a"], P["b"], P["x"], P["frame"], P["assign"], P["order"])

    def label_pair(self, frame):
        """The two labels of a frame's label set in the order of the set: the stored columns l0, l1 are the logits of these two (with a leading space)."""
        return self.labels[self.frames[frame][1]]

    # ---- the example file
    def example_spec(self):
        """(low anchor, high anchor, probe) named in the header of EXAMPLE_PROMPTS.md ("Pair 128 and 384, probe 241, ..."): the example's choice of pair and probe is read from the file; the text is built here."""
        import re
        head = open(os.path.join(self.dir, "EXAMPLE_PROMPTS.md"), encoding="utf-8").read(400); m = re.search(r"Pair (\d+) and (\d+), probe (\d+)", head)
        if not m: raise ValueError("EXAMPLE_PROMPTS.md: no 'Pair a and b, probe x' header")
        return int(m.group(1)), int(m.group(2)), int(m.group(3))

    def example_text(self):
        """The text of EXAMPLE_PROMPTS.md as written by the stimuli's own generator: the stated pair and probe, assignment 0, order 0 for every frame, then frame 2 with assignment 1, order 1."""
        a, b, x = self.example_spec()
        if len([p for p in self.pairs if (p["a"], p["b"]) == (a, b)]) != 1: raise ValueError(f"no unique pair {a}/{b} for the example prompts")
        ex = (f"# Example prompts, one per frame\n\nPair {a} and {b}, probe {x}, assignment 0 (low anchor carries the first label), order 0 (`" + self.orders[0] + "`). The model is run on the text shown; "
              "the two scored tokens are the labels with a leading space. Assignment 1 swaps the two labels. Then one example of assignment 1 with order 1.\n")
        for fr in range(self.n_frames):
            t, lo, hi = self.prompt(a, b, x, fr, 0, 0)
            ex += f"\n## Frame {fr + 1}: template {self.frames[fr][0]}, labels {self.frames[fr][1]}\n\n```\n{t}\n```\n\nScored: logit(\" {hi}\") \u2212 logit(\" {lo}\") (label of the high anchor minus label of the low anchor).\n"
        t, lo, hi = self.prompt(a, b, x, 1, 1, 1)
        ex += f"\n## Frame 2, assignment 1 (labels swapped), order 1 (`{self.orders[1]}`)\n\n```\n{t}\n```\n\nScored: logit(\" {hi}\") \u2212 logit(\" {lo}\").\n"
        return ex

    def example_matches_file(self):
        fp = os.path.join(self.dir, "EXAMPLE_PROMPTS.md"); return open(fp, encoding="utf-8", newline="").read() == self.example_text()


def load(stim_dir=None): return Stimuli(stim_dir)

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0]); ap.add_argument("--stimuli", default=None); g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--example", action="store_true"); g.add_argument("--check", action="store_true"); g.add_argument("--count", action="store_true"); a = ap.parse_args(argv)
    st = load(a.stimuli)
    if a.example: sys.stdout.write(st.example_text()); return 0
    if a.check:
        ok = st.example_matches_file(); print("EXAMPLE_PROMPTS.md reproduced exactly" if ok else "EXAMPLE_PROMPTS.md DIFFERS from the prompts built here"); return 0 if ok else 1
    for s in SETS: print(s, "pairs", len(st.pair_ids(s)), "cells", len(st.cells(s)), "passes", st.n_passes(s))
    return 0

if __name__ == "__main__": sys.exit(main())
