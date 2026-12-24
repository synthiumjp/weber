"""Tests of bis_prompts.py: the example prompts are reproduced byte for byte, counts come from the files, the pass index is deterministic and invertible, balance of the design."""
import json, os, re, subprocess, sys
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import pytest
import bis_common as BC, bis_prompts as BP

@pytest.fixture(scope="module")
def st(): return BP.load()

def test_example_prompts_reproduced_exactly(st):
    want = open(os.path.join(BC.STIM_DIR, "EXAMPLE_PROMPTS.md"), encoding="utf-8", newline="").read()
    assert st.example_text() == want and st.example_matches_file()
    out = subprocess.run([sys.executable, "-I", "-B", os.path.join(HERE, "bis_prompts.py"), "--check"], capture_output=True, text=True); assert out.returncode == 0 and "exactly" in out.stdout
    cli = subprocess.run([sys.executable, "-I", "-B", os.path.join(HERE, "bis_prompts.py"), "--example"], capture_output=True, text=True, encoding="utf-8").stdout; assert cli == want

def test_every_example_block_is_the_prompt_built_for_its_arguments(st):
    """Each fenced block of EXAMPLE_PROMPTS.md is the text built for the stated pair, probe, frame, assignment and order (v2: the example probe is a drawn probe, so the pass table gives the same text)."""
    want = open(os.path.join(BC.STIM_DIR, "EXAMPLE_PROMPTS.md"), encoding="utf-8").read(); blocks = re.findall(r"```\n(.*?)\n```", want, flags=re.S); assert len(blocks) == st.n_frames + 1
    a, b, x = st.example_spec(); assert (a, b, x) == (128, 384, 241)
    for f in range(st.n_frames): assert st.prompt(a, b, x, f, 0, 0)[0] == blocks[f]
    assert st.prompt(a, b, x, 1, 1, 1)[0] == blocks[-1]
    j = next(p["pair"] for p in st.pairs if (p["a"], p["b"]) == (a, b)); assert x in st._by_pair[j][1:-1]; cell = st.cells("common").index((j, x)); table = st.pass_table("common")
    for f, s_, o in ((0, 0, 0), (1, 1, 1), (3, 0, 0)):
        P = table[st.pass_index(cell, f, s_, o)]; assert (P["pair"], P["x"], P["frame"], P["assign"], P["order"]) == (j, x, f, s_, o)
    assert st.pass_prompt(table[st.pass_index(cell, 1, 1, 1)])[0] == blocks[-1] and st.pass_prompt(table[st.pass_index(cell, 0, 0, 0)])[0] == blocks[0]

def test_counts_come_from_the_files_and_match_the_design(st):
    d = json.load(open(os.path.join(BC.STIM_DIR, "design.json")))
    assert st.n_passes("common") == d["n_passes_common_set"] and st.n_passes("extended") == d["n_passes_with_extended_set"] and len(st.probes) == d["n_probe_cells"] and len(st.pairs) == d["n_pairs"]
    assert len(st.cells("extended")) == d["n_probe_cells"] and st.n_passes("extended") == d["n_probe_cells"] * st.n_frames * 2 * st.n_orders
    assert [p["pair"] for p in st.pairs if p["set"] == "extended"] and set(st.pair_ids("common")) < set(st.pair_ids("extended"))
    assert all(p["set"] == "common" for p in st.pairs if p["pair"] in st.pair_ids("common"))
    with pytest.raises(ValueError): st.pair_ids("other")

def test_pass_index_is_deterministic_and_invertible(st):
    for s in BP.SETS:
        t = st.pass_table(s); t2 = BP.load().pass_table(s); assert t == t2 and len(t) == st.n_passes(s)
        for i in list(range(0, len(t), 997)) + [len(t) - 1]: P = t[i]; assert st.pass_index(P["cell"], P["frame"], P["assign"], P["order"]) == i
    t = st.pass_table("common"); assert t[0]["cell"] == 0 and [(t[i]["frame"], t[i]["assign"], t[i]["order"]) for i in range(3)] == [(0, 0, 0), (0, 0, 1), (0, 0, 2)]
    # the common set's cells are the extended set's cells with the extended pairs removed, in file order
    ce = st.cells("extended"); cc = st.cells("common"); assert cc == [c for c in ce if c[0] in set(st.pair_ids("common"))]

def test_design_is_balanced(st):
    """Every cell has every frame, assignment and order exactly once; every position of the demonstrations holds each anchor in half of the orders; a label is the same for the same anchor within an assignment."""
    t = st.pass_table("common"); per = st.n_frames * 2 * st.n_orders; assert len(t) % per == 0
    for c in (0, 5, len(t) // per - 1): assert sorted((P["frame"], P["assign"], P["order"]) for P in t[c * per:(c + 1) * per]) == sorted((f, s, o) for f in range(st.n_frames) for s in range(2) for o in range(st.n_orders))
    for pos in range(len(st.orders[0])): assert sum(o[pos] == "H" for o in st.orders) * 2 == len(st.orders)
    for fr in range(st.n_frames):
        for s in range(2):
            for o in range(st.n_orders):
                ctx, lo, hi = st.prompt(100, 200, 150, fr, s, o); assert lo != hi and ctx.count(f" {lo}") == 4 and ctx.count(f" {hi}") == 4 and ctx.count("100") == 4 and ctx.count("200") == 4 and ctx.count("150") == 1
                assert set(st.labels[st.frames[fr][1]]) == {lo, hi}
    assert st.prompt(100, 200, 150, 0, 0, 0)[1:] == (st.labels["arb"][0], st.labels["arb"][1]) and st.prompt(100, 200, 150, 0, 1, 0)[1:] == (st.labels["arb"][1], st.labels["arb"][0])

def test_only_the_anchors_and_the_probe_appear_as_numerals(st):
    import random; rnd = random.Random(1); t = st.pass_table("extended")
    for P in rnd.sample(t, 400):
        nums = sorted(re.findall(r"\d+", st.pass_prompt(P)[0])); assert nums == sorted([str(P["a"])] * 4 + [str(P["b"])] * 4 + [str(P["x"])])

def test_stimulus_files_match_their_manifest_and_the_rule_input_is_ascending(st):
    assert st.manifest_problems == [] and BC.manifest_problems() == []
    for q in st.design_for_rule("extended"): assert q["xs"] == sorted(q["xs"]) and q["xs"][0] == q["a"] and q["xs"][-1] == q["b"]
    assert [q["pair"] for q in st.design_for_rule("common")] == st.pair_ids("common")
