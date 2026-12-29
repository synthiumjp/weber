"""Preflight of EVERY prompt with every tokenizer.json of the plan's models found on this machine (no model, no download). Pythia: common set; the others: extended set.
Each distinct file is checked once (full pass table); token totals and start tokens are compared with stimuli_v2/token_check.json for every model name that uses the file (all sixteen models of the plan are covered).
Plan section 3: a start token is prepended for the three Llama models and none for Pythia, OLMo and granite; the context ids are the same in both label readings."""
import json, os, sys
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import pytest
import bis_common as BC, bis_prompts as BP, bis_testutil as TU

ALL = TU.plan_tokenizers(); PART = int(os.environ.get("BIS_PREFLIGHT_PART", "0")); NPART = int(os.environ.get("BIS_PREFLIGHT_NPART", "1")); MINE = ALL[PART::NPART]
CHECK = json.load(open(os.path.join(BC.STIM_DIR, "token_check.json")))

PLAN16 = BC.load_settings()["plan_16"]
def _names(x): return [x["name"]] + list(x["same"])
def _check_entries(name):
    """token_check.json entries (keys are model names, some with a suffix) that belong to a model name."""
    base = name.split(" (")[0]; return [k for k in CHECK if k.split(" (")[0] == base or (base.startswith("Llama-3.2") and k.startswith("Llama-3.2"))]
def _is_llama(name): return name.startswith("Llama-3")

def test_the_plan_tokenizers_were_found_for_all_sixteen_models():
    covered = {n for x in ALL for n in _names(x)}
    for m in PLAN16:
        assert m in covered or (m == "Llama-3.2-3B" and "Llama-3.2-1B/3B (copy equal to the pinned file)" in covered), m               # Llama-3.2-3B runs with the 3.2-1B file (as in the sweep)

@pytest.mark.parametrize("x", MINE, ids=[x["name"] for x in MINE])
def test_preflight_every_prompt(x):
    st = BP.load(); tok = BC.CanonTok.from_file(os.path.join(x["dir"], "tokenizer.json")); set_name = "common" if TU.is_pythia(x["name"]) else "extended"
    r = TU.preflight_report(tok, st, set_name)
    assert r["ok"], (x["name"], r)
    assert r["n_passes"] == st.n_passes(set_name)
    assert set(r["label_ids"]) == {fr[1] for fr in st.frames}
    for n in _names(x):
        for k in _check_entries(n):
            if k in CHECK and "outside the study" not in k and (TU.is_pythia(n) == (set_name == "common")):
                e = CHECK[k]; assert (r["tokens_total"], r["n_passes"], r["tokens_per_pass"]) == (e["tokens_total"], e["passes"], e["tokens_per_pass"]), (n, k, r["tokens_total"], e)
    print(f"PREFLIGHT {x['name']} (same file: {', '.join(x['same']) or 'none'}) set {set_name}: {r['n_passes']} passes, {r['tokens_total']} tokens, {r['tokens_per_pass']} per pass, label ids {r['label_ids']}")

@pytest.mark.parametrize("x", MINE, ids=[x["name"] for x in MINE])
def test_start_token_and_equal_context_ids_in_both_label_readings(x):
    """Item 10. The encoder prepends the start token exactly where plan section 3 says (three Llama models: <|begin_of_text|>; Pythia, OLMo, granite: none), for the passes of every file, and the
    context ids (all tokens but the last) are the same in the two label readings. The start token is also compared with the one written in token_check.json."""
    st = BP.load(); tok = BC.CanonTok.from_file(os.path.join(x["dir"], "tokenizer.json")); set_name = "common" if TU.is_pythia(x["name"]) else "extended"; names = _names(x)
    llama = any(_is_llama(n) for n in names);
    assert (tok.start_token is not None) == llama, (x["name"], tok.start_token)
    if llama: assert tok.decode_one(tok.start_token) == "<|begin_of_text|>"
    for n in names:
        for k in _check_entries(n):
            if k in CHECK and "outside the study" not in k: assert CHECK[k]["start_token"] == ("<|begin_of_text|>" if llama else "Number"), (n, k)
    table = st.pass_table(set_name); idx = sorted(set(range(0, len(table), 211)) | {0, len(table) - 1}); n_checked = 0
    for i in idx:
        P = table[i]; ctx, lo, hi = st.pass_prompt(P); labs = st.label_pair(P["frame"])
        if llama: assert tok.encode_offsets(ctx)[0][0] == tok.start_token
        else: assert tok.encode_offsets(ctx)[0][0] != tok.start_token or tok.start_token is None
        cids, lab_ids = BC.encode_pass(tok, ctx, labs)
        if llama: assert cids[0] == tok.start_token
        else: assert ctx.startswith(tok.decode_one(cids[0])), (x["name"], tok.decode_one(cids[0]))              # the first token is the first word of the prompt
        e0 = tok.encode_offsets(ctx + " " + labs[0])[0]; e1 = tok.encode_offsets(ctx + " " + labs[1])[0]
        assert list(e0[:-1]) == list(e1[:-1]) == list(cids) and e0[-1] == lab_ids[0] and e1[-1] == lab_ids[1] and lab_ids[0] != lab_ids[1]; n_checked += 1
    assert n_checked >= 100

def test_a_start_token_that_differs_from_the_plans_expectation_is_refused():
    """Plan section 3 as a precondition of the run: bis_run.preflight(expect_start=...) refuses a tokenizer file that does the opposite."""
    import bis_run as RUN
    st = BP.load(); llama = next(x for x in ALL if any(_is_llama(n) for n in _names(x))); other = next(x for x in ALL if TU.is_pythia(x["name"]))
    for x, bad_expect, set_name in ((llama, False, "extended"), (other, True, "common")):
        tok = BC.CanonTok.from_file(os.path.join(x["dir"], "tokenizer.json")); passes = st.pass_table(set_name)[:8]
        with pytest.raises(BC.PreflightError, match="start token"): RUN.preflight(tok, st, passes, expect_start=bad_expect)
        RUN.preflight(tok, st, passes, expect_start=not bad_expect)

def test_pythia_tokenizer_cannot_run_the_extended_set():
    """The extended numerals are not single tokens for Pythia: the preflight refuses (so a wrong set is never run)."""
    py = next((x for x in ALL if TU.is_pythia(x["name"])), None); assert py
    r = TU.preflight_report(BC.CanonTok.from_file(os.path.join(py["dir"], "tokenizer.json")), BP.load(), "extended"); assert not r["ok"] and "numeral" in r["error"], r
