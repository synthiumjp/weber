"""Quick preflight (assignment 0, order 0: one eighth of the passes, every frame and every probe) with every OTHER tokenizer.json found on this machine (unrelated models, tiny test models, trial models). Nothing is asserted about
unrelated tokenizers except that the check runs without an unexpected error; the outcome per file is printed (and written to $BIS_TEST_REPORT if set). BIS_PREFLIGHT_PART / BIS_PREFLIGHT_NPART split the list over parallel processes."""
import json, os, sys
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import bis_common as BC, bis_prompts as BP, bis_testutil as TU

def test_other_tokenizers_quick():
    st = BP.load(); rows = []; part, npart = int(os.environ.get("BIS_PREFLIGHT_PART", "0")), int(os.environ.get("BIS_PREFLIGHT_NPART", "1"))
    for x in TU.other_tokenizers()[part::npart]:
        try: tok = BC.CanonTok.from_file(os.path.join(x["dir"], "tokenizer.json"))
        except Exception as e: rows.append(dict(name=x["name"], loaded=False, error=str(e)[:100])); continue
        res = {s: TU.preflight_report(tok, st, s, quick=True) for s in BP.SETS}
        rows.append(dict(name=x["name"], loaded=True, common=res["common"]["ok"], extended=res["extended"]["ok"], first_error=(res["extended"].get("error") or res["common"].get("error") or "")[:90]))
    ok = sum(r.get("extended", False) for r in rows); okc = sum(r.get("common", False) for r in rows)
    print(f"OTHER TOKENIZERS: {len(rows)} distinct files; extended set passes with {ok}, common set with {okc}, loaded {sum(r['loaded'] for r in rows)}")
    if os.environ.get("BIS_TEST_REPORT"): json.dump(rows, open(os.environ["BIS_TEST_REPORT"], "w"), indent=1)
    assert rows
