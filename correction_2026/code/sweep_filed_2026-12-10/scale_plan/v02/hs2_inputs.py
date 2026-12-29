"""Extract the stored H-S2 outcome inputs from Study 1 results (no re-computation). python -I hs2_inputs.py"""
import json, os
R = os.path.join(os.environ.get('CONSOLIDATED_ROOT') or os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')), 'study1') + '/'
P = {'Meta-Llama-3-8B': 'results_20261207/Meta-Llama-3-8B', 'Olmo-3-1025-7B': 'results_20261207/Olmo-3-1025-7B', 'Qwen2.5-7B (digit-split, descriptive)': 'results_descr_20261207/Qwen2.5-7B/primary'}
out = {'definition': "verdict.ctx.a_over_a_ref = a_fe / a_ref of cell R2/early in analyze.py results.json; CI = a_fe_ci / a_ref (a_ref is a constant per cell); se = half-width/1.96 of that percentile CI (context bootstrap, B=24)", 'models': {}}
for k, p in P.items():
    d = json.load(open(R + p + '/results.json')); c = d['cells']['R2/early']; x = c['verdict']['ctx']; ds = c['descriptive']['decomp_seven']
    lo, hi = (v / x['a_ref'] for v in x['a_fe_ci'])
    out['models'][k] = dict(ratio=x['a_over_a_ref'], ci=[lo, hi], se=(hi - lo) / 2 / 1.96, a_fe=x['a_fe'], a_ref=x['a_ref'], share_mag_descriptive=ds['share_mag'], file=p + '/results.json')
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'hs2_inputs.json'), 'w'), indent=1)
for k, v in out['models'].items(): print(k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items() if a != 'file'})
