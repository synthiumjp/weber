"""RECHECK task 2 (A20): stored power, Llama-3-8B-Instruct, numeral token (readout R1), late band. Recomputed from the stored simulation replicates
(power5_R1_late.jsonl, placepow5_R1_late.jsonl: K=50 simulated datasets per reference identity share, B=24) and the stored thresholds in results.json.
Inputs copied read-only from the external machine sweep_runs/analysis/full/analysis/Meta-Llama-3-8B-Instruct_{m555,g999}/. Descriptive. The replicates are simulations of a reference log code with identity share s_ref, so
'power' is the detection rate of the frozen rule on those simulations, not a power of the data analysis."""
import json, os, numpy as np
HERE=os.path.dirname(os.path.abspath(__file__))
res={}
for g in ('m555','g999'):
    R=json.load(open(f'{HERE}/inputs_external/inst_{g}/results.json'))['cells']['R1/late']; V=R['verdict']
    thr=R['thresholds_z3']; ctx=V['ctx']
    rows=[json.loads(l) for l in open(f'{HERE}/inputs_external/inst_{g}/power5_R1_late.jsonl')]
    prow=[json.loads(l) for l in open(f'{HERE}/inputs_external/inst_{g}/placepow5_R1_late.jsonl')]
    print('==',g,'stored: a_fe %.5f, a_fe/a_ref %.4f, verdict: %s'%(ctx['a_fe'],ctx['a_over_a_ref'],ctx['verdict']))
    o={}
    for s in (0.5,0.75,0.9):
        rr=[r for r in rows if r['s_ref']==s]
        a=np.array([r['a'] for r in rr]); alo=np.array([r['a_lo'] for r in rr]); ar=np.array([r['a_raw'] for r in rr])
        tau=thr['tau_a']; stored=V['power'][str(s)]['free']; aref_st=stored['a_ref']
        thr_only=float(np.mean(a>tau)); thr_only_lo=float(np.mean(alo>tau))
        # a_ref candidates: median of a, median of a_raw (stored a_ref_raw)
        cand={'median_a':float(np.median(a)),'mean_a':float(a.mean())}
        fl={k:float(np.mean((a>tau)&(a>=0.25*v))) for k,v in cand.items()}
        fl['stored_a_ref']=float(np.mean((a>tau)&(a>=0.25*aref_st)))
        print(' s_ref %.2f n=%d tau_a %.5f | thr-only (point a > tau_a) %.2f (stored %.2f); stricter variant a_lo > tau_a %.2f | with floor 0.25*a_ref: %s (stored %.2f) | stored a_ref %.5f, median a %.5f, mean a %.5f'%(s,len(rr),tau,thr_only,stored['power_thr_only'],thr_only_lo,{k:round(v,2) for k,v in fl.items()},stored['power_floor'],aref_st,cand['median_a'],cand['mean_a']))
        o[str(s)]=dict(n=len(rr),thr_only=thr_only,thr_only_alo=thr_only_lo,floor=fl,stored_thr_only=stored['power_thr_only'],stored_floor=stored['power_floor'],stored_a_ref=aref_st,median_a=cand['median_a'],min_a_lo=float(alo.min()))
    pp=V['place_power']; b=np.array([r['b'] for r in prow]); blo=np.array([r['b_lo'] for r in prow]); c=np.array([r['c'] for r in prow]); clo=np.array([r['c_lo'] for r in prow])
    ppw=float(np.mean((b>thr['tau_b'])&(blo>0)&(c>thr['tau_c'])&(clo>0)))
    print(' place power (reference place code, s_ref 0.5, n=%d): recomputed %.2f stored %.2f'%(len(prow),ppw,pp['power']))
    o['place']=dict(n=len(prow),recomputed=ppw,stored=pp['power'])
    o['verdict_text']=ctx['verdict']; o['a_over_a_ref_stored']=ctx['a_over_a_ref']
    # ratio check from stored a_fe and a_ref
    o['ratio_recomputed']=ctx['a_fe']/ctx['a_ref']
    print(' ratio a_fe/a_ref recomputed %.4f ; a_fe CI %s'%(o['ratio_recomputed'],ctx['a_fe_ci']))
    res[g]=o
json.dump(res,open(f'{HERE}/a20_power.json','w'),indent=1)
