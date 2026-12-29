"""RECHECK task 5 (C14): the step at 10. POST HOC, DESCRIPTIVE, UNCORRECTED, ad hoc contrast; not the registered R_w; no inference claimed.
Reads inputs_external/boundary/<model>/boundary_step.json (copied read-only from the external machine). Those files hold only the frozen descriptive statistics
(i) c_r = d2(r-1,r) - d2(r,r+1) at r = 10, 20..90, 100, 200..900 and (ii) ratio_r at r = 10, 100, 200..900. The registered statistic R_w(r) (window 8, lag 3, 16 items)
is NOT stored for r < 100 (the hs3 lnR vector starts at r = 100) and the distance matrix D is not stored, so R_w(10) cannot be computed from stored files."""
import json, math, csv, os
import numpy as np
from scipy import stats
HERE=os.path.dirname(os.path.abspath(__file__))
ELEVEN=["Llama-3.2-1B","Llama-3.2-3B","Llama-3.1-8B","Llama-3.1-70B","OLMo-2-0425-1B","OLMo-2-1124-7B","OLMo-2-1124-13B","Olmo-3-1125-32B","granite-4.1-3b-base","granite-4.1-8b-base","granite-4.1-30b-base"]
models=sorted(os.listdir(f'{HERE}/inputs_external/boundary'))
tcrit=stats.t.ppf(.95,7)
def tstat(x,refs):
    refs=np.asarray(refs,float); return (x-refs.mean())/(refs.std(ddof=1)*math.sqrt(1+1/len(refs)))
out=[]
for m in models:
    d=json.load(open(f'{HERE}/inputs_external/boundary/{m}/boundary_step.json'))
    for cell,c in d['cells'].items():
        def g(part,stat,r): return c[part]['i' if stat=='i' else 'ii'][str(r)]['value']
        i10=g('full','i',10); i100=g('full','i',100); lo=[g('full','i',r) for r in range(20,100,10)]; hi=[g('full','i',r) for r in range(200,1000,100)]
        t10=tstat(i10,lo); t100=tstat(i100,hi)
        # halves
        halves={}
        for h in 'AB':
            hh=c['half'][h]['i']; hl=[hh[str(r)]['value'] for r in range(20,100,10)]
            halves[h]=(hh['10']['value'],float(np.mean(hl)),tstat(hh['10']['value'],hl))
        r10=g('full','ii',10); r100=g('full','ii',100); rrefs=[g('full','ii',r) for r in range(200,1000,100)]
        rh={h:(c['half'][h]['ii']['10']['value'],max(c['half'][h]['ii'][str(r)]['value'] for r in range(200,1000,100))) for h in 'AB'}
        out.append(dict(model=m,in_tally11=m in ELEVEN,cell=cell,c10=i10,mean_c20_90=float(np.mean(lo)),sd_c20_90=float(np.std(lo,ddof=1)),t10_vs_20_90=t10,above_1p895=bool(t10>tcrit),
                        c100=i100,t100_vs_200_900_stat_i=t100,c10_over_c100=i10/i100,
                        tA=halves['A'][2],tB=halves['B'][2],both_halves_above=bool(halves['A'][2]>tcrit and halves['B'][2]>tcrit),
                        ratio10=r10,ratio100=r100,max_ratio_200_900=max(rrefs),ratio10_gt_max_ref_both_halves=bool(rh['A'][0]>rh['A'][1] and rh['B'][0]>rh['B'][1]),ratio10_over_ratio100=r10/r100))
with open(f'{HERE}/c14_step10.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
print('t crit one-sided .05 df7 = %.4f'%tcrit)
for cell in ('R2/early','R2/late'):
    print('\n==',cell,'statistic (i), 10 vs 20..90 (t form of t_H, df 7)')
    R=[o for o in out if o['cell']==cell]
    for o in R: print('%-22s %s t10 %6.2f  A %5.2f B %5.2f  both-halves %-5s | c10 %.3f c100 %.3f c10/c100 %.2f | t100(stat i, 200..900) %5.2f | ratio10 %.2f ratio100 %.2f maxref %.2f ratio10>maxref(both halves) %s'%(o['model'],'T11' if o['in_tally11'] else '   ',o['t10_vs_20_90'],o['tA'],o['tB'],o['both_halves_above'],o['c10'],o['c100'],o['c10_over_c100'],o['t100_vs_200_900_stat_i'],o['ratio10'],o['ratio100'],o['max_ratio_200_900'],o['ratio10_gt_max_ref_both_halves']))
    t11=[o for o in R if o['in_tally11']]; oth=[o for o in R if not o['in_tally11']]
    print('tally 11: t10 > crit in %d ; both halves %d ; ratio10>maxref both halves %d ; c10<c100 in %d'%(sum(o['above_1p895'] for o in t11),sum(o['both_halves_above'] for o in t11),sum(o['ratio10_gt_max_ref_both_halves'] for o in t11),sum(o['c10']<o['c100'] for o in t11)))
    print('same statistic (i), step at 100 vs 200..900 (t form): above crit in %d of tally 11 (so statistic (i) does not recover the registered step at 100 for most models)'%sum(o['t100_vs_200_900_stat_i']>tcrit for o in t11))
    print('others (%d): t10 > crit in %d'%(len(oth),sum(o['above_1p895'] for o in oth)), [o['model'] for o in oth if not o['above_1p895']])
    print('Bonferroni (m=11, one-sided) crit %.3f: tally-11 t10 above in %d'%(stats.t.ppf(1-.05/11,7),sum(o['t10_vs_20_90']>stats.t.ppf(1-.05/11,7) for o in t11)))
