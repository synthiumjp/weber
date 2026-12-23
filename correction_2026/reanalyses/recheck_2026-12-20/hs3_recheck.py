"""RECHECK tasks 3 (C15) and 4 (C16). POST HOC DESCRIPTIVE tabulation; no model runs; reads stored hs3 files only.
Input: inputs_external/hs3/<model>_g999.json (copied read-only from the external machine sweep_runs/analysis/full/hs3) and
       <CONSOLIDATED>/sweep_runs/analysis/full/summary/summary.json (hs3 section, stored R100, t_H, p_N).
Definition (scale_plan/v03/hs3_stats.py header): R_w(r) = mean cross d2 / mean within d2, lag 3, window 8. The stored files hold ln R_w(r) for every r
(not the distance matrix D), so R(h) = exp(lnR[r=h]). Everything below is re-derived from that stored vector by this script's own code."""
import json, glob, os, math, csv, sys
import numpy as np
from scipy import stats
HERE = os.path.dirname(os.path.abspath(__file__))
S = json.load(open('<CONSOLIDATED>/sweep_runs/analysis/full/summary/summary.json'))
ELEVEN = ["Llama-3.2-1B","Llama-3.2-3B","Llama-3.1-8B","Llama-3.1-70B","OLMo-2-0425-1B","OLMo-2-1124-7B","OLMo-2-1124-13B","Olmo-3-1125-32B","granite-4.1-3b-base","granite-4.1-8b-base","granite-4.1-30b-base"]
rows=[]; per_h=[]
for m in ELEVEN:
    d=json.load(open(f'{HERE}/inputs_external/hs3/{m}_g999.json'))
    c=d['cells']['R2/early']
    r=np.array(c['r']); L=np.array(c['lnR']); ix={int(x):i for i,x in enumerate(r)}
    H=[h for h in range(200,1000,100)]; assert all(h in ix for h in H)
    lH=np.array([L[ix[h]] for h in H]); l100=L[ix[100]]
    N=np.array([(x%10!=0) and x>=108 and 9<=(x%100)<=92 for x in r]); lN=L[N]
    tH=(l100-lH.mean())/(lH.std(ddof=1)*math.sqrt(1+1/len(lH))); df=len(lH)-1
    pN=(1+(lN>=l100).sum())/(1+len(lN))
    st=S['hs3'][m]
    rows.append(dict(model=m,R100=math.exp(l100),R100_stored=st['R100'],S_round=l100-lH.mean(),S_round_stored=st['S_round'],tH=tH,tH_stored=st['tH'],pN=pN,pN_stored=st['pN'],nN=int(N.sum()),nN_stored=st['nN'],
                     meanR_H_geo=math.exp(lH.mean()),meanR_H_arith=float(np.exp(lH).mean()),medianR_H=float(np.exp(np.median(lH))),minR_H=float(np.exp(lH.min())),maxR_H=float(np.exp(lH.max())),
                     R100_rank_among_H=int(1+(lH>l100).sum()),p_flag_present=bool(st['present']),lowerCI_S=st['S_ci'][0]))
    for h,x in zip(H,lH):
        per_h.append(dict(model=m,h=h,R=math.exp(x),lnR=x,R100_over_Rh=math.exp(l100-x),pN_h=(1+(lN>=x).sum())/(1+len(lN)),Rh_above_all_cleanN=bool(x>lN.max()),R_cleanN_max=math.exp(lN.max()),R_cleanN_mean_geo=math.exp(lN.mean())))
def wcsv(fn,rs):
    with open(f'{HERE}/{fn}','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rs[0])); w.writeheader(); w.writerows(rs)
wcsv('c15_R_other_hundreds.csv',per_h)
# validation of implementation
val=[(r['model'],abs(r['R100']-r['R100_stored']),abs(r['S_round']-r['S_round_stored']),abs(r['tH']-r['tH_stored']),abs(r['pN']-r['pN_stored']),r['nN']-r['nN_stored']) for r in rows]
print('validation max abs diffs  R100 %.2e  S_round %.2e  tH %.2e  pN %.2e  nN %d'%(max(v[1] for v in val),max(v[2] for v in val),max(v[3] for v in val),max(v[4] for v in val),max(abs(v[5]) for v in val)))
print('\nC15 R(h) per model (h=200..500, then 600..900), R100, geo/arith mean over H, min/max H, rank of 100 among 9')
for m in ELEVEN:
    q={x['h']:x['R'] for x in per_h if x['model']==m}; rr=[x for x in rows if x['model']==m][0]
    print('%-22s R100 %.2f | '%(m,rr['R100'])+' '.join('%d:%.2f'%(h,q[h]) for h in range(200,1000,100))+' | geoH %.2f arithH %.2f rank %d'%(rr['meanR_H_geo'],rr['meanR_H_arith'],rr['R100_rank_among_H']))
g=[x['meanR_H_geo'] for x in rows]; a=[x['meanR_H_arith'] for x in rows]
print('across 11 models: geo-mean-over-H R: min %.2f median %.2f max %.2f mean %.2f ; arithmetic-mean-over-H R: min %.2f median %.2f max %.2f mean %.2f'%(min(g),np.median(g),max(g),np.mean(g),min(a),np.median(a),max(a),np.mean(a)))
r100=[x['R100'] for x in rows]; print('R100 range %.2f to %.2f, mean %.2f'%(min(r100),max(r100),np.mean(r100)))
for h in (200,300,400,500):
    v=[x['R'] for x in per_h if x['h']==h]; print('h=%d  R range %.2f to %.2f median %.2f; models with R(h)>1: %d; with R(h) above every clean-N value: %d; pN_h<=0.05: %d'%(h,min(v),max(v),np.median(v),sum(x>1 for x in v),sum(x['Rh_above_all_cleanN'] for x in per_h if x['h']==h),sum(x['pN_h']<=0.05 for x in per_h if x['h']==h)))
v4=[x['R'] for x in per_h if x['h'] in (200,300,400,500)]; print('pooled-descriptive over h=200..500 (NOT a test): median %.2f; mean %.2f (reported only to locate the "about 1.7"; cells not pooled for inference)'%(np.median(v4),np.mean(v4)))
# C16
M=11; alpha=0.05; ab=alpha/M; tcrit=stats.t.ppf(1-alpha,7); tcb=stats.t.ppf(1-ab,7); tcb2=stats.t.ppf(1-ab/2,7)
print('\nC16: t crit one-sided 0.05 df7 = %.4f ; Bonferroni m=11 one-sided alpha=%.5f -> %.4f ; two-sided-equivalent (alpha/2 per tail) -> %.4f'%(tcrit,ab,tcb,tcb2))
out=[]
srt=sorted(rows,key=lambda x:-x['tH'])
for x in srt:
    p=stats.t.sf(x['tH'],7)
    out.append(dict(model=x['model'],tH=x['tH'],p_t_onesided=p,p_bonf11=min(1,p*M),pass_uncorr=x['tH']>tcrit,pass_bonf_tH=x['tH']>tcb,pass_bonf_tH_twosided_alpha=x['tH']>tcb2,
                    pN=x['pN'],pN_pass_bonf=x['pN']<=ab,lowerCI_S_round=x['lowerCI_S'],all3_uncorr=bool(x['p_flag_present']),
                    all3_with_bonf_on_tH_and_pN=bool(x['tH']>tcb and x['pN']<=ab and x['lowerCI_S']>0)))
wcsv('c16_bonferroni.csv',out)
for o in out: print('%-22s tH %.3f p %.5f p*11 %.4f uncorr %s bonf_tH %s | pN %.4f bonfpN %s | lowCI %.3f | stored all-3 %s | all3 w/ bonf(tH,pN) %s'%(o['model'],o['tH'],o['p_t_onesided'],o['p_bonf11'],o['pass_uncorr'],o['pass_bonf_tH'],o['pN'],o['pN_pass_bonf'],o['lowerCI_S_round'],o['all3_uncorr'],o['all3_with_bonf_on_tH_and_pN']))
print('count tH>bonf crit: %d of 11 : %s'%(sum(o['pass_bonf_tH'] for o in out),[o['model'] for o in out if o['pass_bonf_tH']]))
print('count tH>uncorrected crit: %d'%sum(o['pass_uncorr'] for o in out))
print('Holm: ',end='')
ps=sorted([(stats.t.sf(x['tH'],7),x['model']) for x in rows]); k=0
for i,(p,mm) in enumerate(ps):
    if p<=alpha/(M-i): k+=1
    else: break
print('Holm rejects %d of 11'%k)
print('count pN<=0.05/11: %d'%sum(o['pN_pass_bonf'] for o in out))
json.dump(dict(validation_max_abs_diff=dict(R100=max(v[1] for v in val),S_round=max(v[2] for v in val),tH=max(v[3] for v in val),pN=max(v[4] for v in val)),tcrit_uncorr=float(tcrit),tcrit_bonf11=float(tcb),count_bonf_tH=int(sum(o["pass_bonf_tH"] for o in out)),models_bonf_tH=[o['model'] for o in out if o['pass_bonf_tH']],holm=int(k)),open(f'{HERE}/hs3_recheck_summary.json','w'),indent=1)
