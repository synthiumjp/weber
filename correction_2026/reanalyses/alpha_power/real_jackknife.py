import sys,json; sys.path.insert(0,'<CONSOLIDATED>/alpha_power')
import numpy as np; from scipy import stats
import power as P
out={}; t=stats.t.ppf(.975,4)
for mk in P.MODELS:
    for b in P.BANDS:
        Z=P.load_case(mk,b); full,th,se=P.jackknife(Z)
        out[f'{mk}_{b}']={e:dict(alpha=float(th[i]),jack_se=float(se[i]),lo=float(th[i]-t*se[i]),hi=float(th[i]+t*se[i])) for i,e in enumerate(P.EST)}
json.dump(out,open('real_jackknife.json','w'),indent=1)
print('| case | '+' | '.join(P.EST)+' |'); print('|---|'+'---|'*len(P.EST))
for c,v in out.items(): print(f'| {c} | '+' | '.join(f"{v[e]['alpha']:+.2f} [{v[e]['lo']:+.2f},{v[e]['hi']:+.2f}]" for e in P.EST)+' |')
