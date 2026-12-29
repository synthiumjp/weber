import csv,sys,numpy as np
B='<CONSOLIDATED>/deeper/bisection/'; S=sys.argv[1]
pairs={int(r['pair']):r for r in csv.DictReader(open(B+'stimuli_v2/pairs.csv'))}
print('per frame: anchor |y| median | lowest/highest 10% of interior: mean D | share of single interior passes on the correct side in those outer tenths | label bias / recency size | corr(D, log x position)')
for key in ['Llama-3.2-1B','granite-4.1-3b-base','pythia-6.9b__rerun1','OLMo-2-1124-7B','Llama-3.1-8B']:
    keep={j for j,r in pairs.items() if not key.startswith('pythia') or r['set']=='common'}
    c=[(int(r['pair']),int(r['x'])) for r in csv.DictReader(open(B+'stimuli_v2/probes.csv')) if int(r['pair']) in keep]
    z=np.load(f'{S}/{key}.npy'); d=(z['l1'].astype(float)-z['l0']).reshape(len(c),4,2,4); Y=np.stack([d[:,:,0],-d[:,:,1]],2)
    a=np.array([int(pairs[j]['a']) for j,_ in c]); b=np.array([int(pairs[j]['b']) for j,_ in c]); x=np.array([q for _,q in c]); fit=np.array([pairs[j]['in_fit']=='1' for j,_ in c])
    t=np.log(x/a)/np.log(b/a); anc=(x==a)|(x==b); lo=(t<.1)&~anc&fit; hi=(t>.9)&~anc&fit; inn=~anc&fit
    print('==',key)
    for f in range(4):
        y=Y[:,f]; D=y.mean((1,2)); sg=np.where(x==a,-1,1)
        bias=abs((y[:,1]-y[:,0]).mean(1)/2)[inn].mean(); rec=np.ptp(y[inn].mean((0,1)))
        ok=np.r_[(y[lo]<0).ravel(),(y[hi]>0).ravel()].mean()
        print(f'  f{f+1}: anchors {np.median((sg[:,None,None]*y)[anc]):.2f} | low {D[lo].mean():+.2f} high {D[hi].mean():+.2f} | {ok:.2f} | bias {bias:.2f} order spread {rec:.2f} | {np.corrcoef(D[inn],t[inn])[0,1]:.2f}')
