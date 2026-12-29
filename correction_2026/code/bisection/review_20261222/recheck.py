# Independent recomputation: own indexing from the CSV files, own crossing (isotonic-fit zero), own exponent fit. Nothing imported from the study's code.
import csv,json,sys,collections
import numpy as np
B='<CONSOLIDATED>/deeper/bisection/'; key=sys.argv[1]; S=sys.argv[2]
des=json.load(open(B+'stimuli_v2/design.json')); pairs={int(r['pair']):r for r in csv.DictReader(open(B+'stimuli_v2/pairs.csv'))}
common=key.startswith('pythia'); keep={j for j,r in pairs.items() if not common or r['set']=='common'}
cells=[(int(r['pair']),int(r['x'])) for r in csv.DictReader(open(B+'stimuli_v2/probes.csv')) if int(r['pair']) in keep]
z=np.load(f'{S}/{key}.npy'); n=len(cells); assert len(z)==n*4*2*4
d=(z['l1'].astype(float)-z['l0'].astype(float)).reshape(n,4,2,4)      # second label minus first; assignment 0: low anchor has the first label
Y=np.stack([d[:,:,0],-d[:,:,1]],2)
P=np.array([c[0] for c in cells]); X=np.array([c[1] for c in cells],float)
fit=[j for j in sorted(keep) if pairs[j]['in_fit']=='1']
def iso(y):
    o=[]
    for v in y:
        o.append([v,1])
        while len(o)>1 and o[-2][0]>o[-1][0]:
            a,b=o.pop(),o.pop(); o.append([(a[0]*a[1]+b[0]*b[1])/(a[1]+b[1]),a[1]+b[1]])
    return np.concatenate([[v]*k for v,k in o])
def cross(x,y):                                                        # zero of the isotonic fit, interpolated
    f=iso(y)
    if f[0]>=0: return x[0]
    if f[-1]<=0: return x[-1]
    i=np.flatnonzero(f<0)[-1]; k=i+1
    return x[i]+(x[k]-x[i])*(-f[i])/(f[k]-f[i])
G=np.round(np.arange(-3,3.001,.05),2); R=np.array([float(pairs[j]['b'])/float(pairs[j]['a']) for j in fit])
M=np.array([[.5 if abs(p)<1e-9 else np.log((1+r**p)/2)/(p*np.log(r)) for r in R] for p in G])
ex=lambda t:G[((M-t)**2).sum(1).argmin()]
def ts(W):                                                             # W: cells -> function
    out=[]
    for j in fit:
        m=P==j; x=X[m]; c=cross(x[1:-1],W[m][1:-1]); out.append(np.log(c/x[0])/np.log(x[-1]/x[0]))
    return np.array(out)
gates=[[float(np.mean([ (Y[P==j][0,f,s]<0).mean()/2+(Y[P==j][-1,f,s]>0).mean()/2 for j in keep])) for s in (0,1)] for f in range(4)]
used=[f for f in range(4) if min(gates[f])>=.9]
print('==',key,'anchors',np.round(gates,3).tolist(),'used',[f+1 for f in used])
if len(used)<2: sys.exit()
T={f:ts(Y[:,f].mean((1,2))) for f in used}
rng=np.random.default_rng(1); 
for f in used:
    b=[ex2 for ex2 in (G[((M[:,i]-T[f][i])**2).sum(1).argmin()] for i in (rng.integers(0,len(fit),len(fit)) for _ in range(400)))]
    o=[ex(ts(Y[:,f][:,:,h].mean((1,2)))) for h in ([0,1],[2,3],[0,3],[1,2])]
    print(f'  frame {f+1}: exponent {ex(T[f]):5.2f}  pair-bootstrap 95% [{np.percentile(b,2.5):.2f},{np.percentile(b,97.5):.2f}]  mean t {T[f].mean():.3f}  sd over pairs {T[f].std(ddof=1):.3f}  half-orders {o}')
print('  range',round(max(ex(T[f]) for f in used)-min(ex(T[f]) for f in used),2),' mean-t range',round(max(T[f].mean() for f in used)-min(T[f].mean() for f in used),3),
 ' corr of t between frames',[round(float(np.corrcoef(T[a],T[b])[0,1]),2) for i,a in enumerate(used) for b in used[i+1:]])
# label-token bias: half the difference between assignments, per frame, against the spread of the function
for f in used:
    B_=(Y[:,f,1].mean(1)-Y[:,f,0].mean(1))/2; D=Y[:,f].mean((1,2)); inn=np.array([X[i] not in (float(pairs[P[i]]['a']),float(pairs[P[i]]['b'])) for i in range(n)])
    t0,t1=ts(Y[:,f,0].mean(1)),ts(Y[:,f,1].mean(1))
    print(f'  frame {f+1}: label bias {B_[inn].mean():+.2f} (sd over probes {B_[inn].std():.2f}); median |D| {np.median(abs(D[inn])):.2f}; mean t assignment 0/1 {t0.mean():.3f}/{t1.mean():.3f}; exponents {ex(t0):.2f}/{ex(t1):.2f}')
v=z['vid'].reshape(n,4,2,4)
for f in range(4):
    c=collections.Counter(v[:,f].ravel().tolist()).most_common(5); print(f'  frame {f+1} top token ids',[(k,round(m/v[:,f].size,3)) for k,m in c])
