import numpy as np
E='<REPO_ROOT>/m3_pilot/extractions/'
PL={'llama3-8b-base':(8,25),'llama3-8b-instruct':(8,25),'gemma2-9b-it':(11,34),'mistral-7b-instruct':(8,25),'phi35-mini-instruct':(8,25),'qwen25-7b-instruct':(7,22)}
def cv(a,b): return ((a[:,None]-a[None])*(b[:,None]-b[None])).sum(-1)
def avg(cond,m,lo,hi):
    z=np.load(E+f'm3_centroids_{cond}_{m}.npz'); v=list(z['values']); A,B=z['rsa_centroids'],z['b0_centroids']
    iu=np.triu_indices(len(v),1); acc=0; accA=0; accB=0
    for L in range(lo,hi+1):
        D=cv(A[:,L],B[:,L]); acc=acc+D/D[iu].mean()
        for X,nm in ((A,'a'),(B,'b')):
            d=((X[:,L][:,None]-X[:,L][None])**2).sum(-1); d=d/d[iu].mean()
            if nm=='a': accA=accA+d
            else: accB=accB+d
    k=hi-lo+1; return v,acc/k,accA/k,accB/k
cross=[(98,101),(99,102),(99,101)]; within=[(95,98),(102,105),(98,99),(101,102)]
print("decade_100: cross pairs excl.100 (dlog~0.03, dl.2-3) vs within dlog~0.03 (95-98,102-105); ratio; same in half a / half b")
for m,(lo,hi) in PL.items():
    v,D,Da,Db=avg('decade_100',m,lo,hi); g=lambda M,p: M[v.index(p[0]),v.index(p[1])]
    r=lambda M: np.mean([g(M,p) for p in cross[:2]])/np.mean([g(M,p) for p in within[:2]])
    print(f"{m:20s} cross {np.mean([g(D,p) for p in cross[:2]]):.2f} within {np.mean([g(D,p) for p in within[:2]]):.2f} ratio cv {r(D):.2f}  a {r(Da):.2f} b {r(Db):.2f}")
