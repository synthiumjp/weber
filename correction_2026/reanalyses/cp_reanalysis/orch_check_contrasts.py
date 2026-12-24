import numpy as np, sys
from scipy.stats import spearmanr
E='<REPO_ROOT>/m3_pilot/extractions/'
PL={'llama3-8b-instruct':(8,25),'mistral-7b-instruct':(8,25),'gemma2-9b-it':(11,34),'qwen25-7b-instruct':(7,22),'phi35-mini-instruct':(8,25),'llama3-8b-base':(8,25)}
rng=np.random.default_rng(0)
def cv(a,b):
    da=a[:,None,:]-a[None,:,:]; db=b[:,None,:]-b[None,:,:]
    return (da*db).sum(-1)
for m,(lo,hi) in PL.items():
    z=np.load(E+f'm3_centroids_decade_100_{m}.npz'); v=list(z['values']); A=z['rsa_centroids']; B=z['b0_centroids']
    i=lambda x: v.index(x)
    c100=[];r1=[];J=[];uR=[]
    iu=np.triu_indices(len(v),1)
    cat=(np.array(v)>=100).astype(float); dc=(cat[:,None]!=cat[None,:]).astype(float)[iu]
    lg=np.log(v); dl=np.abs(lg[:,None]-lg[None,:])[iu]
    ld=np.array([str(x)[-1] for x in v]); dd=(ld[:,None]!=ld[None,:]).astype(float)[iu]
    rd=np.array([x%10==0 for x in v]).astype(float); rr=(rd[:,None]+rd[None,:])[iu]
    for L in range(lo,hi+1):
        D=cv(A[:,L],B[:,L]); D=D/D[iu].mean()
        c100.append(D[i(99),i(100)]-D[i(100),i(101)])
        J.append(D[i(99),i(101)]/D[i(99),i(100)])
        y=D[iu]
        X0=np.column_stack([np.ones_like(y),dl,dd,rr]); X1=np.column_stack([X0,dc])
        r=lambda X: 1-((y-X@np.linalg.lstsq(X,y,rcond=None)[0])**2).sum()/((y-y.mean())**2).sum()
        uR.append(r(X1)-r(X0))
    print(f"{m:22s} c100 mean {np.mean(c100):+.3f} frac>0 {np.mean(np.array(c100)>0):.2f}  J(99,101)/d(99,100) {np.mean(J):.2f}  uniqueR2 cat {np.mean(uR):.2f}")
print("pair d2cv (normalised, primary-layer mean)")
pairs=[(98,99),(99,100),(100,101),(101,102),(99,101),(98,101),(99,102),(90,95),(110,120),(95,98),(102,105)]
for m,(lo,hi) in PL.items():
    z=np.load(E+f'm3_centroids_decade_100_{m}.npz'); v=list(z['values']); A=z['rsa_centroids']; B=z['b0_centroids']
    iu=np.triu_indices(len(v),1); acc=np.zeros((len(v),len(v)))
    for L in range(lo,hi+1):
        D=cv(A[:,L],B[:,L]); acc+=D/D[iu].mean()
    acc/= (hi-lo+1)
    print(f"{m:22s}"+" ".join(f"{a}-{b}:{acc[v.index(a),v.index(b)]:.2f}" for a,b in pairs))
