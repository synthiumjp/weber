# Injection power/bias check for scalar-variability alpha (arXiv 2604.04469). CPU only. Run with python -I.
import numpy as np, sys, json, os, time
from scipy import stats
from multiprocessing import Pool
os.environ.setdefault('OMP_NUM_THREADS','1')
ROOT='<CONSOLIDATED>/data/weberrepo/results'
OUT='<CONSOLIDATED>/alpha_power'
M=np.array([1,2,3,4,5,6,7,8,9,10,15,20,30,40,50,60,70,80,90,100,150,200,300,500,700,1000.]); LN=np.log(M)
NREF=float(np.exp(LN.mean()))   # geometric-mean magnitude
MODELS=['llama_instruct','llama_base','mistral_instruct']
BANDS={'early':list(range(3,9)),'late':list(range(16,32))}
EST=['insample_PC1','cf_PC1_r2','cf_ln_r2','cf_PC1_cent','cf_ln_cent','V_eucl','V_resid']
xc=LN-LN.mean(); Sxx=(xc**2).sum()
def slope(v): return float(xc@np.log(v)/Sxx)

def lnprobe_axis(Cz,ridge=1e-3):
    Kc=Cz@Cz.T; al=np.linalg.solve(Kc+ridge*np.trace(Kc)/len(Cz)*np.eye(len(Cz)),LN-LN.mean()); w=Cz.T@al; return w/np.linalg.norm(w)
def pc1(Cz): return np.linalg.svd(Cz,full_matrices=False)[2][0]

def layer_slopes(Z):
    """Z: (26, nc, k) one layer, coordinates in an orthonormal basis (rotation invariant). Returns 7 slopes."""
    nc=Z.shape[1]; C=Z.mean(1); Cz=C-C.mean(0)
    v=pc1(Cz); s_ins=slope((Z@v).std(1,ddof=1))
    P=[np.zeros((26,nc)) for _ in range(4)]
    for h in range(nc):
        tr=[c for c in range(nc) if c!=h]; Ct=Z[:,tr].mean(1); mu=Ct.mean(0); Ctz=Ct-mu
        v1=pc1(Ctz); w=lnprobe_axis(Ctz)
        P[0][:,h]=Z[:,h]@v1; P[1][:,h]=Z[:,h]@w            # r2-style: raw, unaligned
        sg=np.sign((Ctz@v1)@xc) or 1.0
        P[2][:,h]=(Z[:,h]-mu)@v1*sg; P[3][:,h]=(Z[:,h]-mu)@w   # centred on training mean, sign aligned
    sd=[slope(p.std(1,ddof=1)) for p in P]
    D=Z-C[:,None]; v_eu=slope(np.linalg.norm(D,axis=2).mean(1))
    se=Z.mean(0); Za=Z-(se-se.mean(0))[None]; Ca=Za.mean(1); v_re=slope(np.linalg.norm(Za-Ca[:,None],axis=2).mean(1))
    return [s_ins,sd[0],sd[1],sd[2],sd[3],v_eu,v_re]

def all_layers(Z):  # Z (26,nc,L,k) -> (7,L)
    return np.array([layer_slopes(Z[:,:,l]) for l in range(Z.shape[2])]).T

def jackknife(Z):
    full=all_layers(Z); th=full.mean(1); nc=Z.shape[1]
    js=np.array([all_layers(Z[:,[c for c in range(nc) if c!=j]]).mean(1) for j in range(nc)])
    se=np.sqrt((nc-1)/nc*((js-js.mean(0))**2).sum(0)); return full,th,se

def load_case(mk,band):
    X=np.load(f'{ROOT}/paradigm_a/{mk}/numerical/hidden_states.npz')['per_carrier'][:,:,BANDS[band],:].astype(np.float64)
    nl=X.shape[2]; Zs=[]; 
    for l in range(nl):
        Y=X[:,:,l,:].reshape(130,-1); Q,_=np.linalg.qr(Y.T); Zs.append((Y@Q).reshape(26,5,-1))
    return np.stack(Zs,2)   # (26,5,L,130)

def prep(Z):
    C=Z.mean(1); R=Z-C[:,None]; L=Z.shape[2]
    W=np.zeros((L,Z.shape[3]))
    for l in range(L):
        Cz=C[:,l]-C[:,l].mean(0); W[l]=lnprobe_axis(Cz)
    return C,R,W

def base(R,W,mode):
    R0=R.copy()
    if mode=='iso':
        V=np.linalg.norm(R,axis=3).mean(1)          # (26,L)
        R0=R*(V.mean(0)/V)[:,None,:,None]
    else:
        a=np.einsum('ncld,ld->ncl',R,W); sd=a.std(1,ddof=1); f=sd.mean(0)/sd   # (26,L)
        R0=R+((f[:,None,:]-1)*a)[...,None]*W[None,None]
    return R0

def inject(R0,W,mode,alpha):
    f=(M/NREF)**alpha
    if mode=='iso': return R0*f[:,None,None,None]
    a=np.einsum('ncld,ld->ncl',R0,W); return R0+((f[:,None,None]-1)*a)[...,None]*W[None,None]

def remix(R0,rng):
    s=R0.mean(0); e=R0-s[None]
    def mix(X,g): 
        Y=np.einsum('...ij,...jlk->...ilk',g,X)/2.0; return Y-Y.mean(-3,keepdims=True)
    s2=mix(s,rng.standard_normal((5,5))); e2=mix(e,rng.standard_normal((26,5,5)))
    return s2[None]+e2

def remix_joint(R0,rng):
    g=rng.standard_normal((26,5,5)); Y=np.einsum('nij,njlk->nilk',g,R0)/2.0; return Y-Y.mean(1,keepdims=True)
def boot(R0,rng):
    idx=rng.integers(0,5,5); Y=R0[:,idx]; return Y-Y.mean(1,keepdims=True)
def cell(args):
    key,noise,alpha,mode,seed,nsim=args
    rm={'split':remix,'joint':remix_joint,'boot':boot}[noise]
    C,R,W=CASES[key]; R0=BASES[(key,mode)]; rng=np.random.default_rng(seed)
    res=[];lay=[]
    for _ in range(nsim):
        Rn=inject(rm(R0,rng),W,mode,alpha); Y=C[:,None]+Rn
        full,th,se=jackknife(Y); res.append((th,se)); lay.append(full[[0,5,6]])
    return (key,noise),mode,alpha,np.array([r[0] for r in res]),np.array([r[1] for r in res]),np.array(lay)

CASES={};BASES={}
def init_globals(cs,bs):
    global CASES,BASES; CASES=cs;BASES=bs

def summarize(th,se,lay,alpha):
    out={}
    tcrit=stats.t.ppf(0.975,4)
    for i,e in enumerate(EST):
        t=th[:,i]; s=se[:,i]; lo=t-tcrit*s; hi=t+tcrit*s
        out[e]=dict(mean=float(t.mean()),sd=float(t.std(ddof=1)),bias=float(t.mean()-alpha),
          reject=float(np.mean((lo>0)|(hi<0))),reject_neg=float(np.mean(hi<0)),reject_pos=float(np.mean(lo>0)),
          jack_se_mean=float(s.mean()),cover_truth=float(np.mean((lo<=alpha)&(hi>=alpha))))
    # published procedure on in-sample PC1, V_eucl, V_resid across layers
    L=lay.shape[2]; pub={}
    for j,nm in enumerate(['V_proj','V_eucl','V_resid']):
        A=lay[:,j,:]; neg=(A<0).sum(1); pos=(A>0).sum(1)
        tt=stats.ttest_1samp(A,0,axis=1); p=tt.pvalue
        pub[nm]=dict(all_neg=float(np.mean(neg==L)),all_same_sign=float(np.mean((neg==L)|(pos==L))),
          maj_neg=float(np.mean(neg>L/2)),t_p05=float(np.mean(p<0.05)),t_p001=float(np.mean(p<0.001)),t_p1e6=float(np.mean(p<1e-6)),
          binom_p_lt_1e3_neg=float(np.mean(neg>=L)*1.0))
    out['published']=pub; return out

def repro():
    print('== reproduction ==',flush=True); rep={}
    tab={('llama_instruct','early'):(-.05,-.02,-.02),('llama_instruct','late'):(-.19,-.03,-.14),('llama_base','early'):(-.13,-.07,-.09),('llama_base','late'):(-.08,.04,.01),('mistral_instruct','early'):(-.22,0,-.14),('mistral_instruct','late'):(-.21,-.10,-.10)}
    for mk in MODELS:
        X=np.load(f'{ROOT}/paradigm_a/{mk}/numerical/hidden_states.npz')['per_carrier'].astype(np.float64)
        # published definitions on full-d data, layers 16..31
        ve=[];vr=[];vp=[]
        for l in range(16,32):
            Y=X[:,:,l,:]; Cc=Y.mean(1)
            ve.append(slope(np.linalg.norm(Y-Cc[:,None],axis=2).mean(1)))
            sm=Y.mean(0); Ya=Y-(sm-sm.mean(0))[None]; vr.append(slope(np.linalg.norm(Ya-Ya.mean(1)[:,None],axis=2).mean(1)))
            v=np.linalg.svd(Cc-Cc.mean(0),full_matrices=False)[2][0]; vp.append(slope((Y@v).std(1,ddof=1)))
        rep[mk]=dict(pub_V_eucl=float(np.mean(ve)),pub_V_resid=float(np.mean(vr)),pub_V_proj=float(np.mean(vp)),neg_layers_proj=int(np.sum(np.array(vp)<0)),
           t_p_proj=float(stats.ttest_1samp(vp,0).pvalue))
        print(mk,{k:round(v,4) for k,v in rep[mk].items()},flush=True)
        del X
        for band in BANDS:
            Z=load_case(mk,band); full=all_layers(Z).mean(1)
            rep[f'{mk}_{band}']=dict(zip(EST,map(float,full)))
            t=tab[(mk,band)]
            print(f'  {band}: ours ins {full[0]:+.2f} cfPC1(r2) {full[1]:+.2f} cfLn(r2) {full[2]:+.2f} | ALPHA_CHECK {t} | centred/aligned cfPC1 {full[3]:+.2f} cfLn {full[4]:+.2f}',flush=True)
    json.dump(rep,open(OUT+'/repro.json','w'),indent=1)

def main(nsim,nproc,noises):
    alphas=[-0.3,-0.2,-0.1,0.0,0.1,0.2]; cs={};bs={};jobs=[];base_det={}
    for mk in MODELS:
        for band in BANDS:
            Z=load_case(mk,band); key=f'{mk}_{band}'; C,R,W=prep(Z); cs[key]=(C,R,W)
            for mode in ('iso','axis'):
                bs[(key,mode)]=base(R,W,mode)
                # deterministic (no resampling) injection: bias of estimators with real residual structure
                for a in alphas:
                    Y=C[:,None]+inject(bs[(key,mode)],W,mode,a); base_det[f'{key}|{mode}|{a}']=dict(zip(EST,map(float,all_layers(Y).mean(1))))
    if 'det' in noises or True: json.dump(base_det,open(OUT+'/deterministic.json','w'),indent=1)
    print('deterministic done',flush=True)
    seed=1000
    for key in cs:
        for mode in ('iso','axis'):
            for a in alphas:
                seed+=1; [jobs.append((key,nz,a,mode,seed,nsim//10)) for nz in noises]
    # split each cell into 10 chunks for balance
    jobs2=[]
    for (key,nz,a,mode,seed,n) in jobs:
        for ch in range(10): jobs2.append((key,nz,a,mode,seed*100+ch,n))
    t0=time.time(); agg={}
    with Pool(nproc,initializer=init_globals,initargs=(cs,bs)) as pool:
        for i,r in enumerate(pool.imap_unordered(cell,jobs2)):
            kn,mode,a,th,se,lay=r; agg.setdefault((kn,mode,a),[]).append((th,se,lay))
            if i%60==0: print(i,len(jobs2),round(time.time()-t0),flush=True)
    for nz in noises:
      res={}
      for (kn,mode,a),L in agg.items():
        key,nzz=kn
        if nzz!=nz: continue
        th=np.concatenate([x[0] for x in L]);se=np.concatenate([x[1] for x in L]);lay=np.concatenate([x[2] for x in L])
        res[f'{key}|{mode}|{a}']=summarize(th,se,lay,a); res[f'{key}|{mode}|{a}']['nsim']=len(th)
      json.dump(res,open(OUT+f'/power_results_{nz}.json','w'),indent=1)
    print('done',time.time()-t0)

if __name__=='__main__':
    if sys.argv[1]=='repro': repro()
    elif sys.argv[1]=='test':
        mk,band='llama_instruct','late'; Z=load_case(mk,band); C,R,W=prep(Z)
        for mode in ('iso','axis'):
            R0=base(R,W,mode); Y=C[:,None]+R0; print(mode,'baseline alpha0',dict(zip(EST,np.round(all_layers(Y).mean(1),3))))
        t=time.time(); rng=np.random.default_rng(0); Y=C[:,None]+inject(remix(R0,rng),W,'axis',-0.2); f,th,se=jackknife(Y); print(time.time()-t,np.round(th,3),np.round(se,3))
    else: main(int(sys.argv[2]),int(sys.argv[3]),sys.argv[4].split(','))
