"""RECHECK task 1 (G6): Weber-v1 task B1 (cross-format comparison), Llama-3-8B-Instruct. POST HOC DESCRIPTIVE re-analysis of stored public data. No model runs.
Raw input: <CONSOLIDATED>/data/weberrepo/results/paradigm_b/llama_instruct/numerical/paradigm_b_raw.json  (task_type == 'B1', 1500 trials = 5 baselines x 6 ratios x 50 (25 A-correct + 25 B-correct)).
Own implementation (not the original code): raw accuracy by ratio; aggregate position-corrected cumulative-normal-with-lapse fit
  P(correct) = lapse/2 + (1-lapse) * Phi((ln ratio - mu)/sigma)   [the stored model of data/weberrepo/scripts/psychometric_corrected.py]
fitted by L-BFGS-B multi-start on the binomial likelihood; 75% crossing -> 'Weber fraction' = ratio - 1; prediction at ratio 1; bootstrap (percentile and BCa, jackknife acceleration).
usage: g6_recheck.py [nboot_per_proc]  (4 processes)"""
import json, sys, math, os
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm
from multiprocessing import Pool
os.environ.setdefault('OMP_NUM_THREADS','1')
HERE=os.path.dirname(os.path.abspath(__file__))
RAW='<CONSOLIDATED>/data/weberrepo/results/paradigm_b/%s/numerical/paradigm_b_raw.json'
STORED='<CONSOLIDATED>/data/weberrepo/results/paradigm_b/llama_instruct/numerical/psychometric_corrected.json'
RATIOS=[1.05,1.1,1.2,1.5,2.0,3.0]
def load(m):
    d=[t for t in json.load(open(RAW%m)) if t['task_type']=='B1']
    ratio=np.array([t['ratio'] for t in d]); base=np.array([t['baseline'] for t in d]); corrA=np.array([t['correct_answer']=='A' for t in d]); choseA=np.array([t['a_logit']>t['b_logit'] for t in d])
    ok=(choseA==corrA); stored_correct=np.array([bool(t['correct']) for t in d])
    return ratio,base,corrA,choseA,ok,stored_correct
def nll_fun(p,x,k,n,floor):
    mu,ls,lam=p; s=math.exp(ls)
    if floor=='lapse': P=lam/2+(1-lam)*norm.cdf((x-mu)/s)          # original model: lower asymptote lapse/2 (can fall below 50%)
    else: P=0.5+(0.5-lam)*norm.cdf((x-mu)/s)                         # 2AFC floor 0.5, upper asymptote 1-lam
    P=np.clip(P,1e-10,1-1e-10); return -np.sum(k*np.log(P)+(n-k)*np.log(1-P))
def fit(acc,n,floor='lapse'):
    x=np.log(RATIOS); k=np.round(np.asarray(acc)*n); best=None
    for mu0,s0,l0 in ((0.1,0.5,0.05),(0,1.0,0.1),(-1,0.6,0.02),(0.3,0.3,0.05),(-0.5,1.5,0.2)):
        r=minimize(nll_fun,[mu0,math.log(s0),l0],args=(x,k,n,floor),method='L-BFGS-B',bounds=[(-8,8),(math.log(1e-3),math.log(20)),(0,0.5 if floor=='lapse' else 0.49)])
        if best is None or r.fun<best.fun: best=r
    mu,ls,lam=best.x; s=math.exp(ls)
    if floor=='lapse':
        inner=(0.75-lam/2)/(1-lam); p1=lam/2+(1-lam)*norm.cdf(-mu/s)
    else:
        inner=0.25/(0.5-lam); p1=0.5+(0.5-lam)*norm.cdf(-mu/s)
    wf=math.exp(mu+s*norm.ppf(inner))-1 if 0<inner<1 else float('nan')
    return dict(mu=mu,sigma=s,lapse=lam,wf=wf,p_at_ratio1=p1,nll=best.fun)
def corrected(ratio,corrA,ok):
    """position-corrected accuracy per ratio, pooled over baselines: mean of (acc|A-correct, acc|B-correct); n total."""
    acc=[];n=[]
    for r in RATIOS:
        a=ok[(ratio==r)&corrA].mean(); b=ok[(ratio==r)&~corrA].mean(); acc.append((a+b)/2); n.append(int(np.sum(ratio==r)))
    return np.array(acc),np.array(n)
def boot_worker(args):
    seed,nrep,floor=args
    ratio,base,corrA,choseA,ok,_=load('llama_instruct'); rng=np.random.default_rng(seed)
    groups=[(ok[(ratio==r)&(corrA==ca)]) for r in RATIOS for ca in (True,False)]
    n=np.array([int(np.sum(ratio==r)) for r in RATIOS]); out=[]
    for _ in range(nrep):
        acc=[]
        for i in range(len(RATIOS)):
            ga,gb=groups[2*i],groups[2*i+1]
            acc.append((rng.choice(ga,len(ga)).mean()+rng.choice(gb,len(gb)).mean())/2)
        f=fit(np.array(acc),n,floor); out.append((f['wf'],f['p_at_ratio1']))
    return out
def jack_worker(args):
    idx_chunk,floor=args
    ratio,base,corrA,choseA,ok,_=load('llama_instruct'); res=[]
    n=np.array([int(np.sum(ratio==r)) for r in RATIOS])
    for i in idx_chunk:
        m=np.ones(len(ok),bool); m[i]=False; a,_n=corrected(ratio[m],corrA[m],ok[m]); res.append(fit(a,n,floor)['wf'])   # n kept; one trial removed (negligible)
    return res
def ci_bca(boot,pt,jk):
    boot=np.asarray([b for b in boot if np.isfinite(b)]); z0=norm.ppf(np.clip(np.mean(boot<pt),1e-10,1-1e-10))
    jk=np.asarray(jk); d=jk.mean()-jk; a=np.sum(d**3)/(6*np.sum(d**2)**1.5+1e-30)
    qs=[]
    for za in norm.ppf([.025,.975]):
        qs.append(norm.cdf(z0+(z0+za)/(1-a*(z0+za))))
    return np.percentile(boot,[2.5,97.5]).tolist(), np.percentile(boot,[100*q for q in qs]).tolist(), z0, a
if __name__=='__main__':
    nrep=int(sys.argv[1]) if len(sys.argv)>1 else 2500
    R={}
    ratio,base,corrA,choseA,ok,stored_correct=load('llama_instruct')
    print('n trials',len(ok),'; recomputed correct (chose A == correct A) agrees with stored t[correct] flag in',int((ok==stored_correct).sum()),'trials')
    R['n_trials']=int(len(ok)); R['recomputed_vs_stored_correct_agree']=int((ok==stored_correct).sum())
    print('\nRAW accuracy by ratio (Llama-3-8B-Instruct, B1, all 5 baselines pooled, n=250 each):')
    raw={}
    for r in RATIOS:
        k=ok[ratio==r]; p=k.mean(); lo=(p+1.96**2/(2*len(k))-1.96*math.sqrt(p*(1-p)/len(k)+1.96**2/(4*len(k)**2)))/(1+1.96**2/len(k)); hi=(p+1.96**2/(2*len(k))+1.96*math.sqrt(p*(1-p)/len(k)+1.96**2/(4*len(k)**2)))/(1+1.96**2/len(k))
        raw[str(r)]=dict(n=int(len(k)),acc=float(p),wilson95=[lo,hi],acc_A_correct=float(ok[(ratio==r)&corrA].mean()),acc_B_correct=float(ok[(ratio==r)&~corrA].mean()))
        print('  ratio %.2f  acc %.3f  [%.3f, %.3f]  (A-correct %.3f, B-correct %.3f)'%(r,p,lo,hi,raw[str(r)]['acc_A_correct'],raw[str(r)]['acc_B_correct']))
    R['raw_by_ratio']=raw
    acc=[raw[str(r)]['acc'] for r in RATIOS]; print('  monotone increasing across the six ratios? %s  (differences %s)'%(all(np.diff(acc)>0),np.round(np.diff(acc),3).tolist()))
    R['monotone']=bool(all(np.diff(acc)>0))
    # raw 1.05 vs 3.0 two-proportion
    k1=ok[ratio==1.05];k3=ok[ratio==3.0]; p1,p3=k1.mean(),k3.mean(); pp=(k1.sum()+k3.sum())/(len(k1)+len(k3)); z=(p3-p1)/math.sqrt(pp*(1-pp)*(1/len(k1)+1/len(k3))); print('  3.0 vs 1.05: difference %.3f, z %.2f, two-sided p %.2g (descriptive; one contrast chosen after seeing the endpoints)'%(p3-p1,z,2*norm.sf(abs(z))))
    R['endpoint_contrast']=dict(diff=float(p3-p1),z=float(z),p=float(2*norm.sf(abs(z))))
    # aggregate fit
    accc,n=corrected(ratio,corrA,ok); print('\nposition-corrected pooled accuracy:',np.round(accc,3).tolist())
    stored=json.load(open(STORED)); print('stored aggregate_accuracy:',stored['aggregate_accuracy'])
    R['corrected_acc']=accc.tolist()
    for floor,label in (('lapse','ORIGINAL MODEL (floor = lapse/2)'),('afc','SENSITIVITY: 2AFC floor 0.5')):
        pt=fit(accc,n,floor); print('\n%s point fit: mu %.4f sigma %.4f lapse %.2e -> P(correct) at ratio 1 = %.4f; 75%% crossing = ratio %.4f (WF %.4f); nll %.3f'%(label,pt['mu'],pt['sigma'],pt['lapse'],pt['p_at_ratio1'],1+pt['wf'],pt['wf'],pt['nll']))
        if floor=='lapse':
            sa=stored['psychometric_fits']['aggregate']; print('   stored: mu %.4f sigma %.4f lapse %.2e WF %.4f nll %.3f ; stored curve at ln ratio 0 = %.4f'%(sa['mu'],sa['sigma'],sa['lapse'],sa['weber_fraction'],sa['neg_loglik'],np.interp(0,sa['predicted_log_ratios'],sa['predicted_accuracy'])))
            R['stored_fit']=dict(mu=sa['mu'],sigma=sa['sigma'],lapse=sa['lapse'],wf=sa['weber_fraction'],p_at_1=float(np.interp(0,sa['predicted_log_ratios'],sa['predicted_accuracy'])))
        with Pool(4) as pool:
            parts=pool.map(boot_worker,[(1000+i,nrep,floor) for i in range(4)])
            bs=[x for p in parts for x in p]
            idx=list(range(len(ok))); chunks=[(idx[i::4],floor) for i in range(4)]
            jk=[x for p in pool.map(jack_worker,chunks) for x in p]
        wfs=np.array([b[0] for b in bs]); valid=np.isfinite(wfs)&(wfs>0)&(wfs<10)
        wv=wfs[valid]; p1s=np.array([b[1] for b in bs])
        pct,bca,z0,a=ci_bca(wv,pt['wf'],jk)
        print('   bootstrap (own seeds, %d reps, original exclusion rule 0<WF<10): valid %d; median WF %.3f; percentile 95%% [%.3f, %.3f]; BCa (jackknife a=%.4f, z0=%.3f) [%.3f, %.3f]; P(correct at ratio 1) 2.5-97.5%%: [%.3f, %.3f]'%(len(wfs),valid.sum(),np.median(wv),pct[0],pct[1],a,z0,bca[0],bca[1],*np.percentile(p1s,[2.5,97.5])))
        R[floor]=dict(point=pt,boot_n=int(len(wfs)),boot_valid=int(valid.sum()),median=float(np.median(wv)),percentile95=pct,bca95=bca,z0=float(z0),a_jack=float(a),p_at_ratio1_ci=np.percentile(p1s,[2.5,97.5]).tolist())
    # trend test on raw correct vs ln ratio (logistic), descriptive
    from scipy.optimize import minimize as mn
    y=ok.astype(float); x=np.log(ratio)
    def dev(X):
        f=lambda b: -np.sum(y*(X@b)-np.logaddexp(0,X@b)); r=mn(f,np.zeros(X.shape[1]),method='BFGS'); return 2*r.fun,r.x
    d0,_=dev(np.ones((len(y),1))); d1,b1=dev(np.column_stack([np.ones(len(y)),x]))
    print('\nlogistic trend, correct ~ ln ratio (trial level, baselines pooled, no random effects): delta deviance %.2f, slope %.3f; (preprint v2 reports delta deviance 7.51 for an unspecified model)'%(d0-d1,b1[1]))
    R['trend_delta_deviance']=float(d0-d1)
    # logit P(choose A) on signed ln ratio, as in b1_refit.py
    s=np.where(corrA,1,-1)*x; X=np.column_stack([np.ones(len(s)),s]); yy=choseA.astype(float)
    f=lambda b: -np.sum(yy*(X@b)-np.logaddexp(0,X@b)); r=mn(f,np.zeros(2),method='BFGS'); b=r.x
    print('b1_refit-style logit P(choose A) = %.3f + %.3f * signed ln ratio ; 75%% point ratio %.2f (original out: +0.282 + 2.525, ratio 1.55)'%(b[0],b[1],math.exp(math.log(3)/b[1])))
    R['logit_fit']=dict(b0=float(b[0]),b1=float(b[1]),ratio75=float(math.exp(math.log(3)/b[1])))
    # accuracy by format (claim to be checked, original out)
    json.dump(R,open(f'{HERE}/g6_recheck.json','w'),indent=1,default=float)
