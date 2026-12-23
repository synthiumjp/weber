import json,numpy as np
D='<CONSOLIDATED>/alpha_power/'
import sys; NZ=sys.argv[1]; R=json.load(open(D+f'power_results_{NZ}.json')); det=json.load(open(D+'deterministic.json')); rep=json.load(open(D+'repro.json'))
EST=['insample_PC1','cf_PC1_r2','cf_ln_r2','cf_PC1_cent','cf_ln_cent','V_eucl','V_resid']
CASES=sorted({k.split('|')[0] for k in R}); AL=[-0.3,-0.2,-0.1,0.0,0.1,0.2]
def pooled(mode,a,e,f,cases=CASES): return np.mean([R[f'{c}|{mode}|{a}'][e][f] for c in cases])
o=[]
for mode,name in (('iso','(a) isotropic injection'),('axis','(b) injection along the true ln-probe axis only')):
    o.append(f'\n### {name}: pooled over the 6 cases (3 models x early/late), 500 resamples per cell\n')
    for a in AL:
        pass
    o.append('Recovered alpha (mean over cases of the mean over resamples) / bias vs alpha_true / SD over resamples / jackknife-CI rejection rate of 0 (95%, t4)\n')
    o.append('| estimator | alpha_true | mean | bias | SD | P(CI excludes 0) |'); o.append('|---|---|---|---|---|---|')
    for e in EST:
        for a in AL:
            o.append(f'| {e} | {a:+.1f} | {pooled(mode,a,e,"mean"):+.3f} | {pooled(mode,a,e,"bias"):+.3f} | {pooled(mode,a,e,"sd"):.3f} | {pooled(mode,a,e,"reject"):.2f} |')
    o.append('\nGain = recovered(alpha_true=+0.2) - recovered(alpha_true=-0.2), divided by 0.4 (1 = estimator tracks the injected exponent):\n')
    o.append('| estimator | gain | baseline at alpha_true=0 (pooled mean) |'); o.append('|---|---|---|')
    for e in EST:
        g=(pooled(mode,0.2,e,'mean')-pooled(mode,-0.2,e,'mean'))/0.4
        o.append(f'| {e} | {g:.2f} | {pooled(mode,0.0,e,"mean"):+.3f} |')
    o.append('\nPower to detect (CI excludes 0 on the correct side), pooled over cases; and for the single case llama_instruct_late (the published -0.19 case):\n')
    o.append('| estimator | pooled a=-0.1 | pooled a=-0.2 | pooled a=+0.1 | pooled a=+0.2 | LI-late a=-0.1 | LI-late a=-0.2 | null FP pooled | null FP LI-late |'); o.append('|---|---|---|---|---|---|---|---|---|')
    for e in EST:
        c='llama_instruct_late'
        o.append(f'| {e} | {pooled(mode,-0.1,e,"reject_neg"):.2f} | {pooled(mode,-0.2,e,"reject_neg"):.2f} | {pooled(mode,0.1,e,"reject_pos"):.2f} | {pooled(mode,0.2,e,"reject_pos"):.2f} | {R[f"{c}|{mode}|-0.1"][e]["reject_neg"]:.2f} | {R[f"{c}|{mode}|-0.2"][e]["reject_neg"]:.2f} | {pooled(mode,0.0,e,"reject"):.2f} | {R[f"{c}|{mode}|0.0"][e]["reject"]:.2f} |')
    o.append('\nPublished procedure under injection (late band, 16 dependent layers; in-sample estimators; mean over the 3 late cases), P(event):\n')
    o.append('| measure | alpha_true | all 16 layers negative | all 16 same sign | t-test across layers p<0.05 | p<0.001 | p<1e-6 |'); o.append('|---|---|---|---|---|---|---|')
    late=[c for c in CASES if c.endswith('late')]
    for m in ('V_proj','V_eucl','V_resid'):
        for a in AL:
            f=lambda k: np.mean([R[f'{c}|{mode}|{a}']['published'][m][k] for c in late])
            o.append(f'| {m} | {a:+.1f} | {f("all_neg"):.3f} | {f("all_same_sign"):.3f} | {f("t_p05"):.3f} | {f("t_p001"):.3f} | {f("t_p1e6"):.3f} |')
o.append('\n### Per-case recovered mean (iso, in-sample PC1 / cf ln-probe centred) at each alpha_true\n')
o.append('| case | '+' | '.join(f'{a:+.1f}' for a in AL)+' |'); o.append('|---|'+'---|'*len(AL))
for c in CASES:
    o.append(f'| {c} | '+' | '.join(f'{R[f"{c}|iso|{a}"]["insample_PC1"]["mean"]:+.2f} / {R[f"{c}|iso|{a}"]["cf_ln_cent"]["mean"]:+.2f}' for a in AL)+' |')
o.append('\n### Deterministic baselines (no resampling; real residual structure rescaled to flat dispersion, then alpha_true=0)\n')
o.append('| case | mode | '+' | '.join(EST)+' |'); o.append('|---|---|'+'---|'*len(EST))
for c in CASES:
    for m in ('iso','axis'): o.append(f'| {c} | {m} | '+' | '.join(f'{det[f"{c}|{m}|0.0"][e]:+.3f}' for e in EST)+' |')
open(D+f'tables_{NZ}.md','w').write('\n'.join(o)); print('\n'.join(o))
