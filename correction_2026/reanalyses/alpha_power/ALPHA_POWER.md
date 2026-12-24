# ALPHA_POWER: injection power/bias check for the scalar-variability alpha of arXiv 2604.04469

Date 2026-12-09. CPU only. Data: github.com/synthiumjp/weber at commit `80ed0dac33ce53f3cf40748b11e1eb0b8788be43` (real npz, not LFS), cloned to `data/weberrepo` (not synced). Code: `power.py` (estimators, injection, simulation), `report.py`, `real_jackknife.py`. Results: `repro.json`, `deterministic.json`, `power_results_{joint,split,boot}.json`, `real_jackknife.json`, full tables `tables_{joint,split}.md`. Run with `python -I`.

## 1. Reproduction check (passes)

Published definitions on full-dimensional data, layers 16-31, mean OLS slope of ln V on ln n: Llama-Instruct V_eucl -0.0461, V_resid -0.0088, V_proj -0.189 (published -0.046 / -0.009 / -0.189); Llama-Base -0.031 / -0.005 / -0.085; Mistral -0.042 / -0.007 / -0.210. V_proj negative at 16/16 layers in all three models. The six ALPHA_CHECK cases (in-sample PC1, cross-fit PC1, cross-fit ln-probe, r2_smooth_axis.py conventions) reproduce to the printed 2 decimals in all 18 numbers (`repro.json`).

Finding while reproducing: the r2 cross-fit projects the held-out carrier on a fold-specific axis without centring and without fixing the axis sign. The fold-specific grand-mean offsets add a between-carrier component that is constant in n, which shrinks the slope toward 0 (injection gain of cf_PC1_r2 is 0.3-0.5, below). Centred and sign-aligned variants (`*_cent`) give cross-fit values much closer to in-sample: PC1 late -0.12 / -0.08 / -0.12 (Llama-I / Llama-B / Mistral) against r2 -0.03 / +0.04 / -0.10. So part of the "cross-fitting roughly halves the slope" result in ALPHA_CHECK is an artifact of the r2 projection, not of cross-fitting. Both versions are carried below (`_r2`, `_cent`).

## 2. Design

- Cases: 3 models x early (layers 3-8) / late (layers 16-31) as in r2; the late band is also the published 16-layer primary set. 26 magnitudes x 5 carriers. All estimators are rotation invariant, so each layer is projected exactly into the 130-dim span of its own vectors (speed only).
- Alpha-neutral base (per layer, per magnitude rescale of the carrier residuals Y[n,c]-mean_c Y[n,c]): (a) isotropic: whole residual rescaled so V_eucl is constant across n. Verified: V_eucl slope 0.000 in all six cases. (b) axis: only the component along the true direction (full-data ln-probe axis) rescaled to constant SD; orthogonal part left as measured.
- Verification that the base has alpha = 0: true for V_eucl in (a) only. The projected estimators do NOT give 0 on the base (`deterministic.json`): in (a) in-sample PC1 gives -0.14 (Llama-I late), -0.17 (Mistral late), -0.15 (Mistral early), -0.05 to -0.08 (Llama-B), about 0 (Llama-I early); pooled -0.10. That is, with total dispersion exactly flat, the share of dispersion lying along PC1 still falls with n. This is an anisotropy effect (see section 5).
- Injection: residual of magnitude n multiplied by (n/n_ref)^alpha_true, alpha_true in {-0.3,-0.2,-0.1,0,+0.1,+0.2}, either on the whole vector (a) or on the axis component only (b). n_ref = geometric mean of the 26 magnitudes (about 27): the fitted slope is invariant to n_ref, which only sets the overall level (so the injected data have the same typical dispersion as the real data rather than being inflated or deflated at one end).
- Noise propagation (500 resamples per cell, 72 cells per noise model). Without resampling the recovered alpha is deterministic, so a resampling model is needed. PRIMARY "joint": for every magnitude the 5 carrier residuals are replaced by random Gaussian combinations of the 5 real residuals (centred), which preserves the per-magnitude covariance in expectation (anisotropy included) but not carrier identity across magnitudes. SENSITIVITY "split": carrier effects (mean across n) and the per-magnitude remainder are mixed independently; this destroys the real correlation between them, so the recovered baseline at alpha_true=0 is about 0 for all estimators (not the real-data baseline). The third option, carrier bootstrap with replacement (`power_results_boot.json`), is NOT reported: duplicated carriers give zero-SD cells and NaN jackknife values and the cross-fit leaks the held-out carrier. In both reported models layers share the same random draw, so layer dependence is at the high end (real layers are strongly but not perfectly dependent).
- Honest interval: delete-one-carrier jackknife (5 replicates, each recomputed with 4 carriers incl. refitted axes) of the band-mean alpha, 95% CI = estimate +/- t(4) x SE. No t-tests across layers. Power = fraction of resamples whose CI lies on the correct side of 0; null FP = two-sided rejection at alpha_true = 0. Jackknife SE for cross-fit estimators is about 0.09 (4-carrier refits are noisy) against a Monte Carlo SD of 0.037, so the interval is conservative for those; the power numbers are for the interval a user could actually compute from 5 carriers.
- Estimators: insample_PC1 (published V_proj), cf_PC1/cf_ln (leave-one-carrier-out; `_r2` = r2_smooth_axis.py convention; `_cent` = centred on training mean and sign-aligned), V_eucl, V_resid (published definitions).

## 3. Results (full tables: `tables_joint.md`, `tables_split.md`)

**PRIMARY noise model (per-magnitude covariance preserved); (a) isotropic injection.** Cell = recovered band-mean alpha (SD over 500 resamples; rejection rate of 0 by the jackknife CI), mean over the 6 cases:

| estimator | a=-0.3 | a=-0.2 | a=-0.1 | a=+0.0 | a=+0.1 | a=+0.2 |
|---|---|---|---|---|---|---|
| insample_PC1 | -0.40 (sd 0.04; rej 0.66) | -0.30 (sd 0.04; rej 0.49) | -0.20 (sd 0.04; rej 0.31) | -0.10 (sd 0.04; rej 0.09) | +0.00 (sd 0.04; rej 0.01) | +0.10 (sd 0.03; rej 0.03) |
| cf_PC1_r2 | -0.05 (sd 0.07; rej 0.06) | -0.06 (sd 0.06; rej 0.07) | -0.05 (sd 0.05; rej 0.07) | -0.01 (sd 0.03; rej 0.04) | +0.04 (sd 0.03; rej 0.06) | +0.10 (sd 0.03; rej 0.14) |
| cf_ln_r2 | -0.21 (sd 0.04; rej 0.45) | -0.16 (sd 0.04; rej 0.24) | -0.09 (sd 0.04; rej 0.06) | -0.02 (sd 0.04; rej 0.02) | +0.06 (sd 0.04; rej 0.03) | +0.12 (sd 0.04; rej 0.17) |
| cf_PC1_cent | -0.40 (sd 0.04; rej 0.89) | -0.30 (sd 0.04; rej 0.72) | -0.20 (sd 0.04; rej 0.39) | -0.08 (sd 0.04; rej 0.09) | +0.03 (sd 0.04; rej 0.03) | +0.15 (sd 0.04; rej 0.21) |
| cf_ln_cent | -0.24 (sd 0.04; rej 0.53) | -0.18 (sd 0.04; rej 0.24) | -0.10 (sd 0.04; rej 0.07) | -0.02 (sd 0.04; rej 0.01) | +0.06 (sd 0.04; rej 0.03) | +0.14 (sd 0.04; rej 0.15) |
| V_eucl | -0.30 (sd 0.02; rej 1.00) | -0.20 (sd 0.02; rej 1.00) | -0.10 (sd 0.02; rej 0.89) | +0.00 (sd 0.02; rej 0.03) | +0.10 (sd 0.02; rej 0.88) | +0.20 (sd 0.02; rej 1.00) |
| V_resid | -0.27 (sd 0.02; rej 1.00) | -0.18 (sd 0.02; rej 1.00) | -0.09 (sd 0.02; rej 0.88) | +0.00 (sd 0.02; rej 0.03) | +0.09 (sd 0.02; rej 0.87) | +0.19 (sd 0.02; rej 1.00) |

**PRIMARY noise model (per-magnitude covariance preserved); (b) axis-only injection.** Cell = recovered band-mean alpha (SD over 500 resamples; rejection rate of 0 by the jackknife CI), mean over the 6 cases:

| estimator | a=-0.3 | a=-0.2 | a=-0.1 | a=+0.0 | a=+0.1 | a=+0.2 |
|---|---|---|---|---|---|---|
| insample_PC1 | -0.28 (sd 0.04; rej 0.46) | -0.21 (sd 0.04; rej 0.29) | -0.14 (sd 0.04; rej 0.13) | -0.06 (sd 0.04; rej 0.03) | +0.00 (sd 0.04; rej 0.01) | +0.07 (sd 0.04; rej 0.02) |
| cf_PC1_r2 | -0.07 (sd 0.05; rej 0.07) | -0.04 (sd 0.04; rej 0.04) | -0.02 (sd 0.04; rej 0.02) | +0.01 (sd 0.03; rej 0.01) | +0.03 (sd 0.03; rej 0.03) | +0.06 (sd 0.03; rej 0.06) |
| cf_ln_r2 | -0.18 (sd 0.04; rej 0.24) | -0.12 (sd 0.04; rej 0.09) | -0.06 (sd 0.04; rej 0.02) | +0.02 (sd 0.04; rej 0.00) | +0.09 (sd 0.04; rej 0.07) | +0.15 (sd 0.04; rej 0.26) |
| cf_PC1_cent | -0.23 (sd 0.04; rej 0.54) | -0.18 (sd 0.04; rej 0.34) | -0.13 (sd 0.04; rej 0.16) | -0.08 (sd 0.04; rej 0.06) | -0.02 (sd 0.04; rej 0.02) | +0.03 (sd 0.04; rej 0.02) |
| cf_ln_cent | -0.18 (sd 0.04; rej 0.22) | -0.13 (sd 0.03; rej 0.09) | -0.06 (sd 0.04; rej 0.01) | +0.02 (sd 0.04; rej 0.00) | +0.09 (sd 0.04; rej 0.07) | +0.16 (sd 0.04; rej 0.26) |
| V_eucl | -0.05 (sd 0.02; rej 0.32) | -0.05 (sd 0.02; rej 0.31) | -0.05 (sd 0.02; rej 0.32) | -0.05 (sd 0.02; rej 0.29) | -0.04 (sd 0.02; rej 0.28) | -0.04 (sd 0.02; rej 0.27) |
| V_resid | -0.05 (sd 0.02; rej 0.32) | -0.04 (sd 0.02; rej 0.31) | -0.04 (sd 0.02; rej 0.31) | -0.04 (sd 0.02; rej 0.28) | -0.04 (sd 0.02; rej 0.28) | -0.04 (sd 0.02; rej 0.26) |

**SENSITIVITY noise model (carrier effect and per-magnitude part resampled independently); (a) isotropic injection.** Cell = recovered band-mean alpha (SD over 500 resamples; rejection rate of 0 by the jackknife CI), mean over the 6 cases:

| estimator | a=-0.3 | a=-0.2 | a=-0.1 | a=+0.0 | a=+0.1 | a=+0.2 |
|---|---|---|---|---|---|---|
| insample_PC1 | -0.29 (sd 0.03; rej 0.98) | -0.19 (sd 0.03; rej 0.84) | -0.09 (sd 0.03; rej 0.38) | +0.01 (sd 0.03; rej 0.03) | +0.11 (sd 0.03; rej 0.45) | +0.21 (sd 0.03; rej 0.87) |
| cf_PC1_r2 | -0.15 (sd 0.06; rej 0.23) | -0.08 (sd 0.04; rej 0.17) | -0.02 (sd 0.03; rej 0.07) | +0.02 (sd 0.02; rej 0.06) | +0.07 (sd 0.03; rej 0.19) | +0.12 (sd 0.04; rej 0.25) |
| cf_ln_r2 | -0.28 (sd 0.05; rej 0.56) | -0.19 (sd 0.04; rej 0.52) | -0.09 (sd 0.03; rej 0.25) | +0.01 (sd 0.03; rej 0.02) | +0.10 (sd 0.03; rej 0.35) | +0.20 (sd 0.03; rej 0.67) |
| cf_PC1_cent | -0.25 (sd 0.02; rej 0.94) | -0.17 (sd 0.02; rej 0.81) | -0.08 (sd 0.03; rej 0.33) | +0.00 (sd 0.03; rej 0.03) | +0.09 (sd 0.03; rej 0.35) | +0.18 (sd 0.03; rej 0.81) |
| cf_ln_cent | -0.24 (sd 0.02; rej 0.97) | -0.17 (sd 0.02; rej 0.88) | -0.08 (sd 0.02; rej 0.35) | +0.01 (sd 0.03; rej 0.01) | +0.09 (sd 0.02; rej 0.46) | +0.17 (sd 0.02; rej 0.94) |
| V_eucl | -0.29 (sd 0.01; rej 1.00) | -0.19 (sd 0.01; rej 1.00) | -0.09 (sd 0.01; rej 1.00) | +0.01 (sd 0.01; rej 0.05) | +0.11 (sd 0.01; rej 1.00) | +0.21 (sd 0.01; rej 1.00) |
| V_resid | -0.14 (sd 0.02; rej 0.99) | -0.12 (sd 0.02; rej 1.00) | -0.07 (sd 0.02; rej 0.73) | +0.02 (sd 0.02; rej 0.07) | +0.10 (sd 0.02; rej 0.97) | +0.15 (sd 0.02; rej 1.00) |

**SENSITIVITY noise model (carrier effect and per-magnitude part resampled independently); (b) axis-only injection.** Cell = recovered band-mean alpha (SD over 500 resamples; rejection rate of 0 by the jackknife CI), mean over the 6 cases:

| estimator | a=-0.3 | a=-0.2 | a=-0.1 | a=+0.0 | a=+0.1 | a=+0.2 |
|---|---|---|---|---|---|---|
| insample_PC1 | -0.19 (sd 0.03; rej 0.79) | -0.13 (sd 0.03; rej 0.60) | -0.06 (sd 0.03; rej 0.22) | +0.00 (sd 0.03; rej 0.03) | +0.07 (sd 0.03; rej 0.24) | +0.13 (sd 0.03; rej 0.61) |
| cf_PC1_r2 | -0.09 (sd 0.03; rej 0.12) | -0.05 (sd 0.03; rej 0.11) | -0.02 (sd 0.02; rej 0.03) | +0.02 (sd 0.02; rej 0.06) | +0.07 (sd 0.02; rej 0.26) | +0.11 (sd 0.02; rej 0.48) |
| cf_ln_r2 | -0.24 (sd 0.04; rej 0.74) | -0.16 (sd 0.03; rej 0.53) | -0.08 (sd 0.03; rej 0.18) | +0.01 (sd 0.03; rej 0.02) | +0.10 (sd 0.03; rej 0.28) | +0.18 (sd 0.03; rej 0.60) |
| cf_PC1_cent | -0.16 (sd 0.03; rej 0.74) | -0.11 (sd 0.03; rej 0.52) | -0.05 (sd 0.03; rej 0.19) | -0.00 (sd 0.03; rej 0.02) | +0.05 (sd 0.03; rej 0.17) | +0.11 (sd 0.03; rej 0.49) |
| cf_ln_cent | -0.21 (sd 0.03; rej 0.73) | -0.14 (sd 0.03; rej 0.55) | -0.07 (sd 0.02; rej 0.19) | +0.01 (sd 0.02; rej 0.01) | +0.09 (sd 0.03; rej 0.29) | +0.16 (sd 0.03; rej 0.63) |
| V_eucl | -0.01 (sd 0.01; rej 0.07) | -0.01 (sd 0.01; rej 0.06) | -0.01 (sd 0.01; rej 0.05) | -0.01 (sd 0.01; rej 0.04) | -0.00 (sd 0.01; rej 0.04) | -0.00 (sd 0.01; rej 0.03) |
| V_resid | -0.01 (sd 0.02; rej 0.05) | -0.01 (sd 0.02; rej 0.05) | -0.01 (sd 0.02; rej 0.05) | -0.01 (sd 0.02; rej 0.05) | -0.01 (sd 0.02; rej 0.05) | -0.01 (sd 0.02; rej 0.04) |

### Headline numbers, primary model (joint), pooled over 6 cases

| quantity | (a) isotropic | (b) axis only |
|---|---|---|
| V_eucl: bias / gain / power at alpha_true=-0.1, +0.1, +/-0.2 / null FP | 0.00 / 1.00 / 0.89, 0.88, 1.00 / 0.03 | blind: gain 0.01, baseline -0.046, FP 0.29 (cannot see axis-only change) |
| V_resid: bias / gain / power (-0.1, +0.1, +/-0.2) / null FP | within 0.034 (attenuates at -0.3: -0.27) / 0.93 / 0.88, 0.87, 1.00 / 0.03 | blind: gain 0.01, FP 0.28 |
| in-sample PC1: bias / gain / power at -0.1, -0.2 / null FP | -0.10 / 1.00 / 0.31, 0.49 / 0.09 (Llama-I late: 0.25) | -0.065 at 0, gain 0.69 / 0.13, 0.29 / 0.03 |
| cross-fit PC1 centred: bias / gain / power at -0.1, -0.2 | -0.085 at 0, gain 1.12 / 0.39, 0.72 | -0.076 at 0, gain 0.54 / 0.16, 0.34 |
| cross-fit ln-probe centred: bias / gain / power at -0.1, -0.2, +0.2 | -0.02 at 0, gain 0.78 / 0.07, 0.24, 0.15 | +0.02 at 0, gain 0.71 / 0.01, 0.09, 0.26 |
| cross-fit PC1 / ln-probe, r2 convention: gain | 0.40 / 0.71 | 0.26 / 0.67 |

Power to detect |alpha| = 0.1 / 0.2 with 5 carriers, one band, jackknife CI (primary model, pooled): full-vector V_eucl and V_resid, isotropic change: 0.88 / 1.00. Projection-based estimators (any variant): 0.00-0.39 at 0.1 and 0.02-0.72 at 0.2, depending on estimator and injection type; cross-fit ln-probe (the axis the claim rests on): 0.07 / 0.24 for a negative change, 0.03 / 0.15 for a positive change, and 0.01 / 0.09 under axis-only injection. In the sensitivity model (independent noise) the same estimators reach 0.33-0.46 at 0.1 and 0.81-0.94 at 0.2 for the in-sample, cent PC1 and cent ln-probe estimators under isotropic injection but 0.17-0.29 / 0.49-0.63 under axis-only injection; so the weakest-power statements depend on how much real anisotropy is assumed, and the data cannot tell.

### Published procedure at alpha_true = 0 (late band, mean over the 3 late cases, 16 dependent layers, per-layer in-sample slopes)

| measure | noise model | all 16 layers negative | all 16 same sign | t across layers p<0.05 | p<0.001 | p<1e-6 |
|---|---|---|---|---|---|---|
| V_proj, (a) iso | joint | 0.84 | 0.84 | 0.96 | 0.91 | 0.77 |
| V_proj, (a) iso | split | 0.12 | 0.37 | 0.78 | 0.59 | 0.30 |
| V_proj, (b) axis | joint | 0.53 | 0.56 | 0.88 | 0.76 | 0.52 |
| V_eucl, (a) iso | joint | 0.43 | 0.89 | 0.96 | 0.93 | 0.86 |
| V_eucl, (a) iso | split | 0.18 | 0.68 | 0.90 | 0.80 | 0.63 |
| V_resid, (a) iso | joint | 0.43 | 0.88 | 0.96 | 0.93 | 0.87 |

Under a true alpha of exactly 0 for V_eucl, "all 16 layers share a sign" occurs in 68-89% of datasets and the across-layer t-test returns p < 0.001 in 80-93% and p < 1e-6 in 63-87% of them. The 16 layers are one noise realisation seen 16 times, so p values from them (published 1.9e-16) and the binomial 1e-14 (which also treats 48 model-layer cells as independent) have no calibration: they say the slope is not exactly zero in this sample, which is true of any finite sample, and nothing about the population exponent. Nothing here should be quoted as p < 0.001.

### Real data with an honest interval (delete-one-carrier jackknife 95% CI, band-mean alpha)

| case | insample_PC1 | cf_PC1_r2 | cf_ln_r2 | cf_PC1_cent | cf_ln_cent | V_eucl | V_resid |
|---|---|---|---|---|---|---|---|
| llama_instruct_early | -0.05 [-0.22,+0.13] | -0.02 [-0.47,+0.43] | -0.02 [-0.39,+0.35] | -0.07 [-0.44,+0.31] | +0.02 [-0.32,+0.36] | -0.04 [-0.08,-0.01] | -0.01 [-0.06,+0.04] |
| llama_instruct_late | -0.19 [-0.32,-0.06] | -0.03 [-0.36,+0.29] | -0.14 [-0.24,-0.03] | -0.12 [-0.27,+0.04] | -0.18 [-0.38,+0.03] | -0.05 [-0.09,-0.01] | -0.01 [-0.05,+0.04] |
| llama_base_early | -0.13 [-0.29,+0.03] | -0.07 [-0.27,+0.13] | -0.09 [-0.43,+0.24] | -0.12 [-0.42,+0.17] | -0.06 [-0.32,+0.20] | -0.05 [-0.08,-0.01] | -0.01 [-0.05,+0.03] |
| llama_base_late | -0.08 [-0.43,+0.26] | +0.04 [-0.08,+0.17] | +0.01 [-0.23,+0.24] | -0.08 [-0.47,+0.31] | -0.11 [-0.38,+0.16] | -0.03 [-0.07,+0.01] | -0.00 [-0.04,+0.03] |
| mistral_instruct_early | -0.22 [-0.50,+0.06] | -0.00 [-0.38,+0.38] | -0.14 [-0.64,+0.36] | -0.15 [-0.35,+0.05] | -0.06 [-0.36,+0.24] | -0.07 [-0.13,-0.00] | -0.02 [-0.07,+0.02] |
| mistral_instruct_late | -0.21 [-0.68,+0.26] | -0.10 [-0.28,+0.08] | -0.10 [-0.37,+0.16] | -0.12 [-0.39,+0.14] | -0.11 [-0.45,+0.23] | -0.04 [-0.09,+0.01] | -0.01 [-0.04,+0.03] |


Only 2 of the 30 projection-based entries (5 estimators x 6 cases) have a CI excluding 0: in-sample PC1 for Llama-I late [-0.32,-0.06] and r2 ln-probe for Llama-I late [-0.24,-0.03]; the centred ln-probe for the same case is -0.18 [-0.38,+0.03]. V_eucl excludes 0 (slightly negative, -0.03 to -0.07) in 4 of 6 cases; V_resid includes 0 in all 6 (-0.00 to -0.02).

## 4. Framing issue

If the code is log-compressive and the noise in representation space is constant (alpha = 0 on the geometry's own scale), then in number units the SD is proportional to n, i.e. constant coefficient of variation, which is the scalar property. The preprint took alpha = 1 (SD proportional to n in representation space) as the scalar prediction, which is the wrong reference when the geometry is already log-compressed (the preprint itself reports log-compressive geometry). The scalar-consistent value on these data is alpha near 0, not 1. Consequences:
- "Opposite of scalar variability" (alpha < 0) is not what the full-dimensional data show: V_eucl is -0.03 to -0.07 and V_resid -0.00 to -0.02, i.e. close to constant representational noise, which under a log code is the scalar signature. A -0.05 is below the |0.1| level at which V_eucl has power 0.88, so it is a small, marginal effect, and the sentence-corrected measure shows no trend.
- The strong negative value (-0.19) is carried by the PC1-projected measure, which is confounded with anisotropy: at exactly flat total dispersion it already yields about -0.10 on average and -0.14 to -0.17 for Llama-I late and Mistral late. Subtracting the flat-dispersion baseline leaves about -0.05 for Llama-I late, the same size as V_eucl (no separate interval was computed for the baseline-subtracted value).
- "No robust trend" is only partly supported. The data do rule out |alpha| >= 0.2 in full-vector dispersion (power 1.0) and probably |alpha| >= 0.1 (0.88); they do not resolve |alpha| = 0.1-0.2 along the magnitude axis (cross-fit ln-probe power 0.07-0.24). So: "not resolvable on these data" for axis-specific dispersion; "no evidence of a trend larger than about 0.1" for full-vector dispersion.

## 5. Why projected alpha is not alpha

(i) The PC1/ln-probe axis is fitted on the same carriers it projects (in-sample) or on 4 of 5 (cross-fit): the former has anisotropy bias of -0.10 at flat dispersion; the latter has large SE (jackknife about 0.09) and, under the r2 convention, attenuation to 30-50% gain by fold-specific offsets. (ii) Axis-only changes are invisible to V_eucl/V_resid (gain 0.01) and only partly visible to the projected estimators (gain 0.5-0.7 in-sample/centred PC1, 0.7 ln-probe), so the three measures answer different questions. (iii) Per-layer values are strongly dependent, so only band-level intervals from carrier resampling carry information.

## 6. Bottom line

1. The published numbers reproduce exactly (V_proj -0.189, V_eucl -0.046, V_resid -0.009 for Llama-I), and so do all 18 ALPHA_CHECK cross-fit numbers; the r2 cross-fit shrinks slopes partly through an uncentred, sign-unaligned projection (centred cross-fit PC1 late -0.08 to -0.12).
2. With 5 carriers the full-vector dispersion exponent is resolvable to about 0.1 (power 0.88 at |0.1|, 1.00 at |0.2|, null FP 0.03), the projected axis exponent is not (power at most 0.39 at 0.1 and at most 0.72 at 0.2; cross-fit ln-probe 0.07 and 0.24): the axis-specific "no trend" is "not resolvable", not "no trend".
3. Flat total dispersion already gives about -0.10 on the PC1-projected exponent (-0.14 for Llama-I late), so -0.19 is largely anisotropy plus noise; the "opposite of scalar variability" claim is not supported, and alpha = 1 was the wrong scalar reference for a log-compressive code (alpha near 0 is scalar-consistent).
4. Published p = 1.9e-16 and binomial 1e-14 come from 16 (48) dependent points; at alpha_true = 0 the same procedure returns p < 1e-6 in 63-87% of simulated datasets, so they must not be quoted.
5. Reportable in v2: preprint reported alpha(V_eucl) = -0.03 to -0.07 and alpha(V_resid) about 0, with carrier-jackknife intervals above; the axis-projected -0.19 is not robust (in-sample only, anisotropy-confounded), and the data cannot distinguish alpha in [-0.2, +0.1] on the magnitude axis.
