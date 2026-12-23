
### (a) isotropic injection: pooled over the 6 cases (3 models x early/late), 500 resamples per cell

Recovered alpha (mean over cases of the mean over resamples) / bias vs alpha_true / SD over resamples / jackknife-CI rejection rate of 0 (95%, t4)

| estimator | alpha_true | mean | bias | SD | P(CI excludes 0) |
|---|---|---|---|---|---|
| insample_PC1 | -0.3 | +nan | +nan | nan | 0.39 |
| insample_PC1 | -0.2 | +nan | +nan | nan | 0.21 |
| insample_PC1 | -0.1 | +nan | +nan | nan | 0.12 |
| insample_PC1 | +0.0 | +nan | +nan | nan | 0.03 |
| insample_PC1 | +0.1 | +nan | +nan | nan | 0.02 |
| insample_PC1 | +0.2 | +nan | +nan | nan | 0.06 |
| cf_PC1_r2 | -0.3 | +nan | +nan | nan | 0.03 |
| cf_PC1_r2 | -0.2 | +nan | +nan | nan | 0.02 |
| cf_PC1_r2 | -0.1 | +nan | +nan | nan | 0.02 |
| cf_PC1_r2 | +0.0 | +nan | +nan | nan | 0.03 |
| cf_PC1_r2 | +0.1 | +nan | +nan | nan | 0.02 |
| cf_PC1_r2 | +0.2 | +nan | +nan | nan | 0.04 |
| cf_ln_r2 | -0.3 | +nan | +nan | nan | 0.10 |
| cf_ln_r2 | -0.2 | +nan | +nan | nan | 0.07 |
| cf_ln_r2 | -0.1 | +nan | +nan | nan | 0.02 |
| cf_ln_r2 | +0.0 | +nan | +nan | nan | 0.02 |
| cf_ln_r2 | +0.1 | +nan | +nan | nan | 0.02 |
| cf_ln_r2 | +0.2 | +nan | +nan | nan | 0.07 |
| cf_PC1_cent | -0.3 | +nan | +nan | nan | 0.38 |
| cf_PC1_cent | -0.2 | +nan | +nan | nan | 0.28 |
| cf_PC1_cent | -0.1 | +nan | +nan | nan | 0.08 |
| cf_PC1_cent | +0.0 | +nan | +nan | nan | 0.01 |
| cf_PC1_cent | +0.1 | +nan | +nan | nan | 0.03 |
| cf_PC1_cent | +0.2 | +nan | +nan | nan | 0.08 |
| cf_ln_cent | -0.3 | +nan | +nan | nan | 0.50 |
| cf_ln_cent | -0.2 | +nan | +nan | nan | 0.30 |
| cf_ln_cent | -0.1 | +nan | +nan | nan | 0.10 |
| cf_ln_cent | +0.0 | +nan | +nan | nan | 0.03 |
| cf_ln_cent | +0.1 | +nan | +nan | nan | 0.04 |
| cf_ln_cent | +0.2 | +nan | +nan | nan | 0.22 |
| V_eucl | -0.3 | +nan | +nan | nan | 0.97 |
| V_eucl | -0.2 | +nan | +nan | nan | 0.97 |
| V_eucl | -0.1 | +nan | +nan | nan | 0.95 |
| V_eucl | +0.0 | +nan | +nan | nan | 0.16 |
| V_eucl | +0.1 | +nan | +nan | nan | 0.96 |
| V_eucl | +0.2 | +nan | +nan | nan | 0.96 |
| V_resid | -0.3 | +nan | +nan | nan | 0.97 |
| V_resid | -0.2 | +nan | +nan | nan | 0.96 |
| V_resid | -0.1 | +nan | +nan | nan | 0.57 |
| V_resid | +0.0 | +nan | +nan | nan | 0.24 |
| V_resid | +0.1 | +nan | +nan | nan | 0.97 |
| V_resid | +0.2 | +nan | +nan | nan | 0.96 |

Gain = recovered(alpha_true=+0.2) - recovered(alpha_true=-0.2), divided by 0.4 (1 = estimator tracks the injected exponent):

| estimator | gain | baseline at alpha_true=0 (pooled mean) |
|---|---|---|
| insample_PC1 | nan | +nan |
| cf_PC1_r2 | nan | +nan |
| cf_ln_r2 | nan | +nan |
| cf_PC1_cent | nan | +nan |
| cf_ln_cent | nan | +nan |
| V_eucl | nan | +nan |
| V_resid | nan | +nan |

Power to detect (CI excludes 0 on the correct side), pooled over cases; and for the single case llama_instruct_late (the published -0.19 case):

| estimator | pooled a=-0.1 | pooled a=-0.2 | pooled a=+0.1 | pooled a=+0.2 | LI-late a=-0.1 | LI-late a=-0.2 | null FP pooled | null FP LI-late |
|---|---|---|---|---|---|---|---|---|
| insample_PC1 | 0.12 | 0.21 | 0.01 | 0.06 | 0.33 | 0.51 | 0.03 | 0.05 |
| cf_PC1_r2 | 0.02 | 0.02 | 0.01 | 0.04 | 0.00 | 0.00 | 0.03 | 0.00 |
| cf_ln_r2 | 0.02 | 0.07 | 0.02 | 0.07 | 0.00 | 0.01 | 0.02 | 0.04 |
| cf_PC1_cent | 0.08 | 0.28 | 0.02 | 0.08 | 0.13 | 0.34 | 0.01 | 0.00 |
| cf_ln_cent | 0.10 | 0.30 | 0.04 | 0.22 | 0.20 | 0.42 | 0.03 | 0.11 |
| V_eucl | 0.95 | 0.97 | 0.96 | 0.96 | 0.97 | 0.96 | 0.16 | 0.11 |
| V_resid | 0.57 | 0.96 | 0.97 | 0.96 | 0.47 | 0.96 | 0.24 | 0.31 |

Published procedure under injection (late band, 16 dependent layers; in-sample estimators; mean over the 3 late cases), P(event):

| measure | alpha_true | all 16 layers negative | all 16 same sign | t-test across layers p<0.05 | p<0.001 | p<1e-6 |
|---|---|---|---|---|---|---|
| V_proj | -0.3 | 0.963 | 0.963 | 0.996 | 0.990 | 0.966 |
| V_proj | -0.2 | 0.947 | 0.947 | 0.982 | 0.965 | 0.939 |
| V_proj | -0.1 | 0.897 | 0.897 | 0.965 | 0.931 | 0.873 |
| V_proj | +0.0 | 0.759 | 0.786 | 0.921 | 0.885 | 0.668 |
| V_proj | +0.1 | 0.083 | 0.213 | 0.893 | 0.682 | 0.199 |
| V_proj | +0.2 | 0.000 | 0.431 | 0.718 | 0.594 | 0.359 |
| V_eucl | -0.3 | 0.999 | 0.999 | 0.999 | 0.999 | 0.999 |
| V_eucl | -0.2 | 0.996 | 0.996 | 0.996 | 0.996 | 0.996 |
| V_eucl | -0.1 | 0.999 | 0.999 | 0.999 | 0.999 | 0.999 |
| V_eucl | +0.0 | 0.325 | 0.687 | 0.903 | 0.843 | 0.610 |
| V_eucl | +0.1 | 0.000 | 0.999 | 0.999 | 0.999 | 0.999 |
| V_eucl | +0.2 | 0.000 | 0.998 | 0.998 | 0.998 | 0.998 |
| V_resid | -0.3 | 0.999 | 0.999 | 0.999 | 0.999 | 0.999 |
| V_resid | -0.2 | 0.996 | 0.996 | 0.996 | 0.996 | 0.996 |
| V_resid | -0.1 | 0.977 | 0.977 | 0.995 | 0.983 | 0.961 |
| V_resid | +0.0 | 0.027 | 0.650 | 0.895 | 0.827 | 0.611 |
| V_resid | +0.1 | 0.000 | 0.999 | 0.999 | 0.999 | 0.999 |
| V_resid | +0.2 | 0.000 | 0.998 | 0.998 | 0.998 | 0.998 |

### (b) injection along the true ln-probe axis only: pooled over the 6 cases (3 models x early/late), 500 resamples per cell

Recovered alpha (mean over cases of the mean over resamples) / bias vs alpha_true / SD over resamples / jackknife-CI rejection rate of 0 (95%, t4)

| estimator | alpha_true | mean | bias | SD | P(CI excludes 0) |
|---|---|---|---|---|---|
| insample_PC1 | -0.3 | +nan | +nan | nan | 0.18 |
| insample_PC1 | -0.2 | +nan | +nan | nan | 0.11 |
| insample_PC1 | -0.1 | -0.143 | -0.043 | 0.088 | 0.04 |
| insample_PC1 | +0.0 | +nan | +nan | nan | 0.02 |
| insample_PC1 | +0.1 | +nan | +nan | nan | 0.01 |
| insample_PC1 | +0.2 | +nan | +nan | nan | 0.03 |
| cf_PC1_r2 | -0.3 | +nan | +nan | nan | 0.05 |
| cf_PC1_r2 | -0.2 | +nan | +nan | nan | 0.04 |
| cf_PC1_r2 | -0.1 | -0.040 | +0.060 | 0.093 | 0.02 |
| cf_PC1_r2 | +0.0 | +nan | +nan | nan | 0.01 |
| cf_PC1_r2 | +0.1 | +nan | +nan | nan | 0.03 |
| cf_PC1_r2 | +0.2 | +nan | +nan | nan | 0.05 |
| cf_ln_r2 | -0.3 | +nan | +nan | nan | 0.13 |
| cf_ln_r2 | -0.2 | +nan | +nan | nan | 0.05 |
| cf_ln_r2 | -0.1 | -0.074 | +0.026 | 0.101 | 0.02 |
| cf_ln_r2 | +0.0 | +nan | +nan | nan | 0.02 |
| cf_ln_r2 | +0.1 | +nan | +nan | nan | 0.07 |
| cf_ln_r2 | +0.2 | +nan | +nan | nan | 0.14 |
| cf_PC1_cent | -0.3 | +nan | +nan | nan | 0.06 |
| cf_PC1_cent | -0.2 | +nan | +nan | nan | 0.04 |
| cf_PC1_cent | -0.1 | -0.116 | -0.016 | 0.123 | 0.02 |
| cf_PC1_cent | +0.0 | +nan | +nan | nan | 0.02 |
| cf_PC1_cent | +0.1 | +nan | +nan | nan | 0.02 |
| cf_PC1_cent | +0.2 | +nan | +nan | nan | 0.03 |
| cf_ln_cent | -0.3 | +nan | +nan | nan | 0.13 |
| cf_ln_cent | -0.2 | +nan | +nan | nan | 0.06 |
| cf_ln_cent | -0.1 | -0.075 | +0.025 | 0.100 | 0.02 |
| cf_ln_cent | +0.0 | +nan | +nan | nan | 0.01 |
| cf_ln_cent | +0.1 | +nan | +nan | nan | 0.06 |
| cf_ln_cent | +0.2 | +nan | +nan | nan | 0.22 |
| V_eucl | -0.3 | -inf | -inf | nan | 0.67 |
| V_eucl | -0.2 | -inf | -inf | nan | 0.65 |
| V_eucl | -0.1 | -0.046 | +0.054 | 0.013 | 0.63 |
| V_eucl | +0.0 | +nan | +nan | nan | 0.62 |
| V_eucl | +0.1 | +nan | +nan | nan | 0.63 |
| V_eucl | +0.2 | -inf | -inf | nan | 0.61 |
| V_resid | -0.3 | -inf | -inf | nan | 0.18 |
| V_resid | -0.2 | -inf | -inf | nan | 0.17 |
| V_resid | -0.1 | -0.011 | +0.089 | 0.012 | 0.16 |
| V_resid | +0.0 | +nan | +nan | nan | 0.17 |
| V_resid | +0.1 | -inf | -inf | nan | 0.17 |
| V_resid | +0.2 | -inf | -inf | nan | 0.17 |

Gain = recovered(alpha_true=+0.2) - recovered(alpha_true=-0.2), divided by 0.4 (1 = estimator tracks the injected exponent):

| estimator | gain | baseline at alpha_true=0 (pooled mean) |
|---|---|---|
| insample_PC1 | nan | +nan |
| cf_PC1_r2 | nan | +nan |
| cf_ln_r2 | nan | +nan |
| cf_PC1_cent | nan | +nan |
| cf_ln_cent | nan | +nan |
| V_eucl | nan | +nan |
| V_resid | nan | +nan |

Power to detect (CI excludes 0 on the correct side), pooled over cases; and for the single case llama_instruct_late (the published -0.19 case):

| estimator | pooled a=-0.1 | pooled a=-0.2 | pooled a=+0.1 | pooled a=+0.2 | LI-late a=-0.1 | LI-late a=-0.2 | null FP pooled | null FP LI-late |
|---|---|---|---|---|---|---|---|---|
| insample_PC1 | 0.04 | 0.11 | 0.00 | 0.03 | 0.07 | 0.13 | 0.02 | 0.04 |
| cf_PC1_r2 | 0.02 | 0.03 | 0.02 | 0.05 | 0.00 | 0.01 | 0.01 | 0.00 |
| cf_ln_r2 | 0.01 | 0.05 | 0.07 | 0.14 | 0.00 | 0.05 | 0.02 | 0.00 |
| cf_PC1_cent | 0.02 | 0.04 | 0.01 | 0.03 | 0.00 | 0.01 | 0.02 | 0.00 |
| cf_ln_cent | 0.01 | 0.06 | 0.06 | 0.22 | 0.01 | 0.04 | 0.01 | 0.00 |
| V_eucl | 0.63 | 0.65 | 0.00 | 0.00 | 0.64 | 0.65 | 0.62 | 0.58 |
| V_resid | 0.14 | 0.14 | 0.03 | 0.03 | 0.09 | 0.07 | 0.17 | 0.12 |

Published procedure under injection (late band, 16 dependent layers; in-sample estimators; mean over the 3 late cases), P(event):

| measure | alpha_true | all 16 layers negative | all 16 same sign | t-test across layers p<0.05 | p<0.001 | p<1e-6 |
|---|---|---|---|---|---|---|
| V_proj | -0.3 | 0.947 | 0.947 | 0.979 | 0.975 | 0.905 |
| V_proj | -0.2 | 0.804 | 0.804 | 0.943 | 0.917 | 0.756 |
| V_proj | -0.1 | 0.718 | 0.723 | 0.863 | 0.779 | 0.693 |
| V_proj | +0.0 | 0.462 | 0.520 | 0.864 | 0.747 | 0.490 |
| V_proj | +0.1 | 0.000 | 0.163 | 0.769 | 0.510 | 0.237 |
| V_proj | +0.2 | 0.000 | 0.441 | 0.763 | 0.593 | 0.357 |
| V_eucl | -0.3 | 0.987 | 0.987 | 0.999 | 0.993 | 0.981 |
| V_eucl | -0.2 | 0.981 | 0.981 | 0.998 | 0.996 | 0.979 |
| V_eucl | -0.1 | 0.978 | 0.978 | 0.996 | 0.992 | 0.972 |
| V_eucl | +0.0 | 0.973 | 0.973 | 0.996 | 0.994 | 0.974 |
| V_eucl | +0.1 | 0.965 | 0.965 | 0.992 | 0.984 | 0.959 |
| V_eucl | +0.2 | 0.958 | 0.958 | 0.986 | 0.980 | 0.951 |
| V_resid | -0.3 | 0.571 | 0.637 | 0.849 | 0.755 | 0.535 |
| V_resid | -0.2 | 0.521 | 0.597 | 0.842 | 0.711 | 0.508 |
| V_resid | -0.1 | 0.505 | 0.578 | 0.821 | 0.698 | 0.505 |
| V_resid | +0.0 | 0.437 | 0.506 | 0.824 | 0.637 | 0.420 |
| V_resid | +0.1 | 0.402 | 0.490 | 0.831 | 0.652 | 0.402 |
| V_resid | +0.2 | 0.377 | 0.456 | 0.807 | 0.614 | 0.344 |

### Per-case recovered mean (iso, in-sample PC1 / cf ln-probe centred) at each alpha_true

| case | -0.3 | -0.2 | -0.1 | +0.0 | +0.1 | +0.2 |
|---|---|---|---|---|---|---|
| llama_base_early | +nan / +nan | +nan / +nan | +nan / +nan | +nan / +nan | +nan / +nan | +nan / +nan |
| llama_base_late | +nan / +nan | +nan / +nan | +nan / +nan | +nan / +nan | +nan / +nan | +0.14 / +0.24 |
| llama_instruct_early | +nan / +nan | +nan / +nan | -0.11 / -0.10 | -0.01 / +0.06 | +nan / +nan | +nan / +nan |
| llama_instruct_late | -0.46 / -0.32 | +nan / +nan | -0.25 / -0.22 | -0.16 / -0.14 | -0.05 / +0.03 | +nan / +nan |
| mistral_instruct_early | +nan / +nan | +nan / +nan | +nan / +nan | +nan / +nan | -0.06 / +0.08 | +nan / +nan |
| mistral_instruct_late | -0.46 / -0.31 | +nan / +nan | +nan / +nan | +nan / +nan | +nan / +nan | +nan / +nan |

### Deterministic baselines (no resampling; real residual structure rescaled to flat dispersion, then alpha_true=0)

| case | mode | insample_PC1 | cf_PC1_r2 | cf_ln_r2 | cf_PC1_cent | cf_ln_cent | V_eucl | V_resid |
|---|---|---|---|---|---|---|---|---|
| llama_base_early | iso | -0.081 | -0.056 | -0.060 | -0.075 | -0.019 | +0.000 | +0.022 |
| llama_base_early | axis | -0.048 | -0.031 | -0.003 | -0.078 | +0.029 | -0.046 | -0.009 |
| llama_base_late | iso | -0.054 | +0.049 | +0.032 | -0.063 | -0.074 | +0.000 | +0.013 |
| llama_base_late | axis | -0.011 | +0.094 | +0.104 | -0.010 | +0.017 | -0.030 | -0.004 |
| llama_instruct_early | iso | -0.001 | +0.001 | +0.022 | -0.012 | +0.072 | +0.000 | +0.020 |
| llama_instruct_early | axis | -0.038 | -0.011 | -0.002 | -0.065 | +0.026 | -0.045 | -0.010 |
| llama_instruct_late | iso | -0.143 | -0.029 | -0.110 | -0.096 | -0.141 | +0.000 | +0.017 |
| llama_instruct_late | axis | -0.070 | +0.026 | +0.047 | -0.034 | +0.058 | -0.044 | -0.008 |
| mistral_instruct_early | iso | -0.155 | -0.008 | -0.070 | -0.094 | +0.001 | -0.000 | +0.021 |
| mistral_instruct_early | axis | -0.140 | +0.049 | -0.053 | -0.088 | +0.031 | -0.068 | -0.022 |
| mistral_instruct_late | iso | -0.168 | -0.085 | -0.077 | -0.109 | -0.090 | +0.000 | +0.017 |
| mistral_instruct_late | axis | -0.081 | +0.050 | +0.131 | +0.012 | +0.131 | -0.039 | -0.006 |