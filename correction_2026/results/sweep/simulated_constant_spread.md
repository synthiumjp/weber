# WF arm under three probe targets, with the registered r2 floor (v0.4)

Held-out r2 of the axis mean: trained cells 0.957-0.995 (12 values); random-init cells 0.0002-0.0059 (24 values). Floor 0.9.

| cell | target | WF slope (primary LL0.30, n>=10) | SE = max(jack, boot) | ln-sigma slope (dispersion term) | ln-g slope (gain term) | held-out r2 (band mean) | >= 0.90: reported? |
|---|---|---|---|---|---|---|---|
| llama_R2_early | ln | -0.009 | 0.032 | -0.013 | -0.004 | 0.990 | yes |
| llama_R2_early | sqrt | -0.517 | 0.027 | -0.026 | +0.490 | 0.986 | yes |
| llama_R2_early | lin | -0.852 | 0.042 | +0.002 | +0.854 | 0.977 | yes |
| llama_R2_late | ln | -0.074 | 0.042 | -0.073 | +0.002 | 0.995 | yes |
| llama_R2_late | sqrt | -0.605 | 0.040 | -0.100 | +0.505 | 0.995 | yes |
| llama_R2_late | lin | -1.015 | 0.043 | -0.124 | +0.891 | 0.990 | yes |
| olmo_R2_early | ln | +0.040 | 0.044 | +0.045 | +0.005 | 0.976 | yes |
| olmo_R2_early | sqrt | -0.517 | 0.039 | -0.008 | +0.509 | 0.969 | yes |
| olmo_R2_early | lin | -0.726 | 0.057 | -0.003 | +0.723 | 0.957 | yes |
| olmo_R2_late | ln | +0.017 | 0.030 | +0.016 | -0.001 | 0.995 | yes |
| olmo_R2_late | sqrt | -0.462 | 0.037 | +0.040 | +0.502 | 0.994 | yes |
| olmo_R2_late | lin | -0.742 | 0.043 | +0.070 | +0.812 | 0.989 | yes |
| ri_s0_R2_early | ln | (not reported) | 0.149 | -0.005 | -0.186 | 0.002 | NO (no axis) |
| ri_s0_R2_early | sqrt | (not reported) | 0.107 | +0.001 | -0.173 | 0.003 | NO (no axis) |
| ri_s0_R2_early | lin | (not reported) | 0.093 | +0.002 | -0.112 | 0.004 | NO (no axis) |
| ri_s0_R2_late | ln | (not reported) | nan | -0.004 | +nan | 0.003 | NO (no axis) |
| ri_s0_R2_late | sqrt | (not reported) | nan | -0.002 | -0.482 | 0.001 | NO (no axis) |
| ri_s0_R2_late | lin | (not reported) | nan | -0.004 | -0.466 | 0.000 | NO (no axis) |
| ri_s1_R2_early | ln | (not reported) | 0.116 | -0.003 | -0.171 | 0.006 | NO (no axis) |
| ri_s1_R2_early | sqrt | (not reported) | 0.091 | -0.003 | -0.099 | 0.004 | NO (no axis) |
| ri_s1_R2_early | lin | (not reported) | 0.109 | -0.002 | -0.041 | 0.003 | NO (no axis) |
| ri_s2_R2_early | ln | (not reported) | nan | -0.002 | +nan | 0.001 | NO (no axis) |
| ri_s2_R2_early | sqrt | (not reported) | nan | -0.005 | +nan | 0.001 | NO (no axis) |
| ri_s2_R2_early | lin | (not reported) | nan | -0.005 | +nan | 0.001 | NO (no axis) |

## Decoder-free homoscedasticity slope

| cell | slope of ln(total across-carrier residual SD) on ln n (decoder-free, stored 100-dim space) |
|---|---|
| llama_R2_early | +0.0027 |
| llama_R2_late | +0.0025 |
| olmo_R2_early | +0.0023 |
| olmo_R2_late | +0.0039 |
| ri_s0_R2_early | -0.0011 |
| ri_s0_R2_late | -0.0025 |
| ri_s1_R2_early | +0.0005 |
| ri_s2_R2_early | -0.0017 |

## Synthetic constant-noise control

| synthetic code (constant isotropic noise) | target | slope | held-out r2 | reported at floor 0.90 |
|---|---|---|---|---|
| A_log1d | ln | -0.004 | 0.965 | yes |
| A_log1d | sqrt | -0.009 | 0.855 | no |
| A_log1d | lin | -0.013 | 0.706 | no |
| B_lin1d | ln | -0.711 | 0.702 | no |
| B_lin1d | sqrt | -0.775 | 0.920 | yes |
| B_lin1d | lin | -0.804 | 0.965 | yes |
| C_rich | ln | -0.025 | 0.982 | yes |
| C_rich | sqrt | -0.501 | 0.993 | yes |
| C_rich | lin | -0.892 | 0.994 | yes |
