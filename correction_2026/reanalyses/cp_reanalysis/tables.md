## A. Replication (cosine RDM on rsa_centroids; primary-layer mean of rho_cp - rho_cont)

| cond | model | stored form | stored CP adv | recomputed | max abs diff | mean rho log | mean rho CP |
|---|---|---|---|---|---|---|---|
| decade_10 | gemma2 | per-layer rho | +0.0631 | +0.0631 | 0.0e+00 | 0.775 | 0.838 |
| decade_10 | llama3-base | per-layer rho | +0.0322 | +0.0322 | 0.0e+00 | 0.887 | 0.919 |
| decade_10 | llama3-inst | per-layer rho | +0.0230 | +0.0230 | 0.0e+00 | 0.872 | 0.895 |
| decade_10 | mistral | per-layer rho | +0.0598 | +0.0598 | 0.0e+00 | 0.847 | 0.907 |
| decade_10 | phi35 | per-layer rho | +0.0867 | +0.0867 | 0.0e+00 | 0.494 | 0.581 |
| decade_10 | qwen25 | per-layer rho | +0.0350 | +0.0350 | 0.0e+00 | 0.766 | 0.801 |
| control_15 | gemma2 | per-layer rho | -0.0450 | -0.0450 | 0.0e+00 | 0.874 | 0.829 |
| control_15 | llama3-base | per-layer rho | -0.0328 | -0.0328 | 0.0e+00 | 0.883 | 0.851 |
| control_15 | llama3-inst | per-layer rho | -0.0322 | -0.0322 | 0.0e+00 | 0.880 | 0.847 |
| control_15 | mistral | per-layer rho | -0.0681 | -0.0681 | 0.0e+00 | 0.889 | 0.820 |
| control_15 | phi35 | per-layer rho | -0.0490 | -0.0490 | 0.0e+00 | 0.082 | 0.033 |
| control_15 | qwen25 | per-layer rho | -0.0395 | -0.0395 | 0.0e+00 | 0.873 | 0.833 |
| decade_100 | gemma2 | summary (4 dp) | +0.2791 | +0.2791 | 0.0e+00 | 0.063 | 0.342 |
| decade_100 | llama3-base | summary (4 dp) | +0.3053 | +0.3053 | 0.0e+00 | 0.229 | 0.535 |
| decade_100 | llama3-inst | summary (4 dp) | +0.3188 | +0.3188 | 0.0e+00 | 0.293 | 0.612 |
| decade_100 | mistral | summary (4 dp) | +0.2675 | +0.2675 | 0.0e+00 | -0.026 | 0.241 |
| decade_100 | phi35 | summary (4 dp) | +0.4755 | +0.4755 | 0.0e+00 | 0.164 | 0.639 |
| decade_100 | qwen25 | summary (4 dp) | +0.1622 | +0.1622 | 0.0e+00 | 0.100 | 0.262 |
| control_150 | gemma2 | summary (4 dp) | +0.0155 | +0.0155 | 0.0e+00 | -0.149 | -0.133 |
| control_150 | llama3-base | summary (4 dp) | +0.0164 | +0.0164 | 0.0e+00 | 0.427 | 0.443 |
| control_150 | llama3-inst | summary (4 dp) | +0.0172 | +0.0172 | 0.0e+00 | 0.464 | 0.481 |
| control_150 | mistral | summary (4 dp) | +0.0422 | +0.0422 | 0.0e+00 | -0.161 | -0.118 |
| control_150 | phi35 | summary (4 dp) | +0.0121 | +0.0121 | 0.0e+00 | -0.132 | -0.120 |
| control_150 | qwen25 | summary (4 dp) | +0.0115 | +0.0115 | 0.0e+00 | -0.158 | -0.146 |
| nonce_ordered | gemma2 | per-layer rho | +0.0044 | +0.0044 | 0.0e+00 | 0.432 | 0.436 |
| nonce_ordered | llama3-base | per-layer rho | +0.0040 | +0.0040 | 0.0e+00 | 0.425 | 0.429 |
| nonce_ordered | llama3-inst | per-layer rho | +0.0116 | +0.0116 | 0.0e+00 | 0.399 | 0.411 |
| nonce_ordered | mistral | per-layer rho | +0.0053 | +0.0053 | 0.0e+00 | 0.360 | 0.365 |
| nonce_ordered | phi35 | per-layer rho | +0.0071 | +0.0071 | 0.0e+00 | 0.960 | 0.967 |
| nonce_ordered | qwen25 | per-layer rho | +0.0169 | +0.0169 | 0.0e+00 | 0.416 | 0.433 |
| nonce_no_order | gemma2 | per-layer rho | +0.0037 | +0.0037 | 0.0e+00 | 0.032 | 0.036 |
| nonce_no_order | llama3-base | per-layer rho | -0.0080 | -0.0080 | 0.0e+00 | 0.081 | 0.073 |
| nonce_no_order | llama3-inst | per-layer rho | -0.0103 | -0.0103 | 0.0e+00 | 0.101 | 0.091 |
| nonce_no_order | mistral | per-layer rho | -0.0016 | -0.0016 | 0.0e+00 | 0.077 | 0.076 |
| nonce_no_order | phi35 | per-layer rho | -0.0233 | -0.0233 | 0.0e+00 | 0.102 | 0.079 |
| nonce_no_order | qwen25 | per-layer rho | -0.0096 | -0.0096 | 0.0e+00 | 0.264 | 0.254 |
| temp_hotcold | gemma2 | summary (4 dp) | -0.0273 | -0.0273 | 0.0e+00 | 0.609 | 0.582 |
| temp_hotcold | llama3-base | summary (4 dp) | -0.0692 | -0.0692 | 0.0e+00 | 0.663 | 0.594 |
| temp_hotcold | llama3-inst | summary (4 dp) | -0.0615 | -0.0615 | 0.0e+00 | 0.644 | 0.582 |
| temp_hotcold | mistral | summary (4 dp) | -0.0379 | -0.0379 | 0.0e+00 | 0.607 | 0.569 |
| temp_hotcold | phi35 | summary (4 dp) | -0.0388 | -0.0388 | 0.0e+00 | 0.251 | 0.212 |
| temp_hotcold | qwen25 | summary (4 dp) | -0.0088 | -0.0088 | 0.0e+00 | 0.527 | 0.519 |
| temp_control | gemma2 | summary (4 dp) | -0.0541 | -0.0541 | 0.0e+00 | 0.589 | 0.535 |
| temp_control | llama3-base | summary (4 dp) | -0.0654 | -0.0654 | 0.0e+00 | 0.685 | 0.619 |
| temp_control | llama3-inst | summary (4 dp) | -0.0622 | -0.0622 | 0.0e+00 | 0.708 | 0.646 |
| temp_control | mistral | summary (4 dp) | -0.0607 | -0.0607 | 0.0e+00 | 0.544 | 0.484 |
| temp_control | phi35 | summary (4 dp) | -0.0545 | -0.0545 | 0.0e+00 | 0.188 | 0.134 |
| temp_control | qwen25 | summary (4 dp) | -0.0629 | -0.0629 | 0.0e+00 | 0.489 | 0.426 |

Maximum absolute discrepancy over all 48 cells: 0.00e+00.

## C. Cross-validated distances: RSA on d2_cv RDMs and split-half reliability (primary-layer means)

| cond | model | cosine CP adv | d2cv CP adv | d2cv rho log | d2cv rho CP | layers CP>log | split-half (cos) | split-half (d2) |
|---|---|---|---|---|---|---|---|---|
| decade_10 | gemma2 | +0.063 | +0.025 | 0.727 | 0.751 | 19/23 | 0.95 | 0.95 |
| decade_10 | llama3-base | +0.032 | +0.023 | 0.862 | 0.884 | 17/17 | 0.98 | 0.98 |
| decade_10 | llama3-inst | +0.023 | +0.015 | 0.837 | 0.852 | 15/17 | 0.98 | 0.98 |
| decade_10 | mistral | +0.060 | +0.048 | 0.844 | 0.892 | 17/17 | 0.98 | 0.98 |
| decade_10 | phi35 | +0.087 | +0.080 | 0.467 | 0.546 | 17/17 | 0.97 | 0.97 |
| decade_10 | qwen25 | +0.035 | +0.021 | 0.748 | 0.769 | 15/15 | 0.96 | 0.97 |
| control_15 | gemma2 | -0.045 | -0.042 | 0.853 | 0.811 | 0/23 | 0.87 | 0.87 |
| control_15 | llama3-base | -0.033 | -0.030 | 0.893 | 0.864 | 3/17 | 0.93 | 0.93 |
| control_15 | llama3-inst | -0.032 | -0.029 | 0.871 | 0.841 | 2/17 | 0.94 | 0.95 |
| control_15 | mistral | -0.068 | -0.064 | 0.894 | 0.829 | 0/17 | 0.96 | 0.96 |
| control_15 | phi35 | -0.049 | -0.055 | 0.073 | 0.017 | 0/17 | 0.94 | 0.95 |
| control_15 | qwen25 | -0.039 | -0.041 | 0.842 | 0.802 | 0/15 | 0.96 | 0.96 |
| decade_100 | gemma2 | +0.279 | +0.175 | 0.050 | 0.225 | 23/23 | 0.93 | 0.92 |
| decade_100 | llama3-base | +0.305 | +0.185 | 0.400 | 0.585 | 17/17 | 0.89 | 0.85 |
| decade_100 | llama3-inst | +0.319 | +0.183 | 0.394 | 0.577 | 17/17 | 0.87 | 0.81 |
| decade_100 | mistral | +0.267 | +0.204 | 0.011 | 0.214 | 17/17 | 0.93 | 0.91 |
| decade_100 | phi35 | +0.475 | +0.458 | 0.190 | 0.647 | 17/17 | 0.99 | 0.99 |
| decade_100 | qwen25 | +0.162 | +0.087 | 0.117 | 0.204 | 15/15 | 0.96 | 0.95 |
| control_150 | gemma2 | +0.015 | +0.011 | -0.135 | -0.125 | 18/23 | 0.96 | 0.96 |
| control_150 | llama3-base | +0.016 | +0.015 | 0.415 | 0.431 | 14/17 | 0.82 | 0.83 |
| control_150 | llama3-inst | +0.017 | +0.012 | 0.464 | 0.475 | 14/17 | 0.91 | 0.91 |
| control_150 | mistral | +0.042 | +0.049 | -0.168 | -0.119 | 17/17 | 0.95 | 0.95 |
| control_150 | phi35 | +0.012 | +0.013 | -0.144 | -0.130 | 17/17 | 0.99 | 0.99 |
| control_150 | qwen25 | +0.011 | +0.005 | -0.164 | -0.159 | 14/15 | 0.97 | 0.97 |
| nonce_ordered | gemma2 | +0.004 | +0.011 | 0.416 | 0.427 | 23/23 | 1.00 | 1.00 |
| nonce_ordered | llama3-base | +0.004 | +0.009 | 0.372 | 0.381 | 17/17 | 1.00 | 1.00 |
| nonce_ordered | llama3-inst | +0.012 | +0.015 | 0.373 | 0.388 | 17/17 | 1.00 | 1.00 |
| nonce_ordered | mistral | +0.005 | +0.005 | 0.339 | 0.344 | 13/17 | 1.00 | 1.00 |
| nonce_ordered | phi35 | +0.007 | +0.007 | 0.960 | 0.967 | 17/17 | 1.00 | 1.00 |
| nonce_ordered | qwen25 | +0.017 | +0.014 | 0.395 | 0.409 | 15/15 | 1.00 | 1.00 |
| nonce_no_order | gemma2 | +0.004 | +0.006 | 0.055 | 0.061 | 21/23 | 0.95 | 0.96 |
| nonce_no_order | llama3-base | -0.008 | -0.006 | 0.064 | 0.059 | 2/17 | 0.95 | 0.93 |
| nonce_no_order | llama3-inst | -0.010 | -0.014 | 0.137 | 0.123 | 0/17 | 0.94 | 0.93 |
| nonce_no_order | mistral | -0.002 | -0.003 | 0.102 | 0.100 | 7/17 | 0.93 | 0.93 |
| nonce_no_order | phi35 | -0.023 | -0.020 | 0.066 | 0.047 | 0/17 | 0.94 | 0.94 |
| nonce_no_order | qwen25 | -0.010 | -0.009 | 0.301 | 0.292 | 0/15 | 0.92 | 0.88 |
| temp_hotcold | gemma2 | -0.027 | -0.079 | 0.670 | 0.591 | 1/23 | 0.97 | 0.97 |
| temp_hotcold | llama3-base | -0.069 | -0.081 | 0.699 | 0.618 | 0/17 | 0.98 | 0.98 |
| temp_hotcold | llama3-inst | -0.062 | -0.084 | 0.682 | 0.597 | 0/17 | 0.98 | 0.98 |
| temp_hotcold | mistral | -0.038 | -0.058 | 0.647 | 0.589 | 1/17 | 0.98 | 0.99 |
| temp_hotcold | phi35 | -0.039 | -0.039 | 0.236 | 0.197 | 0/17 | 0.97 | 0.97 |
| temp_hotcold | qwen25 | -0.009 | -0.021 | 0.520 | 0.499 | 1/15 | 0.98 | 0.99 |
| temp_control | gemma2 | -0.054 | -0.061 | 0.601 | 0.541 | 0/23 | 0.97 | 0.97 |
| temp_control | llama3-base | -0.065 | -0.069 | 0.731 | 0.662 | 0/17 | 0.98 | 0.97 |
| temp_control | llama3-inst | -0.062 | -0.062 | 0.723 | 0.661 | 0/17 | 0.98 | 0.98 |
| temp_control | mistral | -0.061 | -0.055 | 0.552 | 0.497 | 0/17 | 0.96 | 0.96 |
| temp_control | phi35 | -0.055 | -0.055 | 0.208 | 0.153 | 0/17 | 0.90 | 0.90 |
| temp_control | qwen25 | -0.063 | -0.057 | 0.470 | 0.414 | 0/15 | 0.98 | 0.98 |

## D. Regression of primary-layer-mean normalised d2_cv RDM on competing RDMs

### decade_10
| model | R2 | b log | b cat | b lastdig | b round | b lin | partial R2 cat | unique R2 cat | p cat (Mantel resp.) | p cat (cat-label perm) | p model R2 | frac layers b_cat>0 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gemma2 | 0.79 | -0.193 | +0.121 | +0.067 | +0.008 | +0.337 | 0.31 | 0.095 | 0.0035 | 0.0005 | 0.0005 | 1.00 |
| llama3-base | 0.90 | +0.030 | +0.111 | +0.060 | +0.003 | +0.175 | 0.40 | 0.069 | 0.0105 | 0.0005 | 0.0005 | 1.00 |
| llama3-inst | 0.87 | +0.022 | +0.085 | +0.061 | +0.014 | +0.165 | 0.28 | 0.052 | 0.0200 | 0.0005 | 0.0005 | 1.00 |
| mistral | 0.89 | +0.040 | +0.172 | +0.074 | +0.033 | +0.139 | 0.56 | 0.135 | 0.0020 | 0.0005 | 0.0005 | 1.00 |
| phi35 | 0.65 | +0.069 | +0.255 | +0.143 | +0.062 | -0.060 | 0.43 | 0.263 | 0.0005 | 0.0005 | 0.0005 | 1.00 |
| qwen25 | 0.76 | -0.106 | +0.089 | +0.068 | -0.001 | +0.248 | 0.22 | 0.068 | 0.0070 | 0.0005 | 0.0005 | 1.00 |

Predictors fitted: dlog, dcat, dlast, round_n, dlin; constant (dropped): none; design notes: ['digit-length RDM identical to category RDM (length predictor not entered separately)'].

### control_15
| model | R2 | b log | b cat | b lastdig | b round | b lin | partial R2 cat | unique R2 cat | p cat (Mantel resp.) | p cat (cat-label perm) | p model R2 | frac layers b_cat>0 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gemma2 | 0.80 | +0.110 | -0.006 | n/a | n/a | +0.079 | 0.00 | 0.001 | 0.8951 | 0.6902 | 0.0005 | 0.22 |
| llama3-base | 0.80 | +0.143 | +0.028 | n/a | n/a | +0.020 | 0.05 | 0.010 | 0.5247 | 0.1804 | 0.0005 | 1.00 |
| llama3-inst | 0.76 | +0.105 | +0.032 | n/a | n/a | +0.038 | 0.06 | 0.015 | 0.4448 | 0.1379 | 0.0005 | 1.00 |
| mistral | 0.89 | +0.531 | -0.023 | n/a | n/a | -0.275 | 0.04 | 0.004 | 0.6962 | 0.1714 | 0.0005 | 0.24 |
| phi35 | 0.07 | +0.061 | -0.012 | n/a | n/a | -0.049 | 0.04 | 0.037 | 0.2749 | 0.1409 | 0.6462 | 0.00 |
| qwen25 | 0.73 | +0.196 | -0.001 | n/a | n/a | -0.004 | 0.00 | 0.000 | 0.9840 | 0.9760 | 0.0005 | 0.40 |

Predictors fitted: dlog, dcat, dlin; constant (dropped): ['dlast', 'round_n']; design notes: none.

### decade_100
| model | R2 | b log | b cat | b lastdig | b round | b lin | partial R2 cat | unique R2 cat | p cat (Mantel resp.) | p cat (cat-label perm) | p model R2 | frac layers b_cat>0 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gemma2 | 0.61 | +0.038 | +0.110 | +0.315 | +0.108 | -0.014 | 0.20 | 0.097 | 0.0170 | 0.0005 | 0.0005 | 1.00 |
| llama3-base | 0.72 | -0.017 | +0.138 | +0.227 | +0.099 | +0.111 | 0.45 | 0.227 | 0.0040 | 0.0010 | 0.0005 | 1.00 |
| llama3-inst | 0.73 | -0.091 | +0.127 | +0.211 | +0.095 | +0.176 | 0.46 | 0.228 | 0.0040 | 0.0005 | 0.0005 | 1.00 |
| mistral | 0.59 | +0.021 | +0.137 | +0.356 | +0.134 | -0.002 | 0.22 | 0.113 | 0.0125 | 0.0010 | 0.0005 | 1.00 |
| phi35 | 0.73 | +0.378 | +0.373 | +0.200 | +0.051 | -0.360 | 0.66 | 0.521 | 0.0005 | 0.0010 | 0.0005 | 1.00 |
| qwen25 | 0.69 | +0.217 | +0.068 | +0.302 | +0.107 | -0.167 | 0.14 | 0.049 | 0.0500 | 0.0015 | 0.0005 | 1.00 |

Predictors fitted: dlog, dcat, dlast, round_n, dlin; constant (dropped): none; design notes: ['digit-length RDM identical to category RDM (length predictor not entered separately)'].

### control_150
| model | R2 | b log | b cat | b lastdig | b round | b lin | partial R2 cat | unique R2 cat | p cat (Mantel resp.) | p cat (cat-label perm) | p model R2 | frac layers b_cat>0 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gemma2 | 0.84 | +0.199 | +0.019 | +0.286 | -0.105 | -0.211 | 0.01 | 0.002 | 0.7671 | 0.5427 | 0.0075 | 0.96 |
| llama3-base | 0.76 | -0.225 | +0.049 | +0.160 | -0.007 | +0.305 | 0.11 | 0.029 | 0.2969 | 0.0425 | 0.0005 | 1.00 |
| llama3-inst | 0.77 | -0.105 | +0.046 | +0.147 | -0.004 | +0.190 | 0.11 | 0.028 | 0.2954 | 0.0630 | 0.0005 | 1.00 |
| mistral | 0.90 | -0.047 | +0.085 | +0.447 | +0.069 | -0.026 | 0.15 | 0.017 | 0.3643 | 0.0065 | 0.0095 | 1.00 |
| phi35 | 0.68 | -0.291 | +0.004 | +0.385 | -0.003 | +0.364 | 0.00 | 0.000 | 0.9645 | 0.9420 | 0.0090 | 0.88 |
| qwen25 | 0.83 | +0.021 | -0.010 | +0.295 | -0.074 | -0.012 | 0.00 | 0.000 | 0.8696 | 0.7011 | 0.0125 | 0.07 |

Predictors fitted: dlog, dcat, dlast, round_n, dlin; constant (dropped): none; design notes: none.

### nonce_ordered
| model | R2 | b log | b cat | b lastdig | b round | b lin | partial R2 cat | unique R2 cat | p cat (Mantel resp.) | p cat (cat-label perm) | p model R2 | frac layers b_cat>0 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gemma2 | 0.29 | n/a | +0.045 | n/a | n/a | +0.093 | 0.03 | 0.023 | 0.2479 | 0.0890 | 0.0010 | 1.00 |
| llama3-base | 0.23 | n/a | +0.032 | n/a | n/a | +0.077 | 0.02 | 0.014 | 0.3533 | 0.1864 | 0.0020 | 1.00 |
| llama3-inst | 0.25 | n/a | +0.042 | n/a | n/a | +0.064 | 0.04 | 0.028 | 0.1969 | 0.0650 | 0.0010 | 1.00 |
| mistral | 0.23 | n/a | +0.013 | n/a | n/a | +0.081 | 0.00 | 0.003 | 0.6467 | 0.5757 | 0.0010 | 0.82 |
| phi35 | 0.85 | n/a | +0.109 | n/a | n/a | +0.955 | 0.04 | 0.006 | 0.4728 | 0.0525 | 0.0005 | 1.00 |
| qwen25 | 0.23 | n/a | +0.042 | n/a | n/a | +0.069 | 0.03 | 0.024 | 0.2409 | 0.1089 | 0.0030 | 1.00 |

Predictors fitted: dcat, dlin; constant (dropped): none; design notes: none.

### nonce_no_order
| model | R2 | b log | b cat | b lastdig | b round | b lin | partial R2 cat | unique R2 cat | p cat (Mantel resp.) | p cat (cat-label perm) | p model R2 | frac layers b_cat>0 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gemma2 | 0.02 | n/a | +0.035 | n/a | n/a | -0.002 | 0.01 | 0.012 | 0.4423 | 0.3088 | 0.5867 | 0.91 |
| llama3-base | 0.02 | n/a | -0.009 | n/a | n/a | +0.028 | 0.00 | 0.001 | 0.8041 | 0.7121 | 0.5962 | 0.24 |
| llama3-inst | 0.07 | n/a | -0.022 | n/a | n/a | +0.047 | 0.02 | 0.015 | 0.3758 | 0.2029 | 0.0960 | 0.00 |
| mistral | 0.03 | n/a | -0.010 | n/a | n/a | +0.030 | 0.00 | 0.003 | 0.6907 | 0.6162 | 0.4023 | 0.29 |
| phi35 | 0.05 | n/a | -0.046 | n/a | n/a | +0.039 | 0.05 | 0.048 | 0.1124 | 0.0290 | 0.1969 | 0.00 |
| qwen25 | 0.12 | n/a | -0.008 | n/a | n/a | +0.079 | 0.00 | 0.001 | 0.8521 | 0.7921 | 0.0350 | 0.07 |

Predictors fitted: dcat, dlin; constant (dropped): none; design notes: none.

### temp_hotcold
| model | R2 | b log | b cat | b lastdig | b round | b lin | partial R2 cat | unique R2 cat | p cat (Mantel resp.) | p cat (cat-label perm) | p model R2 | frac layers b_cat>0 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gemma2 | 0.72 | +0.277 | +0.022 | +0.137 | +0.056 | +0.066 | 0.01 | 0.002 | 0.5737 | 0.1504 | 0.0005 | 0.83 |
| llama3-base | 0.71 | +0.262 | +0.032 | +0.106 | +0.065 | +0.075 | 0.02 | 0.005 | 0.4043 | 0.0305 | 0.0005 | 1.00 |
| llama3-inst | 0.70 | +0.237 | +0.025 | +0.103 | +0.058 | +0.063 | 0.01 | 0.004 | 0.4653 | 0.0635 | 0.0005 | 1.00 |
| mistral | 0.71 | +0.291 | +0.043 | +0.143 | +0.078 | +0.037 | 0.03 | 0.008 | 0.2864 | 0.0055 | 0.0005 | 1.00 |
| phi35 | 0.61 | +0.507 | -0.035 | +0.213 | +0.025 | -0.022 | 0.01 | 0.003 | 0.5422 | 0.2079 | 0.0020 | 0.00 |
| qwen25 | 0.65 | +0.152 | +0.043 | +0.168 | +0.031 | +0.036 | 0.05 | 0.017 | 0.1464 | 0.0010 | 0.0005 | 1.00 |

Predictors fitted: dlog, dcat, dlen, dlast, round_n, dlin; constant (dropped): none; design notes: none.

### temp_control
| model | R2 | b log | b cat | b lastdig | b round | b lin | partial R2 cat | unique R2 cat | p cat (Mantel resp.) | p cat (cat-label perm) | p model R2 | frac layers b_cat>0 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gemma2 | 0.83 | +0.071 | -0.028 | +0.167 | n/a | +0.218 | 0.03 | 0.005 | 0.6607 | 0.2734 | 0.0005 | 0.09 |
| llama3-base | 0.84 | +0.057 | -0.015 | +0.140 | n/a | +0.251 | 0.01 | 0.001 | 0.8306 | 0.4743 | 0.0005 | 0.18 |
| llama3-inst | 0.83 | +0.070 | -0.007 | +0.136 | n/a | +0.220 | 0.00 | 0.000 | 0.9305 | 0.7196 | 0.0005 | 0.24 |
| mistral | 0.79 | +0.099 | -0.025 | +0.172 | n/a | +0.197 | 0.02 | 0.004 | 0.7276 | 0.3508 | 0.0005 | 0.06 |
| phi35 | 0.36 | +0.014 | -0.039 | +0.156 | n/a | +0.145 | 0.01 | 0.010 | 0.5802 | 0.4318 | 0.0075 | 0.00 |
| qwen25 | 0.67 | +0.031 | -0.033 | +0.154 | n/a | +0.184 | 0.03 | 0.009 | 0.5822 | 0.1619 | 0.0005 | 0.00 |

Predictors fitted: dlog, dcat, dlast, dlin; constant (dropped): ['round_n']; design notes: none.

### D. VIF (decade_10 and decade_100, standardised predictors)
| cond | model | VIF log | VIF cat | VIF lastdig | VIF round | VIF lin |
|---|---|---|---|---|---|---|
| decade_10 | gemma2 | 9.4 | 2.0 | 1.1 | 1.1 | 8.1 |
| decade_10 | llama3-base | 9.4 | 2.0 | 1.1 | 1.1 | 8.1 |
| decade_10 | llama3-inst | 9.4 | 2.0 | 1.1 | 1.1 | 8.1 |
| decade_10 | mistral | 9.4 | 2.0 | 1.1 | 1.1 | 8.1 |
| decade_10 | phi35 | 9.4 | 2.0 | 1.1 | 1.1 | 8.1 |
| decade_10 | qwen25 | 9.4 | 2.0 | 1.1 | 1.1 | 8.1 |
| decade_100 | gemma2 | 30.9 | 1.2 | 2.5 | 3.3 | 31.4 |
| decade_100 | llama3-base | 30.9 | 1.2 | 2.5 | 3.3 | 31.4 |
| decade_100 | llama3-inst | 30.9 | 1.2 | 2.5 | 3.3 | 31.4 |
| decade_100 | mistral | 30.9 | 1.2 | 2.5 | 3.3 | 31.4 |
| decade_100 | phi35 | 30.9 | 1.2 | 2.5 | 3.3 | 31.4 |
| decade_100 | qwen25 | 30.9 | 1.2 | 2.5 | 3.3 | 31.4 |
| control_150 | gemma2 | 190.7 | 1.9 | 1.1 | 1.1 | 185.6 |
| control_150 | llama3-base | 190.7 | 1.9 | 1.1 | 1.1 | 185.6 |
| control_150 | llama3-inst | 190.7 | 1.9 | 1.1 | 1.1 | 185.6 |
| control_150 | mistral | 190.7 | 1.9 | 1.1 | 1.1 | 185.6 |
| control_150 | phi35 | 190.7 | 1.9 | 1.1 | 1.1 | 185.6 |
| control_150 | qwen25 | 190.7 | 1.9 | 1.1 | 1.1 | 185.6 |

## E. Round-matched boundary contrasts (normalised d2_cv, primary-layer means)

### decade_100: pair distances and c_100 = d(99,100) - d(100,101)
| model | d(98,99) | d(99,100) | d(100,101) | d(101,102) | d(99,101) | c_100 | frac layers c>0 | d(99,100)/d(100,101) | log-model pred. ratio |
|---|---|---|---|---|---|---|---|---|---|
| gemma2 | 0.614 | 1.162 | 1.018 | 0.431 | 1.054 | +0.144 | 1.00 | 1.14 | 1.02 |
| llama3-base | 0.442 | 0.971 | 0.833 | 0.394 | 0.990 | +0.139 | 1.00 | 1.17 | 1.02 |
| llama3-inst | 0.452 | 0.992 | 0.826 | 0.421 | 0.952 | +0.167 | 1.00 | 1.20 | 1.02 |
| mistral | 0.715 | 1.381 | 1.116 | 0.520 | 1.291 | +0.265 | 1.00 | 1.24 | 1.02 |
| phi35 | 0.534 | 1.724 | 0.490 | 0.476 | 1.830 | +1.234 | 1.00 | 3.52 | 1.02 |
| qwen25 | 0.639 | 1.015 | 0.970 | 0.539 | 0.928 | +0.045 | 0.73 | 1.05 | 1.02 |

### decade_100: half-split check (a-only vs b-only squared distances, each normalised) and jump ratios
| model | c_100 from a only | c_100 from b only | sign agreement a/b over layers | corr a/b over layers | d(99,100)/mean step | d(100,101)/mean step | J = d(99,101)/[d(98,99)+d(101,102)] | J under log model |
|---|---|---|---|---|---|---|---|---|
| gemma2 | +0.274 | +0.033 | 0.57 | +0.29 | 2.22 | 1.95 | 1.01 | 2.00 |
| llama3-base | +0.224 | +0.140 | 1.00 | +0.85 | 2.33 | 1.99 | 1.19 | 2.00 |
| llama3-inst | +0.248 | +0.130 | 1.00 | +0.47 | 2.27 | 1.89 | 1.09 | 2.00 |
| mistral | +0.300 | +0.104 | 1.00 | -0.16 | 2.24 | 1.81 | 1.05 | 2.00 |
| phi35 | +1.194 | +1.313 | 1.00 | +1.00 | 3.42 | 0.97 | 1.81 | 2.00 |
| qwen25 | +0.071 | +0.007 | 0.67 | +0.53 | 1.72 | 1.65 | 0.79 | 2.00 |

### decade_10: c_10 = d(9,10) - d(10,11); boundary adjacent pair vs the 15 other consecutive pairs (4..20)
| model | d9-10 | d10-11 | c | frac layers c>0 | ratio to mean of other adjacent | log-model pred. ratio | rank among adjacent (1=largest) | d(19,20) | c from a only | c from b only | sign agree a/b |
|---|---|---|---|---|---|---|---|---|---|---|---|
| gemma2 | 0.874 | 0.768 | +0.106 | 1.00 | 1.49 | 0.88 | 1/16 | 0.868 | +0.247 | +0.137 | 1.00 |
| llama3-base | 0.812 | 0.674 | +0.138 | 0.88 | 1.49 | 0.88 | 1/16 | 0.639 | +0.195 | +0.095 | 0.94 |
| llama3-inst | 0.829 | 0.709 | +0.120 | 0.88 | 1.41 | 0.88 | 1/16 | 0.711 | +0.142 | +0.117 | 1.00 |
| mistral | 1.004 | 0.723 | +0.281 | 1.00 | 1.97 | 0.88 | 1/16 | 0.724 | +0.368 | +0.260 | 1.00 |
| phi35 | 1.111 | 0.671 | +0.440 | 1.00 | 1.47 | 0.88 | 2/16 | 1.461 | +0.450 | +0.587 | 1.00 |
| qwen25 | 0.889 | 0.813 | +0.075 | 1.00 | 1.41 | 0.88 | 1/16 | 0.734 | +0.109 | +0.055 | 0.93 |

### control_15 (no length change): d(14,15) - d(15,16), vs 7 other consecutive pairs
| model | d14-15 | d15-16 | c | frac layers c>0 | ratio to mean of other adjacent | log-model pred. ratio | rank among adjacent (1=largest) |  | c from a only | c from b only | sign agree a/b |
|---|---|---|---|---|---|---|---|---|---|---|---|
| gemma2 | 0.716 | 0.835 | -0.119 | 0.00 | 0.93 | 0.99 | 6/8 |  | -0.106 | -0.147 | 1.00 |
| llama3-base | 0.714 | 0.757 | -0.042 | 0.12 | 1.01 | 0.99 | 4/8 |  | -0.014 | -0.039 | 0.88 |
| llama3-inst | 0.733 | 0.773 | -0.040 | 0.12 | 1.00 | 0.99 | 4/8 |  | -0.018 | -0.050 | 0.76 |
| mistral | 0.638 | 0.727 | -0.089 | 0.18 | 0.90 | 0.99 | 6/8 |  | -0.060 | -0.125 | 0.82 |
| phi35 | 0.979 | 0.987 | -0.009 | 0.35 | 0.99 | 0.99 | 6/8 |  | +0.007 | -0.025 | 0.41 |
| qwen25 | 0.781 | 0.866 | -0.086 | 0.07 | 1.01 | 0.99 | 4/8 |  | -0.052 | -0.107 | 1.00 |

### control_150 (no length change): d(145,150) - d(150,155), vs 7 other step-5 pairs
| model | d145-150 | d150-155 | c | frac layers c>0 | ratio to mean of other adjacent | log-model pred. ratio | rank among adjacent (1=largest) |  | c from a only | c from b only | sign agree a/b |
|---|---|---|---|---|---|---|---|---|---|---|---|
| gemma2 | 1.199 | 1.427 | -0.228 | 0.00 | 0.97 | 1.02 | 5/8 |  | -0.285 | -0.215 | 1.00 |
| llama3-base | 1.088 | 1.126 | -0.037 | 0.35 | 1.22 | 1.02 | 2/8 |  | -0.086 | +0.127 | 0.12 |
| llama3-inst | 1.047 | 1.057 | -0.010 | 0.47 | 1.18 | 1.02 | 2/8 |  | -0.020 | +0.090 | 0.47 |
| mistral | 1.560 | 1.718 | -0.158 | 0.12 | 1.16 | 1.02 | 2/8 |  | -0.257 | -0.019 | 0.59 |
| phi35 | 0.980 | 0.846 | +0.134 | 1.00 | 0.84 | 1.02 | 4/8 |  | +0.109 | +0.164 | 1.00 |
| qwen25 | 1.199 | 1.292 | -0.093 | 0.00 | 0.92 | 1.02 | 7/8 |  | -0.131 | -0.023 | 0.80 |

### decade_10: is d(19,20) (round, within 2-digit) like d(9,10)? (primary-layer mean normalised d2_cv)
| model | d(9,10) | d(10,11) | d(19,20) | d(18,19) | mean other adjacent | d(19,20)/mean other | d(9,10)/mean other |
|---|---|---|---|---|---|---|---|
| gemma2 | 0.874 | 0.768 | 0.868 | 0.707 | 0.568 | 1.53 | 1.54 |
| llama3-base | 0.812 | 0.674 | 0.639 | 0.486 | 0.537 | 1.19 | 1.51 |
| llama3-inst | 0.829 | 0.709 | 0.711 | 0.532 | 0.577 | 1.23 | 1.44 |
| mistral | 1.004 | 0.723 | 0.724 | 0.453 | 0.495 | 1.46 | 2.03 |
| phi35 | 1.111 | 0.671 | 1.461 | 0.640 | 0.706 | 2.07 | 1.57 |
| qwen25 | 0.889 | 0.813 | 0.734 | 0.684 | 0.623 | 1.18 | 1.43 |

### Llama-3 (single token) vs digit-split models: c_100 and c_10 and D category terms
| model | tokenisation | c_100 | c_10 | unique R2 cat (100) | unique R2 last-digit (100) | unique R2 cat (10) | unique R2 last-digit (10) |
|---|---|---|---|---|---|---|---|
| gemma2 | digit-split | +0.144 | +0.106 | 0.097 | 0.367 | 0.095 | 0.055 |
| llama3-base | single-token | +0.139 | +0.138 | 0.227 | 0.285 | 0.069 | 0.039 |
| llama3-inst | single-token | +0.167 | +0.120 | 0.228 | 0.295 | 0.052 | 0.052 |
| mistral | digit-split | +0.265 | +0.281 | 0.113 | 0.357 | 0.135 | 0.048 |
| phi35 | digit-split | +1.234 | +0.440 | 0.521 | 0.070 | 0.263 | 0.159 |
| qwen25 | digit-split | +0.045 | +0.075 | 0.049 | 0.451 | 0.068 | 0.077 |
