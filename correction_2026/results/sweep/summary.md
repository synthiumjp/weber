# Sweep summary

Excluded under registration section 4 (k below is the k(N) table value for the realised composition): pythia-6.9b@step0: step-0 baseline skipped: EleutherAI/pythia-6.9b@step0: no *.safetensors in the pinned revision (pickle is never fetched); pythia-12b@step0: step-0 baseline skipped: EleutherAI/pythia-12b@step0: no *.safetensors in the pinned revision (pickle is never fetched)

## 1. H-S1 tally (R2/early on M555; new models only)

Composition (Llama/OLMo/Pythia/Granite) [4, 4, 6, 3], N = 17, X = 11, k = 15, family-majority clause False; exact 95% binomial interval for X/N [0.383, 0.858]; **reading: no claim (descriptive count)**.

Size at p0 = 0.6 for rho = 0 / 0.2 / 0.4: 0.011 / 0.038 / 0.067; power at 0.9: 0.73 / 0.67 / 0.64.

| model | family | seen | verdict | status | a_fe/a_ref [95% CI] | tau_a/a_ref | margin (a_fe-tau_a)/a_ref | power |
|---|---|---|---|---|---|---|---|---|
| Llama-3.2-1B | Llama | False | compressive magnitude | compressive | 1.98 [1.85, 2.07] | 0.11 | 1.87 | 1.00 |
| Llama-3.2-3B | Llama | False | compressive magnitude | compressive | 1.84 [1.58, 2.08] | 0.27 | 1.56 | 1.00 |
| Llama-3.1-8B | Llama | False | compressive magnitude | compressive | 2.16 [1.98, 2.27] | 0.30 | 1.86 | 1.00 |
| Llama-3.1-70B | Llama | False | compressive magnitude | compressive | 2.18 [2.06, 2.38] | 0.55 | 1.63 | 1.00 |
| Meta-Llama-3-8B | Llama | True | compressive magnitude | compressive | 2.17 [1.98, 2.31] | 0.28 | 1.89 | 1.00 |
| OLMo-2-0425-1B | OLMo | False | compressive magnitude | compressive | 1.83 [1.64, 1.98] | 0.11 | 1.72 | 1.00 |
| OLMo-2-1124-7B | OLMo | False | compressive magnitude | compressive | 1.80 [1.58, 1.91] | 0.14 | 1.66 | 1.00 |
| OLMo-2-1124-13B | OLMo | False | compressive magnitude | compressive | 1.55 [1.44, 1.80] | 0.18 | 1.36 | 1.00 |
| Olmo-3-1125-32B | OLMo | False | place-or-format (compressive component not ident | non-compressive | 2.14 [2.02, 2.34] | 0.40 | -0.50 | 0.00 |
| Olmo-3-1025-7B | OLMo | True | compressive magnitude | compressive | 1.52 [1.39, 1.61] | 0.10 | 1.42 | 1.00 |
| pythia-160m | Pythia | False | linear-or-nothing (no compressive component dete | non-compressive | 0.07 [0.01, 0.13] | 0.38 | -0.31 | 1.00 |
| pythia-410m | Pythia | False | compressive magnitude | compressive | 0.40 [0.35, 0.50] | 0.31 | 0.09 | 1.00 |
| pythia-1b | Pythia | False | linear-or-nothing (no compressive component dete | non-compressive | 0.21 [0.16, 0.27] | 0.16 | 0.05 | 1.00 |
| pythia-2.8b | Pythia | False | compressive magnitude | compressive | 0.31 [0.26, 0.37] | 0.17 | 0.14 | 1.00 |
| pythia-6.9b | Pythia | False | linear-or-nothing (no compressive component dete | non-compressive | 0.21 [0.15, 0.29] | 0.11 | 0.11 | 1.00 |
| pythia-12b | Pythia | False | linear-or-nothing (no compressive component dete | non-compressive | 0.23 [0.13, 0.35] | 0.10 | 0.13 | 1.00 |
| granite-4.1-3b-base | Granite | False | compressive magnitude | compressive | 1.40 [1.20, 1.63] | 0.15 | 1.25 | 1.00 |
| granite-4.1-8b-base | Granite | False | compressive magnitude | compressive | 1.34 [1.23, 1.45] | 0.25 | 1.09 | 1.00 |
| granite-4.1-30b-base | Granite | False | linear-or-nothing (no compressive component dete | non-compressive | -0.05 [-0.23, 0.10] | 0.06 | -0.12 | 1.00 |

Family-by-family (compressive / in N): Llama 4/4, OLMo 3/4, Pythia 2/6, Granite 2/3

![forest](forest_hs1_m555.png)

## 2. H-S2 (estimate on 1..557; family FE + generation terms + b log10 params)

### M555 (all Tier-1 incl. Pythia): N = 19, rank 8, df 11

| variant | N | df | b (per decade) | 95% t-interval | trend language |
|---|---|---|---|---|---|
| primary | 19 | 11 | -0.145 | [-0.565, 0.274] | False |
| plus_log10_d_and_L | 19 | 9 | -2.951 | [-5.765, -0.137] | False |
| drop_D_models | 17 | 10 | -0.141 | [-0.591, 0.309] | False |
| drop_llama_70B | 18 | 10 | -0.167 | [-0.637, 0.304] | False |
| new_only | 17 | 10 | -0.207 | [-0.623, 0.210] | False |

Leverage (within-group SS of log10 params): Granite 0.44 (11%), Llama 0.53 (13%), OLMo 0.70 (18%), Pythia 2.28 (58%); total 3.95.
Within-family slopes: Granite -1.627, Llama -0.034, OLMo 0.115, Pythia 0.032.

### G999 (non-Pythia): N = 13, rank 7, df 6

| variant | N | df | b (per decade) | 95% t-interval | trend language |
|---|---|---|---|---|---|
| primary | 13 | 6 | -0.115 | [-0.803, 0.574] | False |
| plus_log10_d_and_L | 13 | 4 | -2.723 | [-6.009, 0.563] | False |
| drop_D_models | 11 | 5 | -0.088 | [-0.890, 0.715] | False |
| drop_llama_70B | 12 | 5 | -0.268 | [-1.128, 0.591] | False |
| new_only | 11 | 5 | -0.206 | [-0.999, 0.587] | False |

Leverage (within-group SS of log10 params): Granite 0.44 (26%), Llama 0.53 (32%), OLMo 0.70 (42%); total 1.67.
Within-family slopes: Granite -1.049, Llama 0.160, OLMo 0.256.

Grid reading (non-Pythia models, M555 vs G999): b = -0.386 vs -0.115: **grids agree**

Secondary outcome share_mag (M555): b = 0.045, 95% interval [-0.025, 0.116], df 11

Secondary outcome share_mag (G999, non-Pythia): b = 0.062, 95% interval [-0.127, 0.25], df 6; the context-bootstrap interval of each model's share_mag comes from scale_plan/v03/grid_profile.py, not from this script

## 3. H-S3 per-model tests (R2/early; t_H one-sided 0.05 at df = |H|-1, p_N on the cleaned N, lower bound of the S_round context CI above 0)

| model | grid | R(100) | S_round [95% CI] | t_H (df) | p_N | present |
|---|---|---|---|---|---|---|
| Llama-3.2-1B | g999 | 2.43 | 0.42 [0.32, 0.55] | 3.61 (7) | 0.001 | True |
| Llama-3.2-3B | g999 | 2.41 | 0.31 [0.27, 0.35] | 3.46 (7) | 0.001 | True |
| Llama-3.1-8B | g999 | 2.39 | 0.34 [0.30, 0.41] | 3.88 (7) | 0.001 | True |
| Llama-3.1-70B | g999 | 2.39 | 0.24 [0.20, 0.30] | 2.73 (7) | 0.001 | True |
| Meta-Llama-3-8B (seen) | g999 | 2.48 | 0.36 [0.32, 0.42] | 3.64 (7) | 0.001 | True |
| Meta-Llama-3-8B-Instruct | g999 | 2.23 | 0.31 [0.28, 0.33] | 3.87 (7) | 0.001 | True |
| OLMo-2-0425-1B | g999 | 2.15 | 0.30 [0.25, 0.34] | 2.61 (7) | 0.001 | True |
| OLMo-2-1124-7B | g999 | 2.11 | 0.31 [0.28, 0.35] | 4.82 (7) | 0.001 | True |
| OLMo-2-1124-13B | g999 | 2.23 | 0.22 [0.19, 0.26] | 3.72 (7) | 0.001 | True |
| Olmo-3-1125-32B | g999 | 2.45 | 0.32 [0.29, 0.34] | 4.41 (7) | 0.001 | True |
| Olmo-3-1025-7B (seen) | g999 | 2.18 | 0.37 [0.33, 0.40] | 3.14 (7) | 0.001 | True |
| Olmo-3-7B-Instruct | g999 | 1.95 | 0.30 [0.27, 0.33] | 3.04 (7) | 0.001 | True |
| pythia-160m | g557 | 1.59 | 0.03 [-0.07, 0.12] | 0.44 (3) | 0.003 | False |
| pythia-410m | g557 | 1.62 | 0.18 [0.10, 0.27] | 3.61 (3) | 0.003 | weakly present (descriptive) |
| pythia-1b | g557 | 1.44 | 0.07 [0.03, 0.12] | 1.23 (3) | 0.003 | weakly present (descriptive) |
| pythia-2.8b | g557 | 1.56 | 0.07 [0.04, 0.13] | 4.19 (3) | 0.003 | weakly present (descriptive) |
| pythia-6.9b | g557 | 1.58 | 0.13 [0.08, 0.22] | 1.75 (3) | 0.003 | weakly present (descriptive) |
| pythia-12b | g557 | 1.60 | 0.08 [0.02, 0.14] | 1.37 (3) | 0.003 | weakly present (descriptive) |
| granite-4.1-3b-base | g999 | 2.42 | 0.33 [0.26, 0.38] | 3.20 (7) | 0.001 | True |
| granite-4.1-8b-base | g999 | 1.92 | 0.28 [0.24, 0.31] | 2.65 (7) | 0.001 | True |
| granite-4.1-30b-base | g999 | 1.72 | 0.17 [0.13, 0.19] | 0.61 (7) | 0.027 | False |
| Phi-4-mini-instruct | g999 | 2.07 | 0.20 [0.16, 0.24] | 2.08 (7) | 0.001 | True |
| phi-4 | g999 | 1.88 | 0.40 [0.26, 0.58] | 1.60 (7) | 0.024 | False |
| Qwen2.5-0.5B | g999 | 3.38 | 0.19 [0.16, 0.23] | 4.54 (7) | 0.001 | True |
| Qwen2.5-1.5B | g999 | 2.91 | 0.17 [0.13, 0.21] | 5.97 (7) | 0.001 | True |
| Qwen2.5-3B | g999 | 2.50 | 0.11 [0.08, 0.14] | 5.86 (7) | 0.001 | True |
| Qwen2.5-7B (seen) | g999 | 2.22 | 0.17 [0.15, 0.19] | 9.08 (7) | 0.001 | True |
| Qwen2.5-14B | g999 | 3.06 | 0.23 [0.20, 0.26] | 5.85 (7) | 0.001 | True |
| Qwen2.5-32B | g999 | 2.85 | 0.12 [0.10, 0.14] | 1.76 (7) | 0.001 | False |
| Qwen2.5-7B-Instruct | g999 | 2.24 | 0.18 [0.16, 0.20] | 9.11 (7) | 0.001 | True |
| Falcon3-1B-Base | g999 | 2.69 | 0.18 [0.16, 0.21] | 5.29 (7) | 0.001 | True |
| Falcon3-3B-Base | g999 | 2.99 | 0.26 [0.22, 0.30] | 5.63 (7) | 0.001 | True |
| Falcon3-7B-Base | g999 | 2.84 | 0.13 [0.10, 0.17] | 1.95 (7) | 0.001 | True |
| Falcon3-10B-Base | g999 | 2.70 | 0.23 [0.19, 0.28] | 4.49 (7) | 0.001 | True |

Descriptive tally (no claim): 10 of 11 new G999 models present; exact 95% interval [0.587, 0.998]; by family Llama 4/4, OLMo 4/4, Granite 2/3.

## 4. H-S5 paired differences (instruct minus base)

- Meta-Llama-3-8B-Instruct - Meta-Llama-3-8B: delta_ratio = -0.077 [-0.189, +0.055] (paired context bootstrap (M555 roots))
- Meta-Llama-3-8B-Instruct - Meta-Llama-3-8B: delta_S_round = -0.053 [-0.095, -0.018] (paired context bootstrap (G999 roots))
- Olmo-3-7B-Instruct - Olmo-3-1025-7B: delta_ratio = -0.261 [-0.327, -0.196] (paired context bootstrap (M555 roots))
- Olmo-3-7B-Instruct - Olmo-3-1025-7B: delta_S_round = -0.063 [-0.085, -0.044] (paired context bootstrap (G999 roots))
- Qwen2.5-7B-Instruct - Qwen2.5-7B: delta_ratio = -0.009 [-0.032, +0.012] (paired context bootstrap (M555 roots))
- Qwen2.5-7B-Instruct - Qwen2.5-7B: delta_S_round = +0.010 [+0.006, +0.015] (paired context bootstrap (G999 roots))

## 4b. H-S4 (descriptive): R2/late verdict and a_fe/a_ref by grid, with the calibration-resampling flip rate

| model | grid | R2/late verdict | a_fe/a_ref [95% CI] | log10 params | flip rate |
|---|---|---|---|---|---|
| Llama-3.2-1B | m555 | compressive magnitude | 0.84 [0.66, 1.10] | 9.09 | 0.00 |
| Llama-3.2-1B | g999 | compressive magnitude | 0.55 [0.32, 0.91] | 9.09 | 0.00 |
| Llama-3.2-3B | m555 | compressive magnitude | 0.71 [0.54, 0.97] | 9.51 | 0.00 |
| Llama-3.2-3B | g999 | compressive magnitude | 0.51 [0.19, 0.79] | 9.51 | 0.00 |
| Llama-3.1-8B | m555 | compressive magnitude | 0.91 [0.37, 1.45] | 9.90 | 0.00 |
| Llama-3.1-8B | g999 | compressive magnitude | 0.58 [0.19, 0.91] | 9.90 | 0.00 |
| Llama-3.1-70B | m555 | compressive magnitude | 1.10 [0.69, 1.70] | 10.85 | 0.00 |
| Llama-3.1-70B | g999 | compressive magnitude | 1.19 [0.76, 1.80] | 10.85 | 0.00 |
| Meta-Llama-3-8B (seen) | m555 | compressive magnitude | 0.87 [0.36, 1.33] | 9.90 | 0.00 |
| Meta-Llama-3-8B (seen) | g999 | linear-or-nothing (no compressive compon | 0.52 [0.16, 0.76] | 9.90 | 0.27 |
| OLMo-2-0425-1B | m555 | compressive magnitude | 0.63 [0.47, 0.83] | 9.17 | 0.00 |
| OLMo-2-0425-1B | g999 | linear-or-nothing (no compressive compon | 0.18 [-0.03, 0.43] | 9.17 | 0.00 |
| OLMo-2-1124-7B | m555 | compressive magnitude | 0.44 [0.26, 0.67] | 9.86 | 0.00 |
| OLMo-2-1124-7B | g999 | linear-or-nothing (no compressive compon | 0.00 [-0.29, 0.31] | 9.86 | 0.00 |
| OLMo-2-1124-13B | m555 | compressive magnitude | 0.50 [0.20, 0.80] | 10.14 | 0.00 |
| OLMo-2-1124-13B | g999 | linear-or-nothing (no compressive compon | 0.21 [-0.06, 0.51] | 10.14 | 0.00 |
| Olmo-3-1125-32B | m555 | place-or-format (compressive component n | 0.85 [0.48, 1.44] | 10.51 | 0.00 |
| Olmo-3-1125-32B | g999 | place-or-format (compressive component n | 0.82 [0.47, 1.25] | 10.51 | 0.00 |
| Olmo-3-1025-7B (seen) | m555 | compressive magnitude | 0.58 [0.41, 0.84] | 9.86 | 0.00 |
| Olmo-3-1025-7B (seen) | g999 | compressive magnitude | 0.46 [0.19, 0.72] | 9.86 | 0.00 |
| pythia-160m | m555 | compressive magnitude | 0.70 [0.42, 0.91] | 8.33 | 0.00 |
| pythia-410m | m555 | compressive magnitude | 0.44 [0.03, 0.82] | 8.70 | 0.00 |
| pythia-1b | m555 | compressive magnitude | 0.69 [0.55, 0.83] | 9.03 | 0.00 |
| pythia-2.8b | m555 | compressive magnitude | 1.09 [0.71, 1.38] | 9.46 | 0.00 |
| pythia-6.9b | m555 | compressive magnitude | 0.95 [0.50, 1.28] | 9.84 | 0.00 |
| pythia-12b | m555 | compressive magnitude | 1.09 [0.76, 1.35] | 10.08 | 0.00 |
| granite-4.1-3b-base | m555 | compressive magnitude | 0.82 [0.54, 1.05] | 9.53 | 0.00 |
| granite-4.1-3b-base | g999 | linear-or-nothing (no compressive compon | 0.33 [-0.09, 0.71] | 9.53 | 0.00 |
| granite-4.1-8b-base | m555 | compressive magnitude | 0.47 [0.15, 0.83] | 9.92 | 0.00 |
| granite-4.1-8b-base | g999 | linear-or-nothing (no compressive compon | 0.16 [-0.18, 0.46] | 9.92 | 0.00 |
| granite-4.1-30b-base | m555 | place-or-format (compressive component n | 0.78 [0.46, 1.08] | 10.46 | 0.00 |
| granite-4.1-30b-base | g999 | linear-or-nothing (no compressive compon | 0.50 [0.06, 0.86] | 10.46 | 0.00 |

Spearman rho of a_fe/a_ref against log10 parameters (descriptive; not a test of anything): m555 n = 19, rho = 0.32, g999 n = 13, rho = 0.33

## 5. Per-layer profile of a_fe / a_ref (descriptive)

- Llama-3.2-1B|R2/early: L1: 2.31, L2: 1.95, L3: 1.62, L4: 2.02
- Llama-3.2-1B|R2/late: L8: 1.37, L9: 1.18, L10: 1.22, L11: 1.03, L12: 0.92, L13: 0.74, L14: 0.75, L15: 0.50, L16: 0.33
- Llama-3.2-3B|R2/early: L1: 2.30, L2: 1.14, L3: 1.75, L4: 2.15, L5: 0.80, L6: 1.66, L7: 1.27
- Llama-3.2-3B|R2/late: L14: 1.04, L15: 1.20, L16: 1.15, L17: 1.07, L18: 1.05, L19: 0.91, L20: 0.70, L21: 0.66, L22: 0.64, L23: 0.49, L24: 0.49, L25: 0.45, L26: 0.43, L27: 0.40, L28: 0.22
- Llama-3.1-8B|R2/early: L1: 3.21, L3: 1.73, L5: 1.73, L8: 1.97
- Llama-3.1-8B|R2/late: L16: 1.29, L21: 0.96, L27: 0.82, L32: 0.58
- Llama-3.1-70B|R2/early: L2: 1.67, L8: 1.92, L12: 3.13, L20: 2.01
- Llama-3.1-70B|R2/late: L40: 1.53, L52: 1.61, L68: 1.43, L80: -0.18
- Meta-Llama-3-8B|R2/early: L1: 3.15, L3: 1.73, L5: 1.86, L8: 1.94
- Meta-Llama-3-8B|R2/late: L16: 1.19, L21: 0.95, L27: 0.88, L32: 0.46
- OLMo-2-0425-1B|R2/early: L1: 3.15, L2: 1.47, L3: 0.95, L4: 1.73
- OLMo-2-0425-1B|R2/late: L8: 1.10, L9: 0.85, L10: 0.75, L11: 0.66, L12: 0.40, L13: 0.28, L14: 0.28, L15: 0.28, L16: 0.56
- OLMo-2-1124-7B|R2/early: L1: 1.38, L3: 2.45, L5: 1.81, L8: 1.54
- OLMo-2-1124-7B|R2/late: L16: 0.59, L21: 0.74, L27: 0.40, L32: 0.03
- OLMo-2-1124-13B|R2/early: L1: 0.78, L4: 2.07, L6: 2.01, L10: 1.33
- OLMo-2-1124-13B|R2/late: L20: 1.07, L26: 0.70, L34: 0.36, L40: -0.12
- Olmo-3-1125-32B|R2/early: L2: 1.67, L6: 2.17, L10: 3.02, L16: 1.70
- Olmo-3-1125-32B|R2/late: L32: 1.32, L42: 0.68, L54: 0.55, L64: 0.82
- Olmo-3-1025-7B|R2/early: L1: 1.45, L3: 1.61, L5: 1.83, L8: 1.20
- Olmo-3-1025-7B|R2/late: L16: 0.81, L21: 0.72, L27: 0.65, L32: 0.14
- pythia-160m|R2/early: L1: -0.13, L2: -0.11, L3: 0.44
- pythia-160m|R2/late: L6: 0.59, L7: 0.57, L8: 0.87, L9: 0.73, L10: 0.45, L11: 0.55, L12: 0.81
- pythia-410m|R2/early: L1: 0.22, L2: 0.19, L3: 0.09, L4: 0.36, L5: 0.72, L6: 0.86
- pythia-410m|R2/late: L12: 0.76, L13: 0.85, L14: 0.80, L15: 0.73, L16: 0.56, L17: 0.43, L18: 0.28, L19: 0.11, L20: 0.10, L21: 0.71, L22: 0.56, L23: 0.45, L24: 0.40
- pythia-1b|R2/early: L1: 0.25, L2: -0.05, L3: 0.31, L4: 0.34
- pythia-1b|R2/late: L8: 0.80, L9: 0.77, L10: 0.70, L11: 0.70, L12: 0.70, L13: 0.84, L14: 0.81, L15: 0.82, L16: 0.53
- pythia-2.8b|R2/early: L1: 0.16, L2: -0.27, L3: -0.16, L4: 0.41, L5: 0.57, L6: 0.69, L7: 0.65, L8: 0.67
- pythia-2.8b|R2/late: L16: 1.07, L17: 0.94, L18: 1.09, L19: 1.02, L20: 1.06, L21: 1.03, L22: 1.01, L23: 0.88, L24: 0.85, L25: 0.84, L26: 1.02, L27: 1.07, L28: 1.13, L29: 1.08, L30: 1.06, L31: 1.14, L32: 1.14
- pythia-6.9b|R2/early: L1: 0.07, L3: 0.14, L5: 0.35, L8: 0.30
- pythia-6.9b|R2/late: L16: 1.07, L21: 0.95, L27: 0.95, L32: 0.83
- pythia-12b|R2/early: L1: -0.11, L3: 0.17, L6: 0.43, L9: 0.43
- pythia-12b|R2/late: L18: 1.17, L24: 1.14, L30: 1.15, L36: 0.88
- granite-4.1-3b-base|R2/early: L1: 0.73, L4: 1.23, L6: 2.08, L10: 1.56
- granite-4.1-3b-base|R2/late: L20: 1.37, L26: 1.15, L34: 0.71, L40: 0.06
- granite-4.1-8b-base|R2/early: L1: 0.42, L4: 1.94, L6: 1.27, L10: 1.71
- granite-4.1-8b-base|R2/late: L20: 1.10, L26: 0.88, L34: 0.65, L40: -0.73
- granite-4.1-30b-base|R2/early: L2: -1.02, L6: -0.90, L10: -0.22, L16: 1.91
- granite-4.1-30b-base|R2/late: L32: 0.99, L42: 1.27, L54: 0.74, L64: 0.12

![profiles](per_layer_profiles.png)

## 6. Random-init, per architecture (no pooled rate)

| architecture | K runs | present at R2/early | compressive verdict (of runs analysed) | one-sided 95% upper bound | trained reference S_round | S_round trained minus baseline, per run |
|---|---|---|---|---|---|---|
| GPT-NeoX | 4 | 1 | 1 of 4 | 0.81 | n/a | +0.02, +0.22, +0.18, +0.00 |
| OLMo-2 | 3 | 0 | 0 of 3 | 0.63 | 0.30 | +0.36, +0.23, +0.36 |
| Olmo-3 | 3 | 0 | 0 of 3 | 0.63 | 0.37 | +0.34, +0.38, +0.45 |
| Granite | 3 | 1 | 0 of 3 | 0.91 | 0.33 | +0.33, +0.13, +0.31 |
| Llama | 3 | 0 | 0 of 3 | 0.63 | 0.36 | +0.35, +0.27, +0.32 |

## 7. Descriptive WF arm (three probe targets; held-out r2 floor 0.90; no Weber or scalar-variability label)

| model | cell | decoder-free slope [90%] | target | held-out r2 | WF slope | SE | dispersion term | gain term |
|---|---|---|---|---|---|---|---|---|
| Llama-3.2-1B | R2_early | -0.0053 [-0.013, +0.002] | ln | 0.989 | -0.052 | 0.036 | -0.052 | -0.001 |
| Llama-3.2-1B | R2_early | -0.0053 [-0.013, +0.002] | sqrt | 0.981 | -0.536 | 0.028 | -0.030 | 0.506 |
| Llama-3.2-1B | R2_early | -0.0053 [-0.013, +0.002] | lin | 0.970 | -0.843 | 0.024 | -0.009 | 0.834 |
| Llama-3.2-1B | R2_late | -0.0068 [-0.016, +0.002] | ln | 0.995 | -0.096 | 0.025 | -0.095 | 0.001 |
| Llama-3.2-1B | R2_late | -0.0068 [-0.016, +0.002] | sqrt | 0.995 | -0.584 | 0.026 | -0.060 | 0.524 |
| Llama-3.2-1B | R2_late | -0.0068 [-0.016, +0.002] | lin | 0.992 | -0.940 | 0.042 | -0.076 | 0.865 |
| Llama-3.2-3B | R2_early | +0.0057 [+0.000, +0.011] | ln | 0.986 | -0.051 | 0.037 | -0.053 | -0.003 |
| Llama-3.2-3B | R2_early | +0.0057 [+0.000, +0.011] | sqrt | 0.978 | -0.570 | 0.032 | -0.071 | 0.499 |
| Llama-3.2-3B | R2_early | +0.0057 [+0.000, +0.011] | lin | 0.966 | -0.904 | 0.046 | -0.073 | 0.831 |
| Llama-3.2-3B | R2_late | +0.0062 [-0.003, +0.015] | ln | 0.992 | -0.056 | 0.034 | -0.053 | 0.003 |
| Llama-3.2-3B | R2_late | +0.0062 [-0.003, +0.015] | sqrt | 0.993 | -0.523 | 0.022 | -0.025 | 0.498 |
| Llama-3.2-3B | R2_late | +0.0062 [-0.003, +0.015] | lin | 0.990 | -0.874 | 0.023 | -0.013 | 0.862 |
| Llama-3.1-8B | R2_early | +0.0020 [-0.003, +0.007] | ln | 0.988 | -0.033 | 0.035 | -0.037 | -0.004 |
| Llama-3.1-8B | R2_early | +0.0020 [-0.003, +0.007] | sqrt | 0.983 | -0.554 | 0.031 | -0.063 | 0.491 |
| Llama-3.1-8B | R2_early | +0.0020 [-0.003, +0.007] | lin | 0.972 | -0.900 | 0.043 | -0.056 | 0.844 |
| Llama-3.1-8B | R2_late | +0.0043 [-0.000, +0.009] | ln | 0.994 | -0.071 | 0.039 | -0.069 | 0.002 |
| Llama-3.1-8B | R2_late | +0.0043 [-0.000, +0.009] | sqrt | 0.995 | -0.598 | 0.043 | -0.096 | 0.501 |
| Llama-3.1-8B | R2_late | +0.0043 [-0.000, +0.009] | lin | 0.992 | -1.018 | 0.041 | -0.119 | 0.899 |
| Llama-3.1-70B | R2_early | +0.0026 [-0.002, +0.007] | ln | 0.992 | -0.003 | 0.030 | -0.006 | -0.003 |
| Llama-3.1-70B | R2_early | +0.0026 [-0.002, +0.007] | sqrt | 0.993 | -0.514 | 0.036 | -0.008 | 0.505 |
| Llama-3.1-70B | R2_early | +0.0026 [-0.002, +0.007] | lin | 0.988 | -0.825 | 0.060 | 0.031 | 0.856 |
| Llama-3.1-70B | R2_late | +0.0180 [+0.007, +0.029] | ln | 0.995 | 0.057 | 0.061 | 0.056 | -0.001 |
| Llama-3.1-70B | R2_late | +0.0180 [+0.007, +0.029] | sqrt | 0.995 | -0.480 | 0.050 | 0.009 | 0.489 |
| Llama-3.1-70B | R2_late | +0.0180 [+0.007, +0.029] | lin | 0.993 | -0.914 | 0.064 | 0.014 | 0.928 |
| Meta-Llama-3-8B | R2_early | +0.0027 [-0.002, +0.007] | ln | 0.990 | -0.009 | 0.032 | -0.013 | -0.004 |
| Meta-Llama-3-8B | R2_early | +0.0027 [-0.002, +0.007] | sqrt | 0.986 | -0.517 | 0.027 | -0.026 | 0.490 |
| Meta-Llama-3-8B | R2_early | +0.0027 [-0.002, +0.007] | lin | 0.977 | -0.852 | 0.042 | 0.002 | 0.854 |
| Meta-Llama-3-8B | R2_late | +0.0025 [-0.003, +0.008] | ln | 0.995 | -0.074 | 0.042 | -0.073 | 0.002 |
| Meta-Llama-3-8B | R2_late | +0.0025 [-0.003, +0.008] | sqrt | 0.995 | -0.605 | 0.040 | -0.100 | 0.505 |
| Meta-Llama-3-8B | R2_late | +0.0025 [-0.003, +0.008] | lin | 0.990 | -1.015 | 0.043 | -0.124 | 0.891 |
| Meta-Llama-3-8B-Instruct | R2_early | +0.0040 [-0.002, +0.010] | ln | 0.988 | -0.027 | 0.041 | -0.034 | -0.007 |
| Meta-Llama-3-8B-Instruct | R2_early | +0.0040 [-0.002, +0.010] | sqrt | 0.983 | -0.520 | 0.040 | -0.040 | 0.480 |
| Meta-Llama-3-8B-Instruct | R2_early | +0.0040 [-0.002, +0.010] | lin | 0.973 | -0.900 | 0.073 | -0.054 | 0.846 |
| Meta-Llama-3-8B-Instruct | R2_late | +0.0011 [-0.006, +0.008] | ln | 0.995 | -0.051 | 0.039 | -0.049 | 0.003 |
| Meta-Llama-3-8B-Instruct | R2_late | +0.0011 [-0.006, +0.008] | sqrt | 0.994 | -0.563 | 0.030 | -0.062 | 0.500 |
| Meta-Llama-3-8B-Instruct | R2_late | +0.0011 [-0.006, +0.008] | lin | 0.991 | -1.018 | 0.082 | -0.130 | 0.888 |
| OLMo-2-0425-1B | R2_early | -0.0041 [-0.012, +0.004] | ln | 0.980 | -0.170 | 0.043 | -0.155 | 0.015 |
| OLMo-2-0425-1B | R2_early | -0.0041 [-0.012, +0.004] | sqrt | 0.969 | -0.613 | 0.033 | -0.136 | 0.477 |
| OLMo-2-0425-1B | R2_early | -0.0041 [-0.012, +0.004] | lin | 0.952 | -0.835 | 0.028 | -0.104 | 0.731 |
| OLMo-2-0425-1B | R2_late | +0.0075 [+0.004, +0.011] | ln | 0.988 | 0.001 | 0.031 | 0.009 | 0.007 |
| OLMo-2-0425-1B | R2_late | +0.0075 [+0.004, +0.011] | sqrt | 0.988 | -0.504 | 0.040 | 0.028 | 0.533 |
| OLMo-2-0425-1B | R2_late | +0.0075 [+0.004, +0.011] | lin | 0.983 | -0.766 | 0.042 | 0.019 | 0.785 |
| OLMo-2-1124-7B | R2_early | +0.0194 [+0.013, +0.026] | ln | 0.985 | 0.029 | 0.041 | 0.038 | 0.010 |
| OLMo-2-1124-7B | R2_early | +0.0194 [+0.013, +0.026] | sqrt | 0.986 | -0.533 | 0.040 | -0.026 | 0.507 |
| OLMo-2-1124-7B | R2_early | +0.0194 [+0.013, +0.026] | lin | 0.980 | -0.857 | 0.052 | -0.041 | 0.816 |
| OLMo-2-1124-7B | R2_late | +0.0035 [-0.006, +0.013] | ln | 0.993 | -0.049 | 0.037 | -0.047 | 0.001 |
| OLMo-2-1124-7B | R2_late | +0.0035 [-0.006, +0.013] | sqrt | 0.993 | -0.529 | 0.031 | -0.013 | 0.516 |
| OLMo-2-1124-7B | R2_late | +0.0035 [-0.006, +0.013] | lin | 0.988 | -0.863 | 0.037 | -0.004 | 0.860 |
| OLMo-2-1124-13B | R2_early | +0.0219 [+0.017, +0.027] | ln | 0.982 | -0.017 | 0.033 | -0.005 | 0.012 |
| OLMo-2-1124-13B | R2_early | +0.0219 [+0.017, +0.027] | sqrt | 0.981 | -0.532 | 0.035 | -0.048 | 0.485 |
| OLMo-2-1124-13B | R2_early | +0.0219 [+0.017, +0.027] | lin | 0.975 | -0.855 | 0.053 | -0.032 | 0.824 |
| OLMo-2-1124-13B | R2_late | +0.0013 [-0.008, +0.010] | ln | 0.992 | -0.024 | 0.053 | -0.019 | 0.005 |
| OLMo-2-1124-13B | R2_late | +0.0013 [-0.008, +0.010] | sqrt | 0.994 | -0.528 | 0.046 | -0.021 | 0.507 |
| OLMo-2-1124-13B | R2_late | +0.0013 [-0.008, +0.010] | lin | 0.991 | -0.891 | 0.060 | -0.006 | 0.885 |
| Olmo-3-1125-32B | R2_early | +0.0018 [-0.005, +0.009] | ln | 0.984 | 0.010 | 0.040 | 0.017 | 0.006 |
| Olmo-3-1125-32B | R2_early | +0.0018 [-0.005, +0.009] | sqrt | 0.986 | -0.510 | 0.043 | -0.012 | 0.498 |
| Olmo-3-1125-32B | R2_early | +0.0018 [-0.005, +0.009] | lin | 0.982 | -0.842 | 0.064 | 0.004 | 0.845 |
| Olmo-3-1125-32B | R2_late | +0.0121 [+0.003, +0.021] | ln | 0.992 | 0.020 | 0.038 | 0.023 | 0.003 |
| Olmo-3-1125-32B | R2_late | +0.0121 [+0.003, +0.021] | sqrt | 0.992 | -0.507 | 0.043 | -0.018 | 0.489 |
| Olmo-3-1125-32B | R2_late | +0.0121 [+0.003, +0.021] | lin | 0.987 | -0.885 | 0.057 | -0.014 | 0.871 |
| Olmo-3-1025-7B | R2_early | +0.0023 [-0.010, +0.014] | ln | 0.976 | 0.040 | 0.044 | 0.045 | 0.005 |
| Olmo-3-1025-7B | R2_early | +0.0023 [-0.010, +0.014] | sqrt | 0.969 | -0.517 | 0.039 | -0.008 | 0.509 |
| Olmo-3-1025-7B | R2_early | +0.0023 [-0.010, +0.014] | lin | 0.957 | -0.726 | 0.057 | -0.003 | 0.723 |
| Olmo-3-1025-7B | R2_late | +0.0039 [-0.001, +0.009] | ln | 0.995 | 0.017 | 0.030 | 0.016 | -0.001 |
| Olmo-3-1025-7B | R2_late | +0.0039 [-0.001, +0.009] | sqrt | 0.994 | -0.462 | 0.037 | 0.040 | 0.502 |
| Olmo-3-1025-7B | R2_late | +0.0039 [-0.001, +0.009] | lin | 0.989 | -0.742 | 0.043 | 0.070 | 0.812 |
| Olmo-3-7B-Instruct | R2_early | +0.0162 [+0.006, +0.026] | ln | 0.975 | 0.088 | 0.042 | 0.094 | 0.006 |
| Olmo-3-7B-Instruct | R2_early | +0.0162 [+0.006, +0.026] | sqrt | 0.970 | -0.498 | 0.044 | 0.008 | 0.507 |
| Olmo-3-7B-Instruct | R2_early | +0.0162 [+0.006, +0.026] | lin | 0.960 | -0.795 | 0.073 | -0.063 | 0.732 |
| Olmo-3-7B-Instruct | R2_late | +0.0114 [+0.004, +0.018] | ln | 0.993 | -0.012 | 0.048 | -0.012 | -0.000 |
| Olmo-3-7B-Instruct | R2_late | +0.0114 [+0.004, +0.018] | sqrt | 0.992 | -0.449 | 0.044 | 0.050 | 0.499 |
| Olmo-3-7B-Instruct | R2_late | +0.0114 [+0.004, +0.018] | lin | 0.988 | -0.787 | 0.081 | 0.052 | 0.839 |
| pythia-160m | R2_early | -0.0055 [-0.008, -0.003] | ln | 0.957 | -0.046 | 0.040 | -0.054 | -0.008 |
| pythia-160m | R2_early | -0.0055 [-0.008, -0.003] | sqrt | 0.949 | -0.533 | 0.034 | -0.064 | 0.469 |
| pythia-160m | R2_early | -0.0055 [-0.008, -0.003] | lin | 0.931 | -0.768 | 0.034 | -0.045 | 0.723 |
| pythia-160m | R2_late | -0.0050 [-0.012, +0.002] | ln | 0.984 | -0.117 | 0.050 | -0.124 | -0.008 |
| pythia-160m | R2_late | -0.0050 [-0.012, +0.002] | sqrt | 0.984 | -0.592 | 0.027 | -0.127 | 0.465 |
| pythia-160m | R2_late | -0.0050 [-0.012, +0.002] | lin | 0.976 | -0.888 | 0.025 | -0.110 | 0.778 |
| pythia-410m | R2_early | -0.0014 [-0.005, +0.002] | ln | 0.960 | -0.103 | 0.027 | -0.106 | -0.003 |
| pythia-410m | R2_early | -0.0014 [-0.005, +0.002] | sqrt | 0.962 | -0.581 | 0.020 | -0.133 | 0.448 |
| pythia-410m | R2_early | -0.0014 [-0.005, +0.002] | lin | 0.947 | -0.791 | 0.015 | -0.101 | 0.690 |
| pythia-410m | R2_late | -0.0152 [-0.021, -0.009] | ln | 0.991 | -0.198 | 0.043 | -0.203 | -0.005 |
| pythia-410m | R2_late | -0.0152 [-0.021, -0.009] | sqrt | 0.990 | -0.669 | 0.041 | -0.194 | 0.474 |
| pythia-410m | R2_late | -0.0152 [-0.021, -0.009] | lin | 0.986 | -0.988 | 0.044 | -0.147 | 0.842 |
| pythia-1b | R2_early | -0.0007 [-0.005, +0.004] | ln | 0.972 | -0.168 | 0.048 | -0.167 | 0.001 |
| pythia-1b | R2_early | -0.0007 [-0.005, +0.004] | sqrt | 0.977 | -0.648 | 0.041 | -0.177 | 0.471 |
| pythia-1b | R2_early | -0.0007 [-0.005, +0.004] | lin | 0.970 | -0.886 | 0.036 | -0.148 | 0.738 |
| pythia-1b | R2_late | +0.0020 [-0.007, +0.011] | ln | 0.991 | -0.067 | 0.030 | -0.077 | -0.010 |
| pythia-1b | R2_late | +0.0020 [-0.007, +0.011] | sqrt | 0.993 | -0.682 | 0.030 | -0.213 | 0.469 |
| pythia-1b | R2_late | +0.0020 [-0.007, +0.011] | lin | 0.990 | -1.086 | 0.041 | -0.229 | 0.856 |
| pythia-2.8b | R2_early | -0.0016 [-0.002, -0.001] | ln | 0.979 | -0.105 | 0.032 | -0.085 | 0.019 |
| pythia-2.8b | R2_early | -0.0016 [-0.002, -0.001] | sqrt | 0.983 | -0.552 | 0.030 | -0.043 | 0.509 |
| pythia-2.8b | R2_early | -0.0016 [-0.002, -0.001] | lin | 0.978 | -0.813 | 0.029 | -0.014 | 0.798 |
| pythia-2.8b | R2_late | +0.0018 [-0.003, +0.007] | ln | 0.993 | 0.003 | 0.040 | -0.002 | -0.005 |
| pythia-2.8b | R2_late | +0.0018 [-0.003, +0.007] | sqrt | 0.994 | -0.537 | 0.041 | -0.060 | 0.476 |
| pythia-2.8b | R2_late | +0.0018 [-0.003, +0.007] | lin | 0.992 | -0.970 | 0.045 | -0.057 | 0.913 |
| pythia-6.9b | R2_early | +0.0072 [+0.003, +0.011] | ln | 0.980 | -0.061 | 0.040 | -0.058 | 0.002 |
| pythia-6.9b | R2_early | +0.0072 [+0.003, +0.011] | sqrt | 0.982 | -0.519 | 0.042 | -0.055 | 0.465 |
| pythia-6.9b | R2_early | +0.0072 [+0.003, +0.011] | lin | 0.976 | -0.821 | 0.043 | -0.018 | 0.803 |
| pythia-6.9b | R2_late | +0.0052 [-0.003, +0.014] | ln | 0.995 | 0.127 | 0.042 | 0.125 | -0.001 |
| pythia-6.9b | R2_late | +0.0052 [-0.003, +0.014] | sqrt | 0.997 | -0.487 | 0.035 | -0.007 | 0.480 |
| pythia-6.9b | R2_late | +0.0052 [-0.003, +0.014] | lin | 0.996 | -0.901 | 0.039 | 0.000 | 0.901 |
| pythia-12b | R2_early | -0.0093 [-0.015, -0.004] | ln | 0.980 | -0.110 | 0.041 | -0.109 | 0.000 |
| pythia-12b | R2_early | -0.0093 [-0.015, -0.004] | sqrt | 0.983 | -0.585 | 0.044 | -0.099 | 0.487 |
| pythia-12b | R2_early | -0.0093 [-0.015, -0.004] | lin | 0.979 | -0.911 | 0.054 | -0.077 | 0.834 |
| pythia-12b | R2_late | +0.0004 [-0.008, +0.009] | ln | 0.996 | -0.012 | 0.036 | -0.014 | -0.002 |
| pythia-12b | R2_late | +0.0004 [-0.008, +0.009] | sqrt | 0.996 | -0.504 | 0.034 | -0.031 | 0.474 |
| pythia-12b | R2_late | +0.0004 [-0.008, +0.009] | lin | 0.994 | -0.841 | 0.046 | 0.080 | 0.921 |
| granite-4.1-3b-base | R2_early | -0.0036 [-0.009, +0.001] | ln | 0.980 | -0.110 | 0.030 | -0.111 | -0.002 |
| granite-4.1-3b-base | R2_early | -0.0036 [-0.009, +0.001] | sqrt | 0.973 | -0.634 | 0.032 | -0.134 | 0.500 |
| granite-4.1-3b-base | R2_early | -0.0036 [-0.009, +0.001] | lin | 0.957 | -0.881 | 0.032 | -0.125 | 0.756 |
| granite-4.1-3b-base | R2_late | -0.0064 [-0.013, +0.001] | ln | 0.994 | -0.058 | 0.037 | -0.052 | 0.006 |
| granite-4.1-3b-base | R2_late | -0.0064 [-0.013, +0.001] | sqrt | 0.991 | -0.594 | 0.036 | -0.076 | 0.518 |
| granite-4.1-3b-base | R2_late | -0.0064 [-0.013, +0.001] | lin | 0.984 | -0.942 | 0.037 | -0.090 | 0.852 |
| granite-4.1-8b-base | R2_early | -0.0035 [-0.006, -0.001] | ln | 0.972 | -0.030 | 0.016 | -0.042 | -0.012 |
| granite-4.1-8b-base | R2_early | -0.0035 [-0.006, -0.001] | sqrt | 0.953 | -0.489 | 0.022 | -0.017 | 0.472 |
| granite-4.1-8b-base | R2_early | -0.0035 [-0.006, -0.001] | lin | 0.935 | -0.750 | 0.026 | -0.005 | 0.745 |
| granite-4.1-8b-base | R2_late | -0.0057 [-0.013, +0.002] | ln | 0.992 | -0.055 | 0.032 | -0.054 | 0.000 |
| granite-4.1-8b-base | R2_late | -0.0057 [-0.013, +0.002] | sqrt | 0.992 | -0.545 | 0.031 | -0.044 | 0.502 |
| granite-4.1-8b-base | R2_late | -0.0057 [-0.013, +0.002] | lin | 0.988 | -0.881 | 0.044 | -0.014 | 0.867 |
| granite-4.1-30b-base | R2_early | +0.0027 [-0.000, +0.006] | ln | 0.905 | -0.101 | 0.007 | -0.026 | 0.075 |
| granite-4.1-30b-base | R2_early | +0.0027 [-0.000, +0.006] | sqrt | 0.924 | -0.548 | 0.019 | -0.008 | 0.540 |
| granite-4.1-30b-base | R2_early | +0.0027 [-0.000, +0.006] | lin | 0.914 | -0.698 | 0.019 | 0.005 | 0.703 |
| granite-4.1-30b-base | R2_late | +0.0019 [-0.011, +0.015] | ln | 0.990 | -0.048 | 0.044 | -0.044 | 0.004 |
| granite-4.1-30b-base | R2_late | +0.0019 [-0.011, +0.015] | sqrt | 0.991 | -0.586 | 0.047 | -0.068 | 0.518 |
| granite-4.1-30b-base | R2_late | +0.0019 [-0.011, +0.015] | lin | 0.986 | -0.909 | 0.065 | -0.031 | 0.878 |
| Phi-4-mini-instruct | R2_early | +0.0051 [-0.001, +0.012] | ln | 0.978 | -0.062 | 0.044 | -0.047 | 0.014 |
| Phi-4-mini-instruct | R2_early | +0.0051 [-0.001, +0.012] | sqrt | 0.989 | -0.489 | 0.029 | -0.006 | 0.484 |
| Phi-4-mini-instruct | R2_early | +0.0051 [-0.001, +0.012] | lin | 0.989 | -0.768 | 0.041 | 0.051 | 0.819 |
| Phi-4-mini-instruct | R2_late | +0.0065 [+0.001, +0.012] | ln | 0.993 | -0.046 | 0.045 | -0.045 | 0.001 |
| Phi-4-mini-instruct | R2_late | +0.0065 [+0.001, +0.012] | sqrt | 0.992 | -0.499 | 0.017 | -0.007 | 0.491 |
| Phi-4-mini-instruct | R2_late | +0.0065 [+0.001, +0.012] | lin | 0.987 | -0.868 | 0.026 | -0.010 | 0.858 |
| phi-4 | R2_early | -0.0037 [-0.006, -0.001] | ln | 0.981 | -0.065 | 0.040 | -0.049 | 0.016 |
| phi-4 | R2_early | -0.0037 [-0.006, -0.001] | sqrt | 0.986 | -0.511 | 0.018 | -0.023 | 0.488 |
| phi-4 | R2_early | -0.0037 [-0.006, -0.001] | lin | 0.984 | -0.872 | 0.033 | -0.037 | 0.835 |
| phi-4 | R2_late | +0.0005 [-0.004, +0.005] | ln | 0.996 | 0.134 | 0.075 | 0.136 | 0.002 |
| phi-4 | R2_late | +0.0005 [-0.004, +0.005] | sqrt | 0.996 | -0.501 | 0.068 | 0.007 | 0.507 |
| phi-4 | R2_late | +0.0005 [-0.004, +0.005] | lin | 0.994 | -0.939 | 0.069 | -0.074 | 0.866 |
| Qwen2.5-0.5B | R2_early | -0.0009 [-0.005, +0.003] | ln | 0.768 | no axis |  |  |  |
| Qwen2.5-0.5B | R2_early | -0.0009 [-0.005, +0.003] | sqrt | 0.749 | no axis |  |  |  |
| Qwen2.5-0.5B | R2_early | -0.0009 [-0.005, +0.003] | lin | 0.748 | no axis |  |  |  |
| Qwen2.5-0.5B | R2_late | +0.0032 [-0.003, +0.010] | ln | 0.991 | -0.044 | 0.019 | -0.053 | -0.009 |
| Qwen2.5-0.5B | R2_late | +0.0032 [-0.003, +0.010] | sqrt | 0.986 | -0.467 | 0.021 | -0.021 | 0.446 |
| Qwen2.5-0.5B | R2_late | +0.0032 [-0.003, +0.010] | lin | 0.976 | -0.679 | 0.054 | -0.001 | 0.678 |
| Qwen2.5-1.5B | R2_early | -0.0070 [-0.012, -0.002] | ln | 0.871 | no axis |  |  |  |
| Qwen2.5-1.5B | R2_early | -0.0070 [-0.012, -0.002] | sqrt | 0.828 | no axis |  |  |  |
| Qwen2.5-1.5B | R2_early | -0.0070 [-0.012, -0.002] | lin | 0.803 | no axis |  |  |  |
| Qwen2.5-1.5B | R2_late | -0.0059 [-0.022, +0.010] | ln | 0.989 | -0.125 | 0.032 | -0.129 | -0.004 |
| Qwen2.5-1.5B | R2_late | -0.0059 [-0.022, +0.010] | sqrt | 0.971 | -0.508 | 0.026 | -0.034 | 0.473 |
| Qwen2.5-1.5B | R2_late | -0.0059 [-0.022, +0.010] | lin | 0.950 | -0.880 | 0.089 | -0.013 | 0.868 |
| Qwen2.5-3B | R2_early | -0.0132 [-0.020, -0.007] | ln | 0.896 | no axis |  |  |  |
| Qwen2.5-3B | R2_early | -0.0132 [-0.020, -0.007] | sqrt | 0.805 | no axis |  |  |  |
| Qwen2.5-3B | R2_early | -0.0132 [-0.020, -0.007] | lin | 0.769 | no axis |  |  |  |
| Qwen2.5-3B | R2_late | +0.0057 [-0.008, +0.019] | ln | 0.993 | -0.065 | 0.028 | -0.065 | 0.000 |
| Qwen2.5-3B | R2_late | +0.0057 [-0.008, +0.019] | sqrt | 0.990 | -0.517 | 0.026 | -0.029 | 0.488 |
| Qwen2.5-3B | R2_late | +0.0057 [-0.008, +0.019] | lin | 0.984 | -0.898 | 0.064 | -0.042 | 0.857 |
| Qwen2.5-14B | R2_early | +0.0049 [-0.002, +0.012] | ln | 0.985 | 0.016 | 0.022 | 0.015 | -0.001 |
| Qwen2.5-14B | R2_early | +0.0049 [-0.002, +0.012] | sqrt | 0.881 | no axis |  |  |  |
| Qwen2.5-14B | R2_early | +0.0049 [-0.002, +0.012] | lin | 0.818 | no axis |  |  |  |
| Qwen2.5-14B | R2_late | +0.0207 [+0.008, +0.033] | ln | 0.994 | -0.028 | 0.053 | -0.031 | -0.003 |
| Qwen2.5-14B | R2_late | +0.0207 [+0.008, +0.033] | sqrt | 0.993 | -0.484 | 0.041 | 0.001 | 0.485 |
| Qwen2.5-14B | R2_late | +0.0207 [+0.008, +0.033] | lin | 0.989 | -0.915 | 0.070 | 0.013 | 0.928 |
| Qwen2.5-32B | R2_early | +0.0056 [-0.000, +0.011] | ln | 0.979 | 0.004 | 0.025 | 0.003 | -0.000 |
| Qwen2.5-32B | R2_early | +0.0056 [-0.000, +0.011] | sqrt | 0.880 | no axis |  |  |  |
| Qwen2.5-32B | R2_early | +0.0056 [-0.000, +0.011] | lin | 0.825 | no axis |  |  |  |
| Qwen2.5-32B | R2_late | +0.0263 [+0.016, +0.036] | ln | 0.995 | -0.003 | 0.054 | -0.005 | -0.002 |
| Qwen2.5-32B | R2_late | +0.0263 [+0.016, +0.036] | sqrt | 0.995 | -0.468 | 0.043 | 0.032 | 0.500 |
| Qwen2.5-32B | R2_late | +0.0263 [+0.016, +0.036] | lin | 0.993 | -0.853 | 0.049 | 0.060 | 0.913 |
| Qwen2.5-7B-Instruct | R2_early | +0.0094 [-0.003, +0.022] | ln | 0.874 | no axis |  |  |  |
| Qwen2.5-7B-Instruct | R2_early | +0.0094 [-0.003, +0.022] | sqrt | 0.833 | no axis |  |  |  |
| Qwen2.5-7B-Instruct | R2_early | +0.0094 [-0.003, +0.022] | lin | 0.810 | no axis |  |  |  |
| Qwen2.5-7B-Instruct | R2_late | +0.0176 [+0.004, +0.031] | ln | 0.992 | -0.054 | 0.048 | -0.055 | -0.001 |
| Qwen2.5-7B-Instruct | R2_late | +0.0176 [+0.004, +0.031] | sqrt | 0.993 | -0.510 | 0.041 | -0.018 | 0.493 |
| Qwen2.5-7B-Instruct | R2_late | +0.0176 [+0.004, +0.031] | lin | 0.989 | -0.910 | 0.042 | -0.010 | 0.900 |
| Falcon3-1B-Base | R2_early | -0.0170 [-0.023, -0.011] | ln | 0.829 | no axis |  |  |  |
| Falcon3-1B-Base | R2_early | -0.0170 [-0.023, -0.011] | sqrt | 0.775 | no axis |  |  |  |
| Falcon3-1B-Base | R2_early | -0.0170 [-0.023, -0.011] | lin | 0.734 | no axis |  |  |  |
| Falcon3-1B-Base | R2_late | +0.0056 [+0.002, +0.010] | ln | 0.986 | -0.063 | 0.057 | -0.066 | -0.004 |
| Falcon3-1B-Base | R2_late | +0.0056 [+0.002, +0.010] | sqrt | 0.978 | -0.443 | 0.050 | 0.025 | 0.468 |
| Falcon3-1B-Base | R2_late | +0.0056 [+0.002, +0.010] | lin | 0.965 | -0.835 | 0.074 | 0.039 | 0.874 |
| Falcon3-3B-Base | R2_early | -0.0102 [-0.016, -0.005] | ln | 0.846 | no axis |  |  |  |
| Falcon3-3B-Base | R2_early | -0.0102 [-0.016, -0.005] | sqrt | 0.804 | no axis |  |  |  |
| Falcon3-3B-Base | R2_early | -0.0102 [-0.016, -0.005] | lin | 0.781 | no axis |  |  |  |
| Falcon3-3B-Base | R2_late | -0.0000 [-0.004, +0.004] | ln | 0.994 | -0.094 | 0.039 | -0.100 | -0.006 |
| Falcon3-3B-Base | R2_late | -0.0000 [-0.004, +0.004] | sqrt | 0.990 | -0.531 | 0.040 | -0.052 | 0.479 |
| Falcon3-3B-Base | R2_late | -0.0000 [-0.004, +0.004] | lin | 0.982 | -0.930 | 0.050 | -0.049 | 0.881 |
| Falcon3-7B-Base | R2_early | -0.0073 [-0.017, +0.002] | ln | 0.829 | no axis |  |  |  |
| Falcon3-7B-Base | R2_early | -0.0073 [-0.017, +0.002] | sqrt | 0.808 | no axis |  |  |  |
| Falcon3-7B-Base | R2_early | -0.0073 [-0.017, +0.002] | lin | 0.790 | no axis |  |  |  |
| Falcon3-7B-Base | R2_late | +0.0015 [-0.003, +0.006] | ln | 0.990 | -0.142 | 0.040 | -0.146 | -0.004 |
| Falcon3-7B-Base | R2_late | +0.0015 [-0.003, +0.006] | sqrt | 0.988 | -0.571 | 0.042 | -0.075 | 0.496 |
| Falcon3-7B-Base | R2_late | +0.0015 [-0.003, +0.006] | lin | 0.984 | -0.915 | 0.041 | -0.037 | 0.878 |
| Falcon3-10B-Base | R2_early | +0.0004 [-0.006, +0.007] | ln | 0.838 | no axis |  |  |  |
| Falcon3-10B-Base | R2_early | +0.0004 [-0.006, +0.007] | sqrt | 0.803 | no axis |  |  |  |
| Falcon3-10B-Base | R2_early | +0.0004 [-0.006, +0.007] | lin | 0.791 | no axis |  |  |  |
| Falcon3-10B-Base | R2_late | +0.0081 [+0.004, +0.012] | ln | 0.986 | -0.129 | 0.048 | -0.126 | 0.003 |
| Falcon3-10B-Base | R2_late | +0.0081 [+0.004, +0.012] | sqrt | 0.982 | -0.574 | 0.042 | -0.071 | 0.503 |
| Falcon3-10B-Base | R2_late | +0.0081 [+0.004, +0.012] | lin | 0.976 | -0.949 | 0.042 | -0.052 | 0.898 |

## 8. H-S6 (descriptive): digit-split vs single-token S_round / t_H

- Falcon3: n = 4, median S_round 0.20, median t_H 4.89
- Granite: n = 3, median S_round 0.28, median t_H 2.65
- Llama: n = 6, median S_round 0.32, median t_H 3.62
- OLMo: n = 6, median S_round 0.31, median t_H 3.43
- Phi-4: n = 2, median S_round 0.30, median t_H 1.84
- Pythia: n = 6, median S_round 0.08, median t_H 1.56
- Qwen: n = 7, median S_round 0.17, median t_H 5.86
- Two-sided Mann-Whitney, digit-split models (Qwen2.5, Falcon3; descriptive, no claim) vs new G999 Tier-1 models (Pythia left out): S_round: U = 11.0, p = 0.002 (n = 10 vs 11); tH: U = 88.0, p = 0.022 (n = 10 vs 11)
- Qwen2.5 and Falcon3 are separate digit-split families; family and tokenization remain confounded within each, and Falcon3's 1B/3B/10B derive from the 7B (plan 2.3c).
