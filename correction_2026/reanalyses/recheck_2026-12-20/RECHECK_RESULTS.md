# RECHECK results, 2026-12-20

All tabulations below are **post hoc and descriptive**. Nothing is pooled over cells for inference, no new model runs, CPU only. Scripts, outputs and copies of the external inputs (read-only, `inputs_external/`, 2.4 MB) are in this folder. Python `-I -B`, one BLAS thread, at most 4 processes.

## Summary

| # | Item | Old number | New number | Match |
|---|---|---|---|---|
| 1a | G6 raw accuracy, Llama-3-8B-Instruct, B1 | 75% at ratio 1.05, 89% at 3.0 | 75.2% and 89.2% (n = 250 per ratio) | Yes, but the rise is **not monotone** (see 1) |
| 1b | G6 fitted curve at ratio 1 | 72% | 71.6% (own fit; stored fit 71.6%) | Yes. An extrapolation below the smallest tested ratio (1.05) |
| 1c | G6 0.20 [0.04, 0.36] | 0.201 [0.039, 0.360] BCa | point 0.2009; my bootstrap 0.202 [0.038, 0.363] percentile, [0.039, 0.363] BCa | Yes |
| 2 | A20 stored power, Llama-3-8B-Instruct, numeral token (R1), late band | not stated ("to be confirmed") | 1.00 at s_ref 0.5, both grids (M555 and G999) | Number found and reproduced |
| 3 | C15 R at 200, 300, 400, 500 | not in summary.json ("about 1.7" from BS) | table below; geometric mean over the 8 other hundreds 1.46 to 1.87 per model, 1.67 across models | "About 1.7" reproduced only as a cross-model average, not per model |
| 4 | C16 Bonferroni count over 11 | 5 of 11 | 5 of 11 (same five models) | Yes. Fragile for one model (margin 3.608 vs 3.571) |
| 5 | C14 step at 10 | 8 of 11 (10 of 10 digit-split) | 8 of 11 (10 of 10), all per-model t values within rounding | Yes on the statistic used. That statistic is not the registered R_w, see 5 |

## 1. G6 (b1_refit)

Files: `g6_original_rerun.out` (original `deeper/sims/impact/b1_refit.py` rerun, **byte-identical** to the stored `b1_refit.out`), `g6_recheck.py`, `g6_recheck.out`, `g6_recheck.json`. Input: `data/weberrepo/results/paradigm_b/llama_instruct/numerical/paradigm_b_raw.json`, task B1, 1500 trials (5 baselines x 6 ratios x 50, 25 with A correct and 25 with B correct). Recomputed "correct" agrees with the stored flag in 1500 of 1500 trials.

What each number is:
- **75% to 89%.** Raw proportion correct at the smallest and largest nominal ratio, baselines pooled, n = 250 each (Wilson 95%: 69.5 to 80.1, and 84.7 to 92.5). Values by ratio: 1.05 .752, 1.10 .724, 1.20 .748, 1.50 .768, 2.0 .828, 3.0 .892. The balance of A-correct and B-correct trials makes the raw and the position-corrected values identical. The 14-point endpoint difference (z 4.1) is one contrast chosen after seeing the data. **The curve is not monotone**: it dips at 1.10 and is flat to 1.20. The preprint's word "monotonic" is not supported by these numbers. "Rose with ratio" is fair only as a net rise over the range, with the rise concentrated at ratios 1.5 to 3.0.
- **Fitted curve, 72% at ratio 1.** The stored model is P(correct) = lapse/2 + (1 - lapse) x Phi((ln ratio - mu)/sigma), fitted to the six pooled position-corrected accuracies (binomial likelihood). My fit: mu -1.015, sigma 1.777, lapse 0, P(ratio = 1) = 0.716. This is the curve extended to ratio 1, outside the tested range (smallest ratio 1.05). At ratio 1 there is no correct answer in principle, so 72% is a property of the functional form, which here has a lower asymptote near 0 rather than the 2AFC floor of 50%. A refit with a 0.5 floor gives the same 71.9% at ratio 1 and WF 0.209 (bootstrap 95% [0.037, 0.386]); so the weak identification does not come from the floor choice. The data have no point below 75%, other than 72.4% at 1.10, so no threshold crossing is bracketed.
- **0.20 [0.04, 0.36].** The ratio at which that fitted curve crosses 75%, minus 1 (WF = 0.2009). Interval: BCa bootstrap in the stored file (10,000 draws, 9,754 kept; the original's acceleration term is a skewness approximation). Mine: 6,000 draws with new seeds (5,854 kept; same exclusion rule 0 < WF < 10), percentile [0.038, 0.363], BCa with jackknife acceleration [0.039, 0.363]. The stored and recomputed intervals agree to the third decimal. Excluded fits: 2.5% (stored, 246 of 10,000) and 2.4% (mine, 146 of 6,000).
- Other stored-output claims, rerun and matching: forced-through-chance logit fit, P(choose A) = 0.282 + 2.525 x signed ln ratio, 75% point at ratio 1.55 (reproduced).
- Not reproduced: the preprint's "delta deviance 7.51, p = .006". A trial-level logistic of correct on ln ratio gives delta deviance 29.8. The preprint model is not specified in the files I read. Not in the draft; flagged only.

Ledger G6's second wording ("Mistral 73% to 82%; digit pairs 98%") is also visible in `b1_refit.out`: Mistral by ratio .732 to .824, digit|digit pairs .976 (Llama) and .988 (Mistral). I did not otherwise re-derive the format tabulation.

Verdict: all three numbers reproduce. "Re-run" condition of ledger G6 is met for the Llama numbers. The draft sentence "accuracy rose with ratio" is true as a net change and false as monotone.

## 2. A20 (stored power)

Files: `a20_recheck.py`, `a20_recheck.out`, `a20_power.json`. Inputs (external machine): `Meta-Llama-3-8B-Instruct_{m555,g999}/{results.json, power5_R1_late.jsonl, placepow5_R1_late.jsonl}` under `sweep_runs/analysis/full/analysis/`.

"Power" here is the detection rate of the frozen v5 rule on K = 50 simulated datasets (B = 24) in which a reference log code with identity share s_ref sits at the fitted noise, at the R1 late-band cell. It is not the power of the data analysis.
- **Stored: 1.00 at s_ref 0.5 on both grids** ("linear-or-nothing (no compressive component detected; power 1.00 >= 0.8 for log identity share <= 0.5)"). I recomputed it from the 50 stored replicates: rule = a_fe > tau_a (M555 0.00368, G999 0.00539) and a_fe >= 0.25 a_ref (a_ref = median of replicate a_fe: 0.01864, 0.01798, matches stored). Result 50/50 on both grids. Stricter variant (CI lower bound above tau_a) also 50/50.
- Other stored s_ref: M555 1.00 (0.75), 0.04 (0.90); G999 0.92 (0.75), 0.00 (0.90). All reproduced. Note the 0.8 threshold is met only up to s_ref 0.75, not 0.9; the sentence "for log identity share <= 0.5" is what was tested.
- Place power (reference place code): 1.00 on both grids, reproduced. Ratio a_fe/a_ref: M555 0.0303 (stored 0.03), G999 -0.0210 (stored -0.02), as in the draft.

Suggested text for the open item: "stored power 1.00 at identity share 0.5 (K = 50)". It is a simulation detection rate at one reference share; give s_ref when quoting it.

## 3. C15 (R at the other round hundreds)

Files: `hs3_recheck.py`, `hs3_recheck.out`, `c15_R_other_hundreds.csv`. Input: external machine, `sweep_runs/analysis/full/hs3/<model>_g999.json` (cell R2/early) and local `summary/summary.json`.

Definition (from `scale_plan/v03/hs3_stats.py`): R_w(r) = mean cross-pair squared distance / mean within-pair squared distance, lag 3, window 8 (cross pairs a = r-3..r-1, within pairs a = r-8..r-4 and r..r+4), on the band-mean cross-validated distance D of the token after the numeral, early band. **Limit:** D is not stored; the stored hs3 files hold ln R_w(r) for every r from 100 up, so the check is re-derived from that vector and is not a recomputation from hidden states. My implementation reproduces the stored R(100), S_round, t_H and p_N for all 11 models to zero difference (it is the same arithmetic on the same stored vector, so it validates the definitions and indexing, not the upstream distances).

R at the round hundreds (G999, R2/early; R(100) in the first column):

| Model | R(100) | R(200) | R(300) | R(400) | R(500) | (R(600) | R(700) | R(800) | R(900)) | geo-mean R over 200..900 |
|---|---|---|---|---|---|---|---|---|---|---|
| Llama-3.2-1B | 2.43 | 1.28 | 1.65 | 1.71 | 1.71 | 1.70 | 1.49 | 1.79 | 1.52 | 1.60 |
| Llama-3.2-3B | 2.41 | 1.50 | 1.81 | 1.70 | 1.97 | 1.72 | 1.82 | 1.91 | 1.83 | 1.78 |
| Llama-3.1-8B | 2.39 | 1.46 | 1.78 | 1.60 | 1.87 | 1.74 | 1.70 | 1.86 | 1.63 | 1.70 |
| Llama-3.1-70B | 2.39 | 1.64 | 1.84 | 1.76 | 2.02 | 1.97 | 1.81 | 2.15 | 1.84 | 1.87 |
| OLMo-2-0425-1B | 2.15 | 1.90 | 1.57 | 1.42 | 1.54 | 1.63 | 1.42 | 1.84 | 1.57 | 1.60 |
| OLMo-2-1124-7B | 2.11 | 1.54 | 1.61 | 1.41 | 1.64 | 1.46 | 1.55 | 1.68 | 1.47 | 1.54 |
| OLMo-2-1124-13B | 2.23 | 1.76 | 1.91 | 1.72 | 1.89 | 1.76 | 1.71 | 1.94 | 1.69 | 1.79 |
| Olmo-3-1125-32B | 2.45 | 1.65 | 1.88 | 1.77 | 1.85 | 1.78 | 1.68 | 2.01 | 1.68 | 1.79 |
| granite-4.1-3b-base | 2.42 | 1.49 | 1.77 | 1.67 | 1.91 | 1.73 | 1.68 | 2.06 | 1.69 | 1.74 |
| granite-4.1-8b-base | 1.92 | 1.27 | 1.52 | 1.33 | 1.49 | 1.52 | 1.47 | 1.74 | 1.35 | 1.46 |
| granite-4.1-30b-base | 1.72 | 1.34 | 2.05 | 1.45 | 1.83 | 0.98 | 1.60 | 1.68 | 1.05 | 1.46 |

- R(100) is the largest of the nine round hundreds in 10 of 11 models; in granite-4.1-30b-base it ranks third (R(300) 2.05 and R(500) 1.83 vs R(100) 1.72). This is the model that fails t_H.
- Range at each other hundred over the 11 models: 200: 1.27 to 1.90; 300: 1.52 to 2.05; 400: 1.33 to 1.77; 500: 1.49 to 2.02.
- "About 1.7": the geometric mean of R over the eight other hundreds is 1.46 to 1.87 per model, mean 1.67 over models (arithmetic version 1.68; median over cells at 200 to 500 is 1.69). So "about 2.4 against about 1.7" holds as a rough cross-model summary; R(100) itself is 1.72 to 2.45, mean 2.24 (the "about 2.4" is the Llama-3 and Olmo-3-32B level, not the 11-model mean). A per-model statement is better.
- Do the other hundreds carry "steps"? R > 1 at 200 to 500 in all 11 models, but R is above 1 at every other hundred in every model, against a stored arbitrary-location geometric mean of 0.97 to 0.985 (so R(h) > 1 says the hundreds sit above generic locations, not that each is a step of the size of the one at 100). Using the stored arbitrary-location set, R(h) exceeds every clean-location value in only 3 (200), 5 (300), 4 (400) and 5 (500) of 11 models, and its empirical p_N <= 0.05 in 8, 11, 9 and 11 of 11. Per-cell values are in the CSV; none of this is pooled or tested.

## 4. C16 (Bonferroni over 11)

Files: `hs3_recheck.py`, `c16_bonferroni.csv`, `hs3_recheck_summary.json`.

Definition: the round-hundreds criterion is t_H = (lnR(100) - mean lnR(h)) / (sd x sqrt(1 + 1/8)), h = 200..900, df 7, one-sided critical value 1.8946 at 0.05. Bonferroni across the 11 tests: one-sided alpha = 0.05/11 = 0.004545, critical t = **3.5705**.

| Model | t_H | one-sided p | p x 11 | above 3.5705 |
|---|---|---|---|---|
| OLMo-2-1124-7B | 4.823 | 0.00096 | 0.011 | yes |
| Olmo-3-1125-32B | 4.411 | 0.00156 | 0.017 | yes |
| Llama-3.1-8B | 3.877 | 0.00304 | 0.033 | yes |
| OLMo-2-1124-13B | 3.719 | 0.00373 | 0.041 | yes |
| Llama-3.2-1B | 3.608 | 0.00433 | 0.048 | yes (margin 0.04) |
| Llama-3.2-3B | 3.459 | 0.00528 | 0.058 | no |
| granite-4.1-3b-base | 3.204 | 0.00749 | 0.082 | no |
| Llama-3.1-70B | 2.735 | 0.01457 | 0.160 | no |
| granite-4.1-8b-base | 2.646 | 0.01656 | 0.182 | no |
| OLMo-2-0425-1B | 2.609 | 0.01748 | 0.192 | no |
| granite-4.1-30b-base | 0.609 | 0.28086 | 1.000 | no |

- **Count: 5 of 11** (Llama-3.2-1B, Llama-3.1-8B, OLMo-2-7B, OLMo-2-13B, Olmo-3-32B). The earlier count is confirmed, including the model list. Uncorrected: 10 of 11. Holm (step-down), same family of 11: 7 of 11 (a different procedure, reported for context only).
- This corrects the t_H component only. The registered criterion has three parts; the empirical p_N (floor 1/676 = 0.0015) is below 0.05/11 in the same 10 models, and the S_round interval is a stored 95% interval that cannot be re-cut at the Bonferroni level from stored output (only 200 bootstrap draws, none stored). So "the criterion is met in 5 of 11 with t_H corrected and p_N, interval left as registered" is the exact wording.
- The critical value is sensitive to what "11 tests" means. A two-sided-equivalent version (alpha/2 per tail at 0.05/11) would have critical value 4.105 and give 2 of 11 (OLMo-2-7B, Olmo-3-32B). The one-sided form matches the registered one-sided criterion; I use it.
- Margin: Llama-3.2-1B passes by 0.04 t units and Llama-3.2-3B (3.46) misses by 0.11, so the count is 5 under this exact definition and is sensitive to the definition of the family and the sidedness (an alternative "5 or 6" is the same spread).

## 5. C14 (the step at 10)

Files: `step10_recheck.py`, `step10_recheck.out`, `c14_step10.csv`. Input: external machine, `sweep_runs/analysis/full/boundary/<model>/boundary_step.json` (21 models, cells R2/early and R2/late).

**Cannot be computed with the registered definition.** R_w(10) (window 8, items 2 to 17) is not stored: the hs3 vector starts at r = 100 and D is not stored. What is stored is the older frozen descriptive statistic (i) c_r = d2(r-1, r) - d2(r, r+1) at r = 10, 20..90, 100, 200..900, and (ii) ratio_r at r = 10, 100, 200..900 only. So the "step at 10" in the earlier count is the t form of statistic (i): (c_10 - mean c_20..90) / (sd x sqrt(1 + 1/8)), df 7, critical 1.8946, uncorrected, post hoc, ad hoc.

- Reproduced (R2/early): **8 of 11 tally models above 1.8946; 10 of 10 Qwen2.5 and Falcon3**. Per-model t: Llama 1B/3B/8B/70B 3.12, 3.22, 6.76, 3.03; OLMo 1B/7B/13B/Olmo-3-32B 6.03, 3.65, 0.97, 1.18; Granite 3B/8B/30B 2.55, 1.98, 1.17. Matches an earlier table to rounding. Both context halves above the critical value: 7 of 11 (granite-4.1-8b, OLMo-13B, Olmo-3-32B and granite-30b fail in at least one half; the 8B granite is borderline at 1.98 and fails in half B, 1.75).
- With Bonferroni over 11 (critical 3.5705, same caveat): 3 of 11.
- R2/late: 4 of 11 above 1.8946 (all Llama; 3 of them in both halves). Not in an earlier table; shown for completeness in the CSV.
- The same statistic (i), applied to the step at 100 against 200..900, is above 1.8946 in only 2 of the 11 tally models. The registered R_w(100) statistic gives 10 of 11. So statistic (i) is a much weaker and noisier statistic than R_w at the same boundary; a "step at 10" on (i) is not comparable with "step at 100" on R_w. The stored ratio statistic (ii) at 10 exceeds the maximum ratio over r = 200..900 in both halves in 1 of 11 tally models (granite-4.1-8b; the only other case in all 21 models is Qwen2.5-0.5B), and ratio(10) is smaller than ratio(100) in every one of the 21 models.
- **How many small numerals support it.** Statistic (i) at r = 10 uses items 9, 10, 11 (two distances); only 9 is a one-digit numeral. Statistic (ii) at 10 uses items 5, 8, 9, 10, 11, 12, 15: three one-digit numerals (5, 8, 9). A registered-style R_w(10) would use items 2 to 17, so at most 8 one-digit numerals (2 to 9) and 8 two-digit ones; the whole one-digit range 1 to 9 has 9 members. The reference set "other round tens" (r = 20..90) is nine boundaries, 8 in the t form.
- **Is the definition meaningful there?** Not on the same footing as at 100: (1) too few items on the low side, with only 9 one-digit numerals the within-class baseline for the left side cannot be built as at 100; (2) the references differ in ln-step (9 to 10 spans ln 1.11 = 0.105, while 19 to 20 spans 0.051 and 89 to 90 spans 0.011), a confound for any distance difference; (3) 10 is a lexically special item (the first two-digit numeral, 10 is also a very frequent token), so a "length step" and a "10 effect" are not separable, the same limit as for the token 100; (4) on statistic (i), c_10 is larger than c_100 in 4 of 11 models (OLMo-1B, OLMo-7B, granite-8b, granite-30b), so the two boundaries are not ordered the same way across models. Suggested sentence: "On an unregistered contrast (statistic (i) at 10 against 20 to 90, post hoc, uncorrected), the t value exceeded the one-sided 0.05 critical value in 8 of 11 models; the registered R_w is not defined for this boundary from stored files, and the support rests on one one-digit numeral (9)."

## Provenance and limits
- Inputs held on another machine were read by `rsync` from `<CONSOLIDATED>/sweep_runs/analysis/full/{hs3,boundary,analysis/Meta-Llama-3-8B-Instruct_*}` (read only, copied into `inputs_external/`). Nothing was run on the Mac; nothing outside this folder was modified.
- Not recomputable from stored files: R_w from hidden states (D and states are on network storage and need the full CVDist pipeline), R_w(10), the Bonferroni level of the S_round interval.
- All counts are per model, one cell each, no pooling; no p < 0.001 is claimed from the four data points in any item.
