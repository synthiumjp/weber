# Re-analysis of the M3 categorical-perception centroids (arXiv 2603.28258)

Centroids only (rsa_centroids = carriers 4-7, b0_centroids = carriers 0-3), no model runs, read-only on <REPO_ROOT>. Scripts: `common.py`, `b_audit.py`, `run_cells.py`, `summarise.py` (run in that order, with `-I`). Full tables for every model and condition are in `tables.md` and the CSVs. Per-layer contrast plots are `E_contrast_*.svg` (hand-written SVG; matplotlib is not installed). Permutations: 2000, seed fixed, so the smallest reportable p is 1/2001 = 0.0005. Note that decade_10 has 17 items (4..20), decade_100 has 13, the controls and temp_control 9, nonce 17, temp_hotcold 18.

## A. What reproduced

Everything. I re-implemented the paper's path (cosine RDM on rsa_centroids per layer, Spearman against log and CP-additive with lambda = 1, mean over `range(lo, hi)` of the model's primary layers). For decade_10, control_15 and both nonce conditions the stored per-layer rho vectors match mine to machine precision (max abs difference 0.0). For decade_100, control_150 and both temp conditions the stored summary "CP advantage" (4 dp) matches in all 24 cells. Temp and nonce use the pre-computed RDMs in the stimulus files, as the original runners do (temp lambda is the stimulus file's 33.7 on a linear scale, not 1). Positions files: zero token-position mismatches in every file. Llama-3 reads one token per number (including 100 and 101, and the digits after "-" in temperatures). The four digit-split models read the last digit token ("0" for 100, "1" for 101), and the relative token offset equals the digit-count difference in every case.

## B. Design confound audit

| condition | category (boundary) | digits | round items (x10) | tokens read per model | last token read |
|---|---|---|---|---|---|
| decade_10 (4..20) | <10 vs >=10 | 1 vs 2 | 10, 20 | digit-split: 1 vs 2; Llama: 1 | last digit (Llama: whole number) |
| control_15 (11..19) | <15 vs >=15 | all 2 | none | all 2 (Llama 1) | last digit |
| decade_100 (70,80,90,95,98,99 / 100,101,102,105,110,120,130) | <100 vs >=100 | 2 vs 3 | 70,80,90,100,110,120,130 | digit-split: 2 vs 3; Llama: 1 | "0" for 70,80,90,100,110,120,130; 5,8,9 / 1,2,5 otherwise |
| control_150 (130..170 step 5) | <150 vs >=150 | all 3 | 130,140,150,160,170 | constant | last digit (0 or 5) |
| temp_hotcold (-20..100) | <22 vs >=22 | 1-3 (+ sign) | many | digit-split offsets mixed | last digit |
| temp_control (35..51 odd) | <43 vs >=43 | all 2 | none | constant | last digit (odd) |
| nonce_ordered / no_order | rank <7 vs >=7 | n/a (words) | n/a | see below | last sub-word |

Exact RDM correlations (identical for all six models unless stated):
- Category RDM vs digit-length RDM: identical (phi = 1.000, all 66 of 136 and 42 of 78 pairs) for decade_10 and decade_100, as you expected. For the four digit-split models the category RDM is also identical to the token-count-difference RDM. For Llama-3 the token count is constant, so the category equals digit length only as a string property.
- Category vs "same last-digit token": phi = +0.173 (decade_10) and +0.066 (decade_100), and +0.125 / +0.316 / +0.069 in control_150 / temp_control / temp_hotcold. For digit-split models the token read equals the last digit character in all cases, so this is the same RDM as the last-digit-string RDM that I used for Llama-3 (reported as the same predictor, since Llama never has a single-digit token to compare).
- Category vs round-count RDM: -0.118 (decade_10), -0.009 (decade_100). Category vs |dlog|: 0.71 and 0.30. Category vs |dn|: 0.63 and 0.30.
- In control_15 and temp_control there is no length change (phi undefined) and round count is constant (zero). In control_15 every pair has different last digits, so those two predictors drop out as constants.
- Not in your list but important: in nonce_ordered the extraction reads the FIRST occurrence of the nonce word, which is in the ordering preamble, not in the carrier sentence (`text.find`). The token position is the same for all 8 carriers and rises monotonically with rank (Spearman 0.996 between |dposition| and |drank|). So a and b are identical (cosine 1.0000 for every model), the "carrier sets" are not disjoint, d2_cv there is not cross-validated, and the RSA reflects absolute prompt position as well as any learned order.

## C. Cross-validated distances

Spearman is invariant to the per-layer positive rescaling, so the "cosine-like" normalised d2_cv gives exactly the same rho as raw d2_cv; the normalisation matters only for averaging layers (D, E). Split-half reliability (a-RDM vs b-RDM, primary-layer mean) is high everywhere: 0.81-0.99 for decade_100, 0.95-0.98 for decade_10, 0.82-0.99 for control_150, 0.87-0.96 for control_15, 0.90-0.99 temp (0.88-0.96 nonce_no_order). The d2_cv RDMs are therefore not noise-limited, and cv distances do not remove the effect:

| condition | cosine CP-minus-log rho (6 models) | d2_cv CP-minus-log rho | layers with CP > log |
|---|---|---|---|
| decade_10 | +0.023 to +0.087 | +0.015 to +0.080 | 15-19 of 15-23 or all |
| decade_100 | +0.162 to +0.475 | +0.087 to +0.458 | all layers, all models |
| control_15 | -0.033 to -0.068 | -0.029 to -0.064 | 0-3 of 17-23 |
| control_150 | +0.012 to +0.042 | +0.005 to +0.049 | 14-18 of 15-23 or all |
| nonce_ordered | +0.004 to +0.017 | +0.005 to +0.015 | mostly all (see caveat B) |
| nonce_no_order | -0.023 to +0.004 | -0.020 to +0.006 | 0-7 (gemma 21) |
| temp_hotcold | -0.009 to -0.069 | -0.021 to -0.084 | 0-1 |
| temp_control | -0.054 to -0.065 | -0.055 to -0.069 | 0 |

The decade_100 advantage shrinks by 24-46% in five models (gemma2 0.279 to 0.175, Llama-3 0.305/0.319 to 0.185/0.183, qwen25 0.162 to 0.087; mistral 0.267 to 0.204; phi35 barely changes, 0.475 to 0.458), so part of the cosine advantage was carrier-noise or norm related. Note the log RDM itself fits decade_100 badly (d2_cv rho with log is 0.01-0.40), so the CP advantage there is mostly a step-function fit rather than a good absolute fit.

## D. Competing RDM models (primary-layer-mean normalised d2_cv, items permuted)

Predictors (standardised): |dlog|, different category, different last digit/token, round count, |dn|. Category is identical to length in decade conditions, so "length" is not entered separately. For temp_hotcold, where length varies independently of category, digit-length is added. No design matrix was rank deficient. Constant columns were dropped explicitly (control_15: last digit and round count; temp_control: round count). VIFs (identical across models) are large for |dlog| and |dn|: 9.4 / 8.1 in decade_10, 30.9 / 31.4 in decade_100 and 191 / 186 in control_150, so those two coefficients are not individually interpretable. Category VIF is 2.0 and 1.2, last digit 1.1 and 2.5, round count 1.1 and 3.3.

Primary-layer-mean fits, decade_100 (13 items, 78 pairs):

| model | R2 | beta cat | beta last digit | beta round | unique R2 cat | partial R2 cat | unique R2 last digit | p cat (Mantel) |
|---|---|---|---|---|---|---|---|---|
| gemma2 | 0.61 | +0.110 | +0.315 | +0.108 | 0.097 | 0.20 | 0.367 | 0.017 |
| llama3-base | 0.72 | +0.138 | +0.227 | +0.099 | 0.227 | 0.45 | 0.285 | 0.004 |
| llama3-inst | 0.73 | +0.127 | +0.211 | +0.095 | 0.228 | 0.46 | 0.295 | 0.004 |
| mistral | 0.59 | +0.137 | +0.356 | +0.134 | 0.113 | 0.22 | 0.357 | 0.0125 |
| phi35 | 0.73 | +0.373 | +0.200 | +0.051 | 0.521 | 0.66 | 0.070 | 0.0005 |
| qwen25 | 0.69 | +0.068 | +0.302 | +0.107 | 0.049 | 0.14 | 0.451 | 0.050 |

decade_10 (17 items, 136 pairs): R2 0.65-0.90; category beta +0.085 to +0.255 (positive in all models and in 100% of primary layers); unique R2 for category 0.052-0.263; Mantel p 0.0005-0.020; last-digit beta only +0.06 to +0.14. In decade_100 the last-digit/token term is the largest single predictor in five models (unique R2 0.29-0.45), the category term is the second and is positive in every model and every layer, and it is not eliminated by last-digit, roundness, log or linear distance. Because category = length here, this is an effect of "different digit length/category" that cannot be split further. The category-label permutation (shuffling which items are in which group, other predictors fixed) gives p of 0.0005-0.0015, but I do not rely on it: any smooth non-linearity in distance beats a random split, so it is anti-conservative. The Mantel-style response permutation is the one reported. Even so, with 13 items a p of 0.05 (qwen25) is borderline and the dominant last-digit term makes the category coefficient depend on how that nuisance structure is specified.

## E. Round-matched boundary contrast

decade_100 (primary-layer mean, normalised d2_cv; 1.0 is the average pair):

| model | d(98,99) | d(99,100) | d(100,101) | d(101,102) | d(99,101) | c_100 | layers c>0 | a-only/b-only sign agreement |
|---|---|---|---|---|---|---|---|---|
| gemma2 | 0.61 | 1.16 | 1.02 | 0.43 | 1.05 | +0.144 | 23/23 | 0.57 |
| llama3-base | 0.44 | 0.97 | 0.83 | 0.39 | 0.99 | +0.139 | 17/17 | 1.00 |
| llama3-inst | 0.45 | 0.99 | 0.83 | 0.42 | 0.95 | +0.167 | 17/17 | 1.00 |
| mistral | 0.72 | 1.38 | 1.12 | 0.52 | 1.29 | +0.265 | 17/17 | 1.00 |
| phi35 | 0.53 | 1.72 | 0.49 | 0.48 | 1.83 | +1.234 | 17/17 | 1.00 |
| qwen25 | 0.64 | 1.02 | 0.97 | 0.54 | 0.93 | +0.045 | 11/15 | 0.67 |

c_100 is positive in all six models (the pair that crosses the boundary is the larger), but the ratio d(99,100)/d(100,101) is only 1.05-1.24 in five models (3.5 in phi35) against 1.02 under the log model, and in gemma2 and qwen25 the a-only versus b-only halves disagree in sign in a large share of layers (0.57 and 0.67 agreement). More informative is the structure around 100. Both pairs that contain 100 are about twice the size of the non-100 adjacent steps (d(99,100)/mean(d(98,99), d(101,102)) = 1.7-2.3 and d(100,101)/same = 1.65-2.0 in all models but phi35), and d(99,101) is about the same size as d(99,100) and d(100,101), i.e. the three points form roughly an equilateral triangle. The jump ratio J = d(99,101) / [d(98,99) + d(101,102)] is 0.79-1.19 (1.81 for phi35) against 2.0 under the log model. A boundary between 99 and 100 would make 100 and 101 close (same category) and 99 and 101 far apart. The data show instead that item 100 is far from both neighbours, symmetrically, which is what a round/odd item (ends in "0", reads token "0" after a different prefix) would do. phi35 is the one model showing an asymmetric pattern consistent with a boundary (d(100,101) = 0.49, no larger than the non-100 steps).

decade_10: c_10 = d(9,10) - d(10,11) is positive in all six models (+0.075 to +0.44; positive in 88-100% of layers; a-only and b-only agree in sign in 93-100% of layers). d(9,10) is the largest of the 16 consecutive pairs in five models (second in phi35), 1.4-2.0 times the mean of the others (log model predicts 0.88). But d(10,11) is also elevated (0.67-0.81, above the others' 0.50-0.71) and d(19,20), a round number inside the 2-digit range with no length change, is 1.18-2.07 times the mean of the other adjacent pairs (gemma2 0.87, equal to d(9,10)=0.87; phi35 1.46 versus 1.11). So the elevation is about the round numbers 10 and 20 (and 100), partly independently of the length change.

Controls with no length change: d(14,15) minus d(15,16) is negative in all six models (-0.009 to -0.12; the boundary pair is not larger), and in control_150 it is negative in five models (phi35 +0.13), with a-only/b-only sign agreement as low as 0.12 in llama3-base. Boundary pair rank in control_150 is 2/8 for Llama-3 and mistral but the halves disagree.

Llama-3 versus digit-split: Llama-3 (no token-count change at 10 or 100) has c_100 +0.14/+0.17 and c_10 +0.14/+0.12, within the range of the digit-split models (+0.05 to +1.23; +0.08 to +0.44). So token count is not required for the contrast. In Llama-3 the category unique R2 at 100 (0.23) is larger than in gemma2, mistral and qwen25 (0.05-0.11) and the last-digit effect is smaller (0.29 vs 0.36-0.45). This is compatible with the string-level digit-length difference in Llama-3 being encoded even without token differences.

## F. Controls

Cosine CP advantage and d2_cv CP advantage in control_15, temp_hotcold and temp_control are negative in all models. The regression category term in control_15 is near zero: beta -0.023 to +0.032, unique R2 0.000-0.037, Mantel p 0.27-0.98 (phi35 has R2 of 0.07, so its RDM is essentially unstructured). control_150: beta -0.010 to +0.085, unique R2 0.000-0.029, Mantel p 0.30-0.96. temp_control: beta -0.007 to -0.039, Mantel p 0.58-0.93. temp_hotcold (category beyond digit length, where length varies independently): beta -0.035 to +0.043, unique R2 0.002-0.017, Mantel p 0.15-0.57. nonce_no_order: beta -0.046 to +0.035, p 0.11-0.85. nonce_ordered: beta +0.013 to +0.109, unique R2 0.003-0.028, p 0.20-0.65, and see the preamble caveat in B. The smallest control p value is 0.11. In no control or non-length condition is there a detectable "different category" term, in any of the 6 models, using the Mantel test. The shuffled-category-label test is nominally significant in a few of these cells (for example temp_hotcold qwen25 and mistral, control_150 mistral), which I treat as the smooth-distance artefact described in D, not as evidence of a category effect.

## Conclusion

Closest to "cannot distinguish with 13 items", leaning towards length. The data do not support "category beyond length/round/last-token". Specifically:
- At 10 and 100, category and digit length are exactly the same RDM, so the paper's decade effect cannot in principle be assigned to category rather than length by any analysis of these data.
- The effect survives cross-validation, and is not removed by regressing out last-token identity, roundness, log or linear distance. It is therefore not a trivial last-token artefact, though last-digit identity is the largest single predictor at 100 in five models and token identity does not need to differ (Llama-3 shows it too).
- Where category changes without any length change (control_15, control_150, temp_control, temp_hotcold, nonce_no_order), no category effect is detectable. With 9 to 18 items this does not exclude a small effect.
- The round-matched contrast at 100 shows that 100 is far from both neighbours, not a boundary between 99 and 100 (five of six models, plus the similar elevation at 10 and 20), so the boundary-specific part of the effect is small (c_100 +0.05 to +0.27 in the five non-phi35 models) and half-split sign agreement is weak in two models.

Limits: centroids only, no per-sentence states, so no carrier-level variance or per-item confidence intervals; 13 items (17 for decade_10), a single pair per contrast, 78 or 136 non-independent pairs so R2 and partial R2 are descriptive; |dlog| and |dn| are nearly collinear (VIF 9 to 190), so only the category, last-digit and round terms are interpretable; the controls have different value ranges and spacing than the decade conditions, so they match only on "no length change"; the Mantel test is against a joint null, p values are floored at 0.0005, and the layer mean treats 15-23 correlated layers as one; nonce_ordered is not cross-validated (a = b).

## Orchestrator verification and correction (2026-11-27)
- **Independently recomputed (own code: `orch_check_contrasts.py`):** c_100, the share of layers with c > 0, d(99,101)/d(99,100), category unique R² at 100, and the pair distances around 100. All match the table above to 2 dp.
- **Correction to E and the conclusion's last bullet.**
  - The 99/100/101 "equilateral triangle" does not show the absence of a boundary. It is what you get from a boundary step plus extra distinctness of item 100.
  - The cleaner test excludes 100: compare boundary-crossing pairs with same-side pairs matched on |Δlog| (≈ 0.030), on Δn = 3, and on having different last digits.
  - Cross pairs are (98,101) and (99,102). Within pairs are (95,98) and (102,105). Script: `orch_check_matched_cross.py`.
  - Cross/within ratio of normalised d²_cv: llama3-base 2.03, llama3-inst 1.88, gemma2 1.81, mistral 2.42, phi35 3.25, qwen25 1.42. Each carrier half alone gives the same ordering (ratios 1.38–3.79). Under log they would be 1.0.
  - So there IS a step at 100 that does not involve item 100. It is present in all 6 models, including Llama-3, where there is no token-count change.
  - Caveats: these are 2 vs 2 pairs, descriptive only, with no p-value. The step equals the digit-length step, so it still cannot be assigned to category rather than length.
- **Revised one-line conclusion:** a real, carrier-robust geometric step at the 2→3-digit boundary exists in all 6 models, on top of the distinctness of 100 itself. It coincides exactly with digit length. No category effect appears where category changes without a length change. That makes it a digit-length (format) step, not evidence for learned categorical perception beyond notation.
