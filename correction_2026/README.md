# correction_2026: results and code behind "Psychophysics of Number in Language Models"

This folder holds the results and code behind "Psychophysics of Number in Language Models: Scale, Spread and
Boundaries", a preregistered study of 17 base models. The paper replaces the three preprints in this repository
(arXiv:2603.20642v1, 2603.28258, 2604.04469).
Paper: https://arxiv.org/abs/2603.20642v2. Registrations, the plan for the behavioural experiment and all amendments: OSF
project https://osf.io/u4wp5. Section numbers below are those of the paper.

## Check the numbers

```
python3 -I correction_2026/check_tables.py
```

Standard library only. It recomputes the counts, intervals, slope ranges and prompt counts of Sections 4.1 to 4.3,
Appendices A.1 and A.2 and Tables 2 and 3 from the files in this repository and prints, for each item, the paper value, the
recomputed value and whether they match. It also lists what it cannot recompute. The outcome of every model in Table 2 is
checked against the result file written for that model by the registered analysis.

## Map from paper to files

| Paper | Files |
|---|---|
| 4.1, Tables 1 and 2 (17 models, four places, 1 to 557 and 1 to 999) | `results/sweep/summary.json`, `summary.md`, `forest_hs1_m555.png`, `per_layer_profiles.png`; `results/sweep/outcome_by_model_and_place.csv` (the outcome of each model at the four places, on both ranges); `results/sweep/per_model/` (the full result file of each model) |
| 4.2 (slopes under three readouts) | `results/sweep/summary.json`, key `wf` (also section 7 of `summary.md`); `simulated_constant_spread.md` for the simulated code |
| 4.3 (the step at 100) | `results/sweep/step_at_100.csv` (per model; the last three columns are the unregistered correction for 11 tests); `summary.json`, key `hs3` |
| 4.4 (behavioural experiment) | `results/bisection/<model>/analysis.json`, `analysis.txt`, `position_by_ratio.csv`; `results/bisection/interim_look.json`; code in `code/bisection/` |
| Sweep code as filed (registration of 2026-12-10) | `code/sweep_filed_2026-12-10/` (unpacked archive, see below) |
| A.1 (Weber re-analysis, accuracy by ratio) | `reanalyses/recheck_2026-12-20/` (`g6_recheck.*`, `a20_recheck.*`), `reanalyses/alpha_power/` for the first-preprint data |
| A.2 (categorical perception re-analysis) | `reanalyses/cp_reanalysis/` (`CP_REANALYSIS.md`, tables, scripts, per-cell results) |
| A.3 (scalar variability) | `reanalyses/alpha_power/` (`ALPHA_POWER.md`, simulations, scripts) |
| 4.3 Bonferroni, step at 10 and other round hundreds | `reanalyses/recheck_2026-12-20/` (`c14_step10.csv`, `c15_R_other_hundreds.csv`, `c16_bonferroni.csv`) |
| Appendix B, "Digits that interact" (not registered) | `reanalyses/digit_interaction/` (`PLAN.md`, written before the run; code; `results/all_datasets.jsonl`; `recount.py` recomputes the numbers in the paper) |
| Discussion ("Scale") and Appendix B, ordered digits that interact (not registered) | `reanalyses/digit_interaction_ordered/` (same layout; `recount.py` also prints the models' values that the paper compares with; `run_ordered.py` needs `../digit_interaction/`) |
| 4.1 and 4.3, nine models that split numbers into digits | `results/sweep/digit_splitting_models.csv` (also lists a pilot model, Qwen2.5-7B, that is not one of the nine) |
| Discussion, frequency against size | `code/bisection/stimuli_v2/frequencies.csv` (Pile and Dolma counts) |
| Table 3, decision-task prompts (299 of 300, 2 of 600, 880 of 900) | `m3_pilot/stimuli/m3_discrimination_stimuli.json`, checked by `check_tables.py` |

How the CSV files were made: `outcome_by_model_and_place.csv` lists the outcomes stored in `results/sweep/per_model/`
(only the registered place was a test; the others were tabulated after the results were known). "Token after number" is the position R2 and
"number itself" is R1 in the code; "compressed", "cannot_tell" and "below_criterion" are the three outcomes of
Table 2 (`rule_label` gives the code's own label). `step_at_100.csv` combines `summary.json` (key `hs3`) with the
Bonferroni table in `reanalyses/recheck_2026-12-20/c16_bonferroni.csv`.

## Code

- `code/sweep_filed_2026-12-10/` is the code archive filed with the registration, unpacked unchanged (sweep
  extractor and orchestrator, the analysis of the first study, numeric helpers, stimuli of the first study).
  Extraction ran on a Mac with MLX; analysis on CPU. File hashes are in the registration on OSF.
- Where the current development copies differ from the filed version: of the 73 filed files, one differs,
  `sweep/refcheck/refcheck_compare.py` (one line in the layer-check loop; it only affects a reference check).
  All other filed files are identical. The development folders also hold files that were not part of the
  filed archive (shell wrappers for runs, tests, audit scripts, tiny test configurations); they are not copied.
- `code/bisection/` holds the code for the behavioural experiment (`code/`), its stimulus files (`stimuli_v2/`),
  the frozen scoring rule (`sims_v2/bisect_rule.py` and the list of hashes), and two post hoc scripts
  (`review_20261222/`). Of the simulation files of `sims_v2/`, only the scoring rule is copied.
- Comments or paths in the filed code may mention the machines it ran on. They are left as filed, so that the
  hashes in the registration still verify.

## Reanalyses

`reanalyses/` has the scripts and outputs the paper relies on. Several scripts read inputs from outside this
repository (hidden states from the first two preprints, per-model sweep files); their paths are replaced by
placeholders such as `<REPO_ROOT>` and `<CONSOLIDATED>`, so the scripts are for reading, not for running as they
stand. The small input copies used by `recheck_2026-12-20/` are not included; their outputs are.

## Not included, and why

- Model weights and per-token hidden states: some licences restrict redistribution, and the files are very large.
  Only code and aggregate results are published. Hidden states can be regenerated with the code.
- Per-model files behind the slopes (4.2) and the step (4.3); their values are in `summary.json`. The first
  attempt at pythia-6.9b in the behavioural experiment, which stopped with a technical fault and was rerun
  (`pythia-6.9b__rerun1` is the run that counts).
- Logs of runs.

## Models and licences

From the filed registration (read 2026-12-09; not legal advice). Weights were fetched unauthenticated at the
revisions shown (first 10 characters; full commit hashes in `code/sweep_filed_2026-12-10/sweep/pins.json` and
the registration). The Llama models were taken from byte-identical mirrors of the official repositories.
No weights are redistributed here.

| Model | Repository @ revision | Role | Licence |
|---|---|---|---|
| Llama-3.2-1B | `NousResearch/Llama-3.2-1B` @ `a9745ffc35` | registered (17) | Llama 3.2 Community License |
| Llama-3.2-3B | `unsloth/Llama-3.2-3B` @ `d4446454d8` | registered (17) | Llama 3.2 Community License |
| Llama-3.1-8B | `NousResearch/Meta-Llama-3.1-8B` @ `1f47e50cdb` | registered (17) | Llama 3.1 Community License |
| Llama-3.1-70B | `NousResearch/Meta-Llama-3.1-70B` @ `beb678ba5b` | registered (17) | Llama 3.1 Community License |
| Llama-3-8B | `NousResearch/Meta-Llama-3-8B` @ `315b20096d` | studied earlier | Meta Llama 3 Community License (HF tag `llama3`) |
| Llama-3-8B-Instruct | `NousResearch/Meta-Llama-3-8B-Instruct` @ `53346005fb` | descriptive (instruction-tuned) | Meta Llama 3 Community License (HF tag `llama3`) |
| OLMo 2 1B | `allenai/OLMo-2-0425-1B` @ `a1847dff35` | registered (17) | Apache-2.0 |
| OLMo 2 7B | `allenai/OLMo-2-1124-7B` @ `7df9a82518` | registered (17) | Apache-2.0 |
| OLMo 2 13B | `allenai/OLMo-2-1124-13B` @ `3fefddc1bf` | registered (17) | Apache-2.0 |
| Olmo 3 32B | `allenai/Olmo-3-1125-32B` @ `c2b61dae89` | registered (17) | Apache-2.0 |
| Olmo 3 7B | `allenai/Olmo-3-1025-7B` @ `a81bae42db` | studied earlier | Apache-2.0 |
| Olmo 3 7B Instruct | `allenai/Olmo-3-7B-Instruct` @ `6e5971d9eb` | descriptive (instruction-tuned) | Apache-2.0 |
| pythia-160m | `EleutherAI/pythia-160m` @ `50f5173d93` | registered (17) | Apache-2.0 |
| pythia-410m | `EleutherAI/pythia-410m` @ `9879c9b5f8` | registered (17) | Apache-2.0 |
| pythia-1b | `EleutherAI/pythia-1b` @ `f73d7dcc54` | registered (17) | Apache-2.0 |
| pythia-2.8b | `EleutherAI/pythia-2.8b` @ `2a259cdd96` | registered (17) | Apache-2.0 |
| pythia-6.9b | `EleutherAI/pythia-6.9b` @ `c0e3eee36d` | registered (17) | Apache-2.0 |
| pythia-12b | `EleutherAI/pythia-12b` @ `bb1e3e710c` | registered (17) | Apache-2.0 |
| granite-4.1-3b-base | `ibm-granite/granite-4.1-3b-base` @ `dacb9cb915` | registered (17) | Apache-2.0 |
| granite-4.1-8b-base | `ibm-granite/granite-4.1-8b-base` @ `cbc32f94fb` | registered (17) | Apache-2.0 |
| granite-4.1-30b-base | `ibm-granite/granite-4.1-30b-base` @ `9bb22a92d1` | registered (17) | Apache-2.0 |
| Phi-4-mini-instruct | `microsoft/Phi-4-mini-instruct` @ `cfbefacb99` | descriptive (instruction-tuned) | MIT |
| phi-4 | `microsoft/phi-4` @ `2db69c1c3e` | descriptive (instruction-tuned) | MIT |
| Qwen2.5-0.5B | `Qwen/Qwen2.5-0.5B` @ `060db6499f` | descriptive (digit-split) | Apache-2.0 |
| Qwen2.5-1.5B | `Qwen/Qwen2.5-1.5B` @ `8faed761d4` | descriptive (digit-split) | Apache-2.0 |
| Qwen2.5-14B | `Qwen/Qwen2.5-14B` @ `97e1e76335` | descriptive (digit-split) | Apache-2.0 |
| Qwen2.5-32B | `Qwen/Qwen2.5-32B` @ `1818d35814` | descriptive (digit-split) | Apache-2.0 |
| Qwen2.5-3B | `Qwen/Qwen2.5-3B` @ `3aab1f1954` | descriptive (digit-split) | Qwen Research License |
| Qwen2.5-7B | `Qwen/Qwen2.5-7B` @ `d149729398` | studied earlier | Apache-2.0 |
| Qwen2.5-7B-Instruct | `Qwen/Qwen2.5-7B-Instruct` @ `a09a35458c` | descriptive (instruction-tuned) | Apache-2.0 |
| Falcon3-1B-Base | `tiiuae/Falcon3-1B-Base` @ `cb37ef3559` | descriptive (digit-split) | TII Falcon License |
| Falcon3-3B-Base | `tiiuae/Falcon3-3B-Base` @ `092c29e311` | descriptive (digit-split) | TII Falcon License |
| Falcon3-7B-Base | `tiiuae/Falcon3-7B-Base` @ `bf3d7ed586` | descriptive (digit-split) | TII Falcon License |
| Falcon3-10B-Base | `tiiuae/Falcon3-10B-Base` @ `34bb99a889` | descriptive (digit-split) | TII Falcon License |

Licence notices.
- Llama 3, 3.1 and 3.2: the analyses were done with models released under the Llama Community Licences, which
  bind on use. Built with Llama.
- Qwen2.5-3B was used under the Qwen Research License (non-commercial research); it is a descriptive model.
- Falcon3 models (descriptive) were used under the TII Falcon License. As that licence (section 6) requires: the
  Falcon3 analyses in this folder are built using artificial intelligence technology from the Technology
  Innovation Institute.

## Licence

Code and results in this folder: MIT, as the rest of the repository.
