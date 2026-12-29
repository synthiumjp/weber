# Bisection experiment code (BISECTION_PLAN_v1.0.md; stimuli_v2, rule bisect-1.0)

Written and tested on fake backends and synthetic observers. The runs on real models are summarised in `../../../results/bisection/`. The frozen rule (`../sims_v2/bisect_rule.py`) and the stimuli
(`../stimuli_v2/`) are read, never edited (version 1, `../stimuli/` and `../sims/`, is kept for disclosure and never read); nothing in `sweep/` or `study1/` was edited. No count is written in the code: frames, labels, orders, pairs, probes and pass counts all come from `design.json`, `pairs.csv`, `probes.csv`.
Machine-specific places (staging, outputs, interpreter, the priority-process pattern) come from the sweep's local configuration or the environment: `SWEEP_STAGING` / `BIS_STAGING` (weights), `SWEEP_SCRATCH` / `BIS_ROOT` (outputs and records),
`SWEEP_PRIORITY_PATTERN` or `local/sweep_local.json` (the pattern of the priority job's command line), `BIS_PLAN_FILE` (the filed plan).

## Files

| File | What |
|---|---|
| `bis_settings.json` | model order and first six, per-model own-memory caps, memory preconditions, batch and chunk sizes, guard interval, batch tolerance (1e-3), MLX cache limit (2 GB), cost ceiling (30 GPU-hours), interim rule. Part of the filed hashes. |
| `bis_common.py` | paths, settings, atomic writes, hashes (code and stimulus blocks of the filing record), the tokenizer wrapper and the token checks (every numeral one token, the label the last single token, both labels the same context ids). |
| `bis_prompts.py` | every prompt, from the stimulus files; the pass index; reproduces `stimuli_v2/EXAMPLE_PROMPTS.md` (pair, probe named in its header) byte for byte (`--check`). |
| `bis_run.py` | one model, all passes. Preflight of every prompt, float32 forward pass on all tokens but the last, no prefix cache, length-sorted batches, atomic chunks, resume, batched-vs-unbatched check, memory cap, guards. |
| `bis_analyze.py` | stored logits -> `Y` -> `bisect_rule.label_model` -> `analysis.json`, `analysis.txt`, `position_by_ratio.csv` (the main result: per pair the relative position with interval and the three references; reason for every gate; exponent per family, frame and label assignment; the plan's displayed numbers; the sentences of plan section 9). |
| `bis_orchestrate.py` | the 16 models in plan order; dry run by default; real run only with a matching OSF filing record. |
| `bis_testutil.py`, `test_bis_*.py` | tests (not in the filed hashes). |

## Stimulus sets and passes

Pass index = `((cell * n_frames + frame) * 2 + assignment) * n_orders + order`, cells = rows of `probes.csv` of the set's pairs in file order. Assignment 0: the low anchor carries the first label of the set (red / low); 1: swapped.
Common set (models whose `family` is in `common_set_families`, i.e. Pythia): the pairs with `set == common`. Extended set (all other models): all pairs. `python -I -B bis_prompts.py --count` prints the counts.

Stored per pass (`logits.npy`, a structured array in pass-index order): `l0`, `l1` float32 logits of the first and second label of the frame's label set (each with a leading space), `vmax` float32 maximum logit over the whole vocabulary, `vid` its token id (int32), `psum` float32 summed probability of the two labels (log-sum-exp over the whole vocabulary, computed in the backend; hashed with the logits, in the batched-against-unbatched check and in resume; displayed as median and range per frame; it enters no label).
y = logit(label of the high anchor) - logit(label of the low anchor) is formed in float64 by `bis_analyze.build_Y`.

## How to run

All commands: `export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false`, interpreter `python -I -B` (with numpy, tokenizers, pytest; MLX only for a real run).

```
python -I -B bis_prompts.py --check                      # EXAMPLE_PROMPTS.md reproduced exactly (exit 0) or not (exit 1)
python -I -B bis_prompts.py --count                      # cells and passes per set
python -I -B bis_run.py --model DIR --model-key K --set common|extended --out OUT --preflight-only      # tokenizer only: OUT/preflight.json
python -I -B bis_run.py --model DIR --model-key K --set common|extended --out OUT --fake                 # fake backend (hash noise, real tokenizer), no weights
python -I -B bis_analyze.py --run-dir OUT [--out OUT/analysis.json]
python -I -B bis_orchestrate.py                                                                         # DRY RUN: prints every step and command
python -I -B bis_orchestrate.py --print-hashes                                                          # code_sha256 and stimulus_sha256 blocks for the filing record
python -I -B bis_orchestrate.py --run --osf-filing FILE --plan PLAN [--max-models N] [--only KEY ...] [--rerun KEY]
```

The filing record (made by the project owner after filing; this code never creates it) is JSON with `osf_url` (https://osf.io/...), `filed_utc` (ISO time), `plan_sha256` (must equal the hash of PLAN, default `../BISECTION_PLAN_v1.0.md` or `BIS_PLAN_FILE`),
`code_sha256` and `stimulus_sha256` (`{path: sha256}`; the lists must equal the files in use in both directions, every hash must match, and the stimuli must match their own `MANIFEST.sha256`). The code block includes the frozen rule and the sweep files that are loaded.
A run is refused (exit 2) without a record, with a changed plan, with changed code or with changed stimuli, or when any file named in `sims_v2/FROZEN.sha256` differs from it except `summarize.py` (documented in `sims_v2/README.md` and in `bis_settings.json` with its repaired hash; reported as information; any other content of it is refused too).

Orchestrator, per model: real-weights gate -> guards (priority process from the configured pattern, disk, memory) -> memory precondition (own cap + 50 GB free for EVERY model: 110 GB for the models with a 60 GB cap, 120, 190, 200; listed in `bis_settings.json`) -> one model on disk ->
mirror check -> download (curl, no token variable, implicit token disabled) -> verify against the pin -> sanitise config -> `bis_run.py` (monitored: guards every 60 s, footprint of OUR child against its cap + 10 GB; only our own child is ever stopped) ->
hash the outputs (manifest, read-only) -> `bis_analyze.py` -> delete weights, but only if the manifest verifies and the analysis belongs to these logits. One look after six labelled models (stop if at most one of them is not "Unusable"). Cost: logged forward time
(`progress.json`) against the 30 GPU-hour ceiling, from times only; models not reached are recorded in `not_run_cost.json`. Records are in `BIS_ROOT`: `excluded_models.json`, `failures.json`, `reruns.json`, `technical_failures.json`, `interim_look.json`, `bis_log.jsonl`.
A technical failure pauses the study; the next start runs the model from scratch in `<key>__rerunN` and keeps the failed folder. Selfcheck or preflight failing twice excludes a model. An inconsistent run pauses; `--rerun KEY` is allowed once; a second event excludes.

## Exit codes

`bis_run.py`: 0 done; 2 usage, inconsistent resume, finished run that does not verify, stimuli differ from their manifest; 4 selfcheck failed; 5 preflight failed (a numeral or label is not one token, label tokens not unique, contexts differ); 6 batched != unbatched (or non-finite logits);
7 not run (cost: `--budget-hours` used up; partial chunks kept); 8 stopped by a guard (resumable); 10 own memory above the cap (resumable).
`bis_analyze.py`: 0 done; 2 the run directory is unfinished or does not verify.
`bis_orchestrate.py`: 0 done (or dry run); 1 error; 2 refused (no or wrong filing record, guard, an earlier model unresolved, inconsistent-run pause); 3 the interim look stopped the study; 4 technical failure (paused); 5 own-memory stop (paused, resumable).

## Tests

```
cd CODE_DIR; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
python -I -B -m pytest -p no:cacheprovider --basetemp=SCRATCH/x -q test_bis_prompts.py test_bis_roundtrip.py test_bis_orchestrate.py      # seconds
python -I -B -m pytest ... test_bis_run.py test_bis_wholemodel.py                                                                          # about 30 s each
for i in 0 1 2; do BIS_PREFLIGHT_PART=$i BIS_PREFLIGHT_NPART=3 python -I -B -m pytest ... -s test_bis_preflight_plan.py & done            # every plan tokenizer, every prompt
for i in 0 1 2; do BIS_PREFLIGHT_PART=$i BIS_PREFLIGHT_NPART=3 python -I -B -m pytest ... -s test_bis_preflight_other.py & done           # every other tokenizer.json found, one eighth of the passes
```
No more than four processes at a time. Tokenizers are found on this machine (`bis_testutil.PLAN_TOKENIZERS`, `OTHER_ROOTS`); nothing is downloaded.

## Choices the plan leaves open

1. Label token position: the scored text is `context + " " + label`; the label must be exactly the last token (the leading space may be part of it, as in Pythia and Llama, or a token of the context); the forward pass runs on all tokens but the last. Both labels must give identical context ids. The start token is as each tokenizer file prescribes (plan section 3: one for the Llama models, none for the others); the orchestrator passes `--start-token yes|no` and the preflight refuses a file that does the opposite.
2. Bootstrap seed and residual table: the rule's own `seed_for` (crc32 of "bisect|" + key) and `resid_log_freq` (tested equal to the copies of the first version of this code).
3. Residual log token frequency for the displayed regression: log count minus a quadratic in ln n (fitted for n >= 30); column `pile_space_token_count_1_557` for the common set, `open_text_mentions` for the extended set.
4. Function D for display is rebuilt as the rule builds it (frame-normalised mean over the frames used) and checked against the rule's own bisection points.
5. The rule returns no per-pair interval, only `t_boot_sd`. `bis_analyze.pair_intervals` re-runs the rule's own per-pair bootstrap (same seed, same draws, same order; its sd equals the rule's `t_boot_sd`, tested) and takes the 2.5 and 97.5 percentiles of t. Only usable fit pairs have an interval.
6. The memory precondition is own cap + 50 GB for every model (plan section 10).
7. A child that reaches its `--budget-hours` stops after a chunk with exit 7 (partial work kept, recorded "not run (cost)").
