# Classical Minds, Modern Machines: Psychophysics of LLM Representations

Code and results for "Psychophysics of Number in Language Models: Scale, Spread and Boundaries", a preregistered
study of 17 base models, and for the three earlier preprints that it replaces.

> **Notice.** The three preprints are replaced by one paper, https://arxiv.org/abs/2603.20642v2.
> Please cite that paper instead of the preprints for any claim in the table below that is not marked "stands".
> Code and results of the new study, and a script that recomputes its numbers, are in
> [`correction_2026/`](correction_2026/README.md). The preregistrations and amendments are on OSF: https://osf.io/u4wp5.

## What the paper finds

- **Scale.** Eleven of 17 models met a preregistered criterion for a compressed number scale at the token after the
  number. A general claim needed 15, so none is made.
- **Spread.** Whether spread grows with number size depends mostly on the readout chosen.
- **Boundaries.** There is a step at 100 in 10 of 11 models. Every number tested in them is a single token, so token
  count does not explain it. Written length, roundness and the number 100 itself remain possible.

See the paper for the full statements and limits.

## The earlier preprints: what stands and what does not

| Preprint and claim | Status |
|---|---|
| **Weber's law, [2603.20642v1](https://arxiv.org/abs/2603.20642v1)** | |
| Distances between representations of number, time and space correlate with a logarithmic pattern (.68 to .96) | Stands as an observation (small sets of numbers) |
| This shows log compression, with digit structure secondary | Not supported as stated: digits and place value were not separated from a compressed scale |
| Llama-3-8B-Instruct has a human-range Weber fraction of 0.20 | Not supported: the threshold is barely determined |
| Mistral cannot compare written numerals, so instruction tuning decides whether the geometry is used | Wrong: a scoring error; with labelled options Mistral was correct on 98.8% of 413 pairs |
| Models know the geometry of time and space but cannot use it | Not supported: the task mixed units |
| Early layers are used causally and late layers are not | Not supported: ceiling in the preregistered test; exploratory test limited |
| Number frequencies follow a power law (0.77), so training statistics suffice | Not supported: the exponent depends on the fit (0.77 or 1.35); no training data manipulated |
| **Categorical perception, [2603.28258](https://arxiv.org/abs/2603.28258)** | |
| Hidden states show a step at 10 and at 100 in all six models | Stands as an observation, more clearly at 100 |
| The step is a form of categorical perception | Not supported: the written numbers change abruptly at 10 and 100 |
| The step carries through to the gap between the model's answer scores | Not supported as stated: the larger number also had more digits before the decimal point in 299 of 300 crossing pairs, against 2 of 600 others |
| The step corresponds to decade effects found in people | Not supported as stated: the cited studies compared two-digit numbers, where a decade does not change the digit count |
| Two types of model, "classic" and "structural", as a property of architecture | Not supported: one prompt wording, two models against three |
| Early layers do the causal work and late layers do not | Partly stands, in one model |
| **Scalar variability, [2604.04469](https://arxiv.org/abs/2604.04469)** | |
| Variability falls as numbers grow, the opposite of the human pattern | Not supported: the method gives a negative slope when there is no trend |
| Frequency drives variability | Not supported: frequency and size are almost the same variable across 26 numbers |

## Contents of this repository

- Root (`scripts/`, `stimuli/`, `results/`): code, stimuli and results of the first preprint (Weber's law), and of
  the scalar-variability preprint (`scripts/scalar_variability_*.py`, `results/scalar_variability/`). Treat the
  outputs of the scalar-variability scripts as a record of the original analysis, not as findings.
- `m3_pilot/`: code, stimuli and results of the categorical-perception preprint.
- `correction_2026/`: results and code behind the new paper (17-model study, reanalyses, behavioural
  experiment code and results, `check_tables.py`).

## Repository structure

```
weber/
├── README.md
├── config.json                     # Model paths, layer ranges, HF commit hashes
├── model_checksums.json            # SHA256 checksums for reproducibility
│
├── scripts/                        # Weber paper code
│   ├── config.py                   # Shared configuration
│   ├── stimuli_generation.py       # Generate all stimuli (seed 42)
│   ├── paradigm_a_extract.py       # Extract hidden states
│   ├── paradigm_a_analyse.py       # RSA, AIC, Stevens exponent
│   ├── paradigm_b_behaviour.py     # Behavioural discrimination (B1)
│   ├── paradigm_b_additional.py    # B2/B3 tasks
│   ├── paradigm_c_supplement.py    # Precision gradient analysis
│   ├── paradigm_c_robustness.py    # Normalised precision
│   ├── paradigm_d_causal.py        # Activation patching (H7)
│   ├── exploratory_e5_b1_patching.py  # E5: patching with B1-format prompts
│   ├── corpus_distribution.py      # OpenWebText magnitude frequency analysis
│   ├── shuffled_magnitude_check.py # Shuffled-magnitude control
│   ├── unit_boundary_check.py      # Unit-boundary control
│   ├── psychometric_corrected.py   # Position-corrected Weber fractions
│   ├── compute_e3_dprime.py        # E3: SDT bridge (d-prime)
│   ├── evaluate_hypotheses.py      # Formal hypothesis evaluation
│   ├── run_exploratory_models.py   # Qwen replication
│   ├── generate_all_figures.py     # Figure generation
│   ├── generate_paper_figures.py   # Combined manuscript figures
│   ├── phase0_verify.py            # Phase 0 infrastructure verification
│   ├── phase1_compliance.py        # Pre-registration compliance audit
│   ├── scalar_variability_v2.py    # scalar-variability analysis (H1-H4)
│   ├── scalar_variability_exploratory.py  # scalar-variability exploratory analyses (E4-E6)
│   └── check_*.py / debug_*.py     # Diagnostic scripts
│
├── stimuli/                        # Weber stimuli (deterministic, seed 42)
├── results/                        # Weber + scalar variability results
│
├── m3_pilot/                       # Categorical perception paper code
│   ├── m3_stimuli.py               # Stimulus generation (decade_10, control_15)
│   ├── m3_stimuli_100.py           # 100-boundary stimuli
│   ├── m3_stimuli_temp.py          # Temperature domain stimuli
│   ├── m3_stimuli_nonce.py         # Nonce-token remapping stimuli (E10)
│   ├── m3_extract.py               # Hidden-state extraction (CLI-enabled)
│   ├── m3_pilot_analysis.py        # RSA + precision + identification analysis
│   ├── m3_batch_run.py             # Batch extraction runner (all models)
│   ├── m3_run_analysis.py          # Multi-model RSA analysis runner
│   ├── m3_run_identification.py    # Multi-model identification runner
│   ├── m3_rerun_identification.py  # Counterbalanced identification
│   ├── m3_discrimination_stimuli.py # Paradigm B stimulus generation
│   ├── m3_discrimination.py        # Single-model discrimination runner
│   ├── m3_run_discrimination.py    # Batch discrimination runner
│   ├── m3_discrimination_analysis.py # Discrimination analysis pipeline
│   ├── m3_run_nonce_analysis.py    # E10 RSA analysis runner
│   ├── m3_causal.py                # E5 causal intervention
│   ├── m3_supplementary.py         # Pre-registration compliance analyses
│   │
│   ├── stimuli/                    # M3 stimulus files
│   │   ├── m3_stimuli_decade_10.json
│   │   ├── m3_stimuli_control_15.json
│   │   ├── m3_stimuli_decade_100.json
│   │   ├── m3_stimuli_control_150.json
│   │   ├── m3_stimuli_temp_hotcold.json
│   │   ├── m3_stimuli_temp_control.json
│   │   ├── m3_stimuli_nonce_no_order.json
│   │   ├── m3_stimuli_nonce_ordered.json
│   │   └── m3_discrimination_stimuli.json
│   │
│   ├── extractions/                # Hidden states (gitignored — regenerate via m3_extract.py)
│   ├── results/                    # RSA results (NOT in git, regenerate with the analysis scripts)
│   ├── discrimination_results/     # Paradigm B results
│   ├── causal_results/             # E5 activation patching results
│   └── logs/                       # Extraction logs (NOT in git)
│
├── correction_2026/                # Results and code behind the new paper (see its README)
│
└── models/                         # NOT in git — download from HuggingFace
```

## Requirements

- Python 3.12
- PyTorch 2.8+ with ROCm 6.4 (AMD) or CUDA
- HuggingFace Transformers 5.0.0
- ~16 GB VRAM

Key packages: `torch`, `transformers`, `numpy`, `scipy`, `matplotlib`, `statsmodels`, `scikit-learn`

Models download automatically from HuggingFace Hub on first run. Commit hashes are recorded in `config.json`.

## Reproducing the Results

### Weber paper

The complete experiment runs in under 30 minutes per model on a single GPU.

```bash
cd scripts
python stimuli_generation.py
python paradigm_a_extract.py
python paradigm_a_analyse.py
python paradigm_b_behaviour.py
python paradigm_b_additional.py
python paradigm_c_supplement.py
python paradigm_d_causal.py
python shuffled_magnitude_check.py
python unit_boundary_check.py
python corpus_distribution.py
python generate_paper_figures.py
python evaluate_hypotheses.py
```

### Scalar-variability preprint

Requires existing Paradigm A hidden states in `results/paradigm_a/` (generated above). No GPU needed — pure numpy on saved tensors.

```bash
cd scripts
python scalar_variability_v2.py          # Confirmatory analysis (H1-H4)
python scalar_variability_exploratory.py  # Exploratory analyses (E4-E6)
```

### M3 (categorical perception) paper

```bash
cd m3_pilot

# 1. Generate stimuli
python m3_stimuli.py                    # decade_10, control_15
python m3_stimuli_100.py                # decade_100, control_150
python m3_stimuli_temp.py               # temperature domain
python m3_stimuli_nonce.py              # nonce-token remapping (E10)
python m3_discrimination_stimuli.py     # Paradigm B pairs

# 2. Extract hidden states (all models × conditions)
python m3_extract.py --model llama3-8b-instruct --condition decade_10
# ... repeat for all model × condition combinations, or use:
python m3_batch_run.py

# 3. Run analyses
python m3_run_analysis.py               # RSA (all models, 10K Mantel permutations)
python m3_run_identification.py         # Counterbalanced identification
python m3_run_discrimination.py         # Paradigm B discrimination
python m3_run_nonce_analysis.py         # E10 nonce-token RSA
python m3_causal.py                     # E5 activation patching
python m3_supplementary.py              # Pre-registration compliance analyses
```

## Hardware

All experiments ran on:

- AMD Radeon RX 7900 GRE (16 GB VRAM)
- Windows 11, `HSA_OVERRIDE_GFX_VERSION=11.0.0`
- PyTorch 2.8.0a0 with ROCm 6.4

CUDA users can ignore the ROCm environment variable. Any GPU with ≥16 GB VRAM supporting HuggingFace `output_hidden_states=True` should work.

### M3-specific notes

- Phi-3.5-mini loaded via `Lexius/Phi-3.5-mini-instruct` (community fork, same weights) with local DynamicCache compatibility patch for Transformers 5.0.0.
- Gemma-2-9B loaded in BF16 (all others FP16).
- All models loaded with `.to('cuda')` directly — `device_map='auto'` causes ROCm RoPE kernel failures.

## Citation

If you cite this work, cite the new paper:

```bibtex
@article{cacioli2026number,
  title={Psychophysics of Number in Language Models: Scale, Spread and Boundaries},
  author={Cacioli, Jon-Paul},
  year={2026},
  note={arXiv:2603.20642v2. Pre-registered: \url{https://osf.io/u4wp5}}
}
```

The earlier preprints:

```bibtex
@article{cacioli2026weber,
  title={Weber's Law in Transformer Magnitude Representations: Efficient Coding,
         Representational Geometry, and Psychophysical Laws in Language Models},
  author={Cacioli, JP},
  year={2026},
  note={arXiv:2603.20642v1. Pre-registered: \url{https://osf.io/u4wp5}}
}

@article{cacioli2026cp,
  title={Categorical Perception in Large Language Model Hidden States:
         Structural Warping at Digit-Count Boundaries},
  author={Cacioli, JP},
  year={2026},
  note={arXiv:2603.28258. Pre-registered: \url{https://osf.io/qrxf3}}
}

@article{cacioli2026scalar,
  title={Same Geometry, Opposite Noise: Transformer Magnitude Representations
         Lack Scalar Variability},
  author={Cacioli, JP},
  year={2026},
  note={arXiv:2604.04469. Pre-registered: \url{https://osf.io/w4892}}
}
```

## Licence

MIT. Model weights are not included; each model keeps its own licence (see `correction_2026/README.md`).
