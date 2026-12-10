# Reproducing the pilot

## What you need

* Linux, Python 3.12, Apptainer, and one NVIDIA GPU (the study used an H200) for the model runs.
* The analysis alone (`analyze_results.py`) needs only Python. It runs from the files in `results/`.

## Pinned versions

| Component | Version |
|---|---|
| Python packages | `requirements.txt` (exact versions) |
| Model server | Ollama 0.40.21, `ollama/ollama@sha256:8079c3b9ed3c…` → `containers/ollama.sif` |
| Models | `qwen3.5:9b-bf16`, `llama3.1:8b-instruct-fp16`, `ministral-3:8b-instruct-2512-fp16`, `granite4.2:8b-bf16` (digests in `results/sessions/*/session.json`) |
| Energy | CodeCarbon 3.3.3 (offline, machine mode, 1 s, country ITA) + NVML GPU counter |
| BigCodeBench | dataset v0.1.4 @ `b74c0d0b…`; harness `bigcodebench-evaluate:v0.2.4@sha256:a3cd34ec…` → `containers/bcb.sif` |
| BugsInPy | `soarsmu/BugsInPy` @ `11c5f1ee…` → `containers/bugsinpy.sif` |
| Text metrics | cmudict 1.1.3, spaCy 3.8.18 + `en_core_web_sm` 3.8.0, wordfreq 3.1.1, MIS `s-nlp/Mutual_Implication_Score@532ad70` |
| Generation | temperature 0, seed 42, context 16,384, output limit 4,096, thinking off |

## Commands

```bash
# environment and containers
python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
for c in ollama bugsinpy bcb; do apptainer build --fakeroot containers/$c.sif containers/$c.def; done
containers/pull_models.sh

# 1. items and instructions
python prepare_experiment.py promise
python prepare_experiment.py bcb
python prepare_experiment.py bugsinpy-candidates
python prepare_experiment.py metrics
python prepare_experiment.py bcb-eligibility          # after the BigCodeBench ground-truth run
sbatch slurm/bugsinpy_eligibility.sbatch              # resumable

# 2. frozen run plan (2,880 calls)
python prepare_experiment.py manifest

# 3. models (one GPU; resumable; continues itself if the time limit is reached)
sbatch slurm/main_run.sbatch
python run_experiment.py status

# 4. scoring (CPU), then analysis
sbatch slurm/evaluate.sbatch
python analyze_results.py               # protocol tables and figures
python exploratory_analysis.py          # exploratory figures (not registered)
python sensitivity_analysis.py          # sensitivity analysis of the planned tests
python pilot_figures.py                 # figures by what the pilot checks; regenerates docs/FIGURES.md
python scripts/make_full_report.py      # regenerates docs/RESULTS_FULL.md

# tests
python -m pytest -q tests
```

`scripts/pipeline_to_main_run.sh` runs the whole chain unattended, from eligibility to submitting the main
run. It includes a short GPU test run (`run_experiment.py run --dry-run 2`, written to a separate folder)
that must pass before the main run is submitted.

## Repository layout

```
prepare_experiment.py   item selection, instruction metrics, run plan
run_experiment.py       start checks, reference calls, main run, scoring
analyze_results.py      tables and figures from results/
exploratory_analysis.py exploratory figures (results/analysis/exploratory/, supplementary/)
sensitivity_analysis.py sensitivity analysis (results/analysis/sensitivity/)
pilot_figures.py        figures and their data (results/analysis/figures/, docs/FIGURES.md)
pilot/                  shared code          containers/   container definitions
slurm/, scripts/        batch jobs           tests/        unit tests
data/                   items, instructions, metrics, prompts, run plan, provenance
results/                raw logs, answers, scores, tables, figures
docs/                   protocol, outputs, deviations, this file
```

## Anonymous review copy

```bash
python analyze_results.py --anonymize-copy ../review-copy
```

This writes a copy without paths, user or host names, or credentials, and a report of what was removed.
