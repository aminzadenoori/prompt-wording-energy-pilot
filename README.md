# SANER 2027 RR #437 — pilot replication package

Pilot for the Stage 1 revision of *The Energy of Saying It Differently: Prompt Wording and LLM Workflows in
Software Engineering*, implementing `SANER_Pilot_Protocol_Operational.pdf` (7 Dec 2026). It characterises
instruction wording, energy-measurement repeatability and paired energy variability. It does **not** test
H1–H3 or select a linguistic metric from energy outcomes.

**Status (2026-12-08):** preparation and GPU dry run complete; main inference running (job 93922). Results are produced by
`analyze_results.py` after inference and evaluation.

## Design

| Factor | Pilot |
|---|---|
| Datasets | PROMISE 30 (15 F / 15 NF), BigCodeBench-Instruct 30, BugsInPy 30 |
| Models (Ollama, 16-bit) | `qwen3.5:9b-bf16`, `llama3.1:8b-instruct-fp16`, `ministral-3:8b-instruct-2512-fp16`, `granite4.2:8b-bf16` |
| Instructions | 2 A/B pairs per dataset |
| Workflow / repeats | D1 only; 2 technical repetitions |
| Main calls | 90 × 4 × 2 × 2 × 2 = **2,880** |
| Reference calls | 4 models × 2 boundaries × (5 PROMISE + 5 BCB + 1 block of 5 PROMISE) = **120** per session |

## Layout

```
prepare_experiment.py   selection, eligibility, instruction metrics, manifest
run_experiment.py       smoke tests, reference workload, paired D1 runs (resumable), evaluation
analyze_results.py      Tables 1-4, Figures 1-3 from data/ + results/ only (no GPU/HPC)
pilot/                  library code      containers/  Apptainer definitions + in-container scripts
slurm/, scripts/        batch jobs        tests/       unit tests
data/                   items, provenance, instructions, metrics, templates, frozen manifest
results/                raw JSONL logs, responses, sessions, evaluation, analysis
```

## Pins

| Component | Pin |
|---|---|
| Python | 3.12.3 venv, `requirements.txt` |
| Ollama | 0.40.21, `ollama/ollama@sha256:8079c3b9ed3c…` → `containers/ollama.sif`; `OLLAMA_NUM_PARALLEL=1`, `OLLAMA_MAX_LOADED_MODELS=1` (verified each session) |
| CodeCarbon | 3.3.3 offline, `tracking_mode=machine`, `measure_power_secs=1`, `country_iso_code=ITA` |
| GPU | 1 × NVIDIA H200 NVL (Slurm `gpuq`, shared node), driver 580.126.20 |
| BigCodeBench | v0.1.4 @ `b74c0d0b…`; harness `bigcodebench-evaluate:v0.2.4@sha256:a3cd34ec…` → `containers/bcb.sif` |
| BugsInPy | `soarsmu/BugsInPy` @ `11c5f1ee…` → `containers/bugsinpy.sif` (python:3.12-slim @ `sha256:5b5fe805…`, uv 0.13.13, micromamba 2.10.0) |
| Text metrics | cmudict 1.1.3, spaCy 3.8.18 + `en_core_web_sm` 3.8.0, wordfreq 3.1.1, MIS `s-nlp/Mutual_Implication_Score@532ad70` |
| Tokenizers | HF repos at pinned revisions (Ministral with `fix_mistral_regex=True`); Llama from the Ollama GGUF |
| Generation | temperature 0, seed 42, `num_ctx` 16384, `num_predict` 4096, `think: false` where supported, no added system prompt/tools/history |

Model digests, templates and capabilities: `results/sessions/*/session.json`.

## Commands

```bash
python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
for c in ollama bugsinpy bcb; do apptainer build --fakeroot containers/$c.sif containers/$c.def; done
containers/pull_models.sh
python prepare_experiment.py promise && python prepare_experiment.py bcb
python prepare_experiment.py bugsinpy-candidates && python prepare_experiment.py metrics
python prepare_experiment.py bcb-eligibility          # after the BCB ground-truth run on a compute node
sbatch slurm/bugsinpy_eligibility.sbatch              # resumable
python prepare_experiment.py manifest                 # freezes prompts + 2,880-call manifest
sbatch slurm/main_run.sbatch                          # 30 h; resubmits itself while calls remain, then evaluation
python run_experiment.py status
sbatch slurm/evaluate.sbatch                          # after all inference (CPU; resumable)
python analyze_results.py                             # tables + figures
python -m pytest -q tests
```

`scripts/pipeline_to_main_run.sh` chains eligibility → items → manifest → tests → commit → main run.

## Data (seed 42, all sampling before inference; verdicts in `data/items_*.csv`, provenance in `data/provenance/`)

* **PROMISE:** authors' CSV, 625 rows (253 F / 368 NF + 4 malformed rows, excluded). Commas are stripped in
  the source file and not restored. 37 mojibake rows repaired (33 cp1252, 4 cp1256). Duplicates: first kept;
  one identical pair with conflicting labels excluded. Eligible 251 F / 366 NF → 15 + 15.
* **BigCodeBench:** input = `instruct_prompt` verbatim (includes BCB's own short instruction, fixed across
  A/B). Eligible = canonical solution passes the official `trusted_check` twice, network off, compute node
  (1,115 eligible, 24 fail, 1 flaky); all prompts fit the context. 30 sampled.
* **BugsInPy:** 501 bugs; 275 single-function candidates (one non-test file, all changes inside one
  function, by AST). Input: file path, repair location and the verbatim buggy function; no tests or patch.
  273 fit the length limits. Eligible = all `run_test.sh` commands pass on the fixed version and ≥1 fails on
  the buggy version, identically in two repeats (exit codes). Sample = first 30 eligible in a seed-42 order.

## Instructions

Six protocol pairs, verbatim except PROMISE P2-B, replaced by a revision within the word-count limit
(28 words, ΔW 19.6%). All pairs pass the automatic checks (ΔW ≤ 20%, ΔFRE ≥ 20). Metrics (FRE with CMUdict,
dependency distance, Zipf frequency, MIS, token counts, runtimes): `data/metrics/`.

## Execution

* **Prompt:** one user message: task input → instruction (A|B) → "Solve the task." → output format; A/B
  prompts verified to differ only in the instruction span; frozen in `data/manifest/prompts/`.
* **Order:** model by model; within each dataset–model block, item/pair order shuffled per repetition
  round and A/B order within pairs (seed 42); manifest checksum-verified at every start, never regenerated.
* **Cache:** Ollama keeps a multi-prompt cache and has no switch to disable it, so the model is unloaded and
  reloaded before every measured call, followed by one unmeasured 1-token request that absorbs the ~2 s GPU
  initialisation after a load (`data/provenance/gpu_probe*_20261207.txt`). Not possible inside reference blocks.
* **Energy:** CodeCarbon task per measured unit around the HTTP request (CPU/GPU/RAM/total, kWh × 3.6e6 = J,
  CO₂e); NVML GPU energy counter before/after as complementary evidence; 1-s tick count logged per call.
* **Smoke tests** (each session; failure stops before paired data): sequential server, 1-s sampling, no
  reasoning trace, valid energy, template overhead vs tokenizer, load outside window, cache, single GPU.
* **Reference workload** at the start and end of each session (fixed items, P1-A; blocks stored only as blocks).
* **Logging:** append-only `results/raw/*.jsonl` + response files; technical failures retried up to 3×
  with identical settings, all attempts kept; invalid outputs retained.

## Evaluation and analysis

* PROMISE: macro-F1 per formulation × repetition, averaged. If a response adds an explanation, it is
  scored on the label when the first line is the label, or the last line is the label or an explicit
  statement of it ("Label: F", "…the label is: NF"); no label is inferred from wording; all models; strict
  compliance with "exactly F/NF" is reported separately (Table 2: `format_noncompliant`,
  `label_with_extra_text`). Energy is measured on the full response as generated.
* BigCodeBench: one fenced code block; official pass@1 in `bcb.sif` (network off; `sanitize` +
  `untrusted_check`, default limits).
* BugsInPy: one fenced code block; the repair-location function is replaced (AST span, re-indented) in a fresh
  buggy checkout; **plausible** = all `run_test.sh` commands pass. Patches of the same bug run sequentially
  (upstream checkout race); identical patched files evaluated once.
* Invalid responses = failures; technical failures and unavailable harness results reported separately.
* `analyze_results.py`: paired log contrasts d_i (both repetitions valid for A and B), stratified paired
  item bootstrap, workload-adjusted intercepts (exploratory), CV, reference start/end and block vs
  individual, effectiveness, illustrative 5/10/20% savings at 100 calls/day. No hypothesis tests.
  `--anonymize-copy DEST` writes a review copy without paths, user/host names or credentials.

## Deviations

| # | Deviation | Reason |
|---|---|---|
| D1 | Commas missing from PROMISE text, not restored | Source file |
| D2 | Llama token counts from the GGUF tokenizer | HF repo gated |
| D3 | Reload before each measured call + unmeasured 1-token request after each reload | No cache switch in Ollama; post-load GPU initialisation |
| D4 | BugsInPy environments: each bug's Python from conda-forge (3.7.4→3.7.3, 3.7.7→3.7.6), compiler added, requirement lines word-split, tests judged by exit code, per-run `HOME`/`PYTHONPATH` | Upstream image uses Python 3.12 for every bug and mis-handles `-e` requirements |
| D5 | BugsInPy sample = first 30 eligible in a seed-42 order | Cost; equivalent to sampling from the eligible pool |
| D6 | Prompt follows the protocol's component order ("Solve the task." included) | Protocol is authoritative |
| D7 | PROMISE responses with an explanation are scored on the label (first or last line, see Evaluation) (protocol: anything other than exactly F/NF is invalid); strict compliance reported separately | Authors' decision 2026-12-08; Llama 3.1 appends explanations (seen in the dry run) |

## Limitations

* Shared GPU nodes: machine-mode CPU/RAM energy can include other users' load; GPU energy is restricted to
  our device and cross-checked with NVML. RAPL is unreadable, so CPU energy is CodeCarbon's estimate.
* A call right after a reload costs ~0.5–2 s more on long prompts than in warm steady state; constant per
  call and equal for A/B, it inflates J/call and pulls ratios towards 1.
* Output-format compliance differs by model: Llama 3.1 appends an explanation to the PROMISE label, which
  adds output tokens (and energy) to its calls; reported, not corrected.
* Some BigCodeBench tests have no assertions (e.g. BigCodeBench/59); the sample is not re-selected.
* BigCodeBench inputs include BCB's native instruction. Model release dates/training cutoffs are missing
  from Ollama metadata; no contamination checks. Reference repeatability does not establish absolute accuracy.

## Reviewer-comment mapping

| Comment | Where |
|---|---|
| R2-C2, R2-C3 (measurement repeatability, short calls) | Reference workload, Table 3, Figure 1 |
| Instruction validity (meaning, FRE threshold) | Instructions, Table 1 |
| Workload confounding (tokens) | Adjusted contrasts, Table 4, Figure 2 |

## Checklist (protocol §9)

Manifest = 2,880 calls (completed, reference and retry counts reported separately); prompts differ only in
the instruction; settings fixed and logged per call; kWh→J and aggregation tested; blocks never stored as
individual rows; all outputs regenerate from raw data; failed/missing measurements and deviations documented.
