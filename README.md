# SANER 2027 RR #437 — pilot replication package

Pilot study for the Stage 1 revision of *The Energy of Saying It Differently: Prompt Wording and LLM
Workflows in Software Engineering*. It implements `SANER_Pilot_Protocol_Operational.pdf` (7 Dec 2026;
"the protocol"). The pilot characterises instruction wording, energy-measurement repeatability and paired
energy variability. It does **not** test the registered hypotheses (H1–H3) or select a linguistic metric
from energy outcomes. Pilot item and instruction IDs are separate from the confirmatory study.

> **Status (2026-12-07):** preparation complete; instruction pairs accepted by the authors (see
> deviation D2); main inference job submitted. Results sections are filled in by `analyze_results.py`
> once inference and evaluation are finished.

## 1. Design (protocol §1)

| Factor | Pilot |
|---|---|
| Datasets | PROMISE 30 (15 F / 15 NF), BigCodeBench-Instruct 30, BugsInPy 30 |
| Models (Ollama, 16-bit) | `qwen3.5:9b-bf16`, `llama3.1:8b-instruct-fp16`, `ministral-3:8b-instruct-2512-fp16`, `granite4.2:8b-bf16` |
| Instructions | 2 A/B pairs per dataset (6 pairs, 12 instructions) |
| Workflow / repeats | D1 only; 2 technical repetitions |
| Main calls | 90 × 4 × 2 × 2 × 2 = **2,880** |
| Reference calls | 4 models × 2 boundaries × (5 PROMISE + 5 BCB + 1 block of 5 PROMISE) = **120** per single-session run |

## 2. Repository layout

```
README.md, requirements.txt, config.yaml
prepare_experiment.py     selection, eligibility, instruction metrics, eval sheets, validation, manifest
run_experiment.py         smoke tests, reference workload, paired D1 runs (resumable), evaluation
analyze_results.py        Tables 1-4, Figures 1-3 from results/ only (no GPU/HPC needed)
pilot/                    library code (text metrics, prompts, BugsInPy AST mapping, eligibility, metrics)
containers/               Apptainer definitions + in-container scripts (ollama, bugsinpy, bcb)
slurm/                    batch scripts (eligibility, main run)
tests/                    unit tests (FRE/word counts, AST mapping, prompt diff, verdicts, manifest)
data/                     items + provenance, instructions, metrics, validation, templates, manifest
results/                  raw JSONL logs, responses, sessions, evaluation, tables, figures
```

## 3. Environment and pins

| Component | Pin |
|---|---|
| Python (host) | 3.12.3 venv; `requirements.txt` (`pip freeze`) |
| Ollama | 0.40.21, `docker://ollama/ollama@sha256:8079c3b9ed3c…` → `containers/ollama.sif`; `OLLAMA_NUM_PARALLEL=1`, `OLLAMA_MAX_LOADED_MODELS=1` (verified from the server process environment at every session start) |
| Models | tags above; digests, templates, context lengths, capabilities in `results/sessions/*/session.json` |
| CodeCarbon | 3.3.3, `OfflineEmissionsTracker`, `tracking_mode=machine`, `measure_power_secs=1`, `country_iso_code=ITA` |
| GPU | NVIDIA H200 NVL, driver 580.126.20, Slurm `gpuq`, 1 GPU (shared node) |
| BigCodeBench | dataset `bigcode/bigcodebench` split v0.1.4 @ `b74c0d0b…`; harness image `bigcodebench/bigcodebench-evaluate:v0.2.4@sha256:a3cd34ec…` → `containers/bcb.sif` |
| BugsInPy | `soarsmu/BugsInPy` @ `11c5f1ee…`; image `containers/bugsinpy.sif` (python:3.12-slim-trixie @ `sha256:5b5fe805…`, uv 0.13.13, micromamba 2.10.0) |
| Text metrics | cmudict 1.1.3, spaCy 3.8.18 + `en_core_web_sm` 3.8.0, wordfreq 3.1.1, MIS `s-nlp/Mutual_Implication_Score@532ad70` |
| Tokenizers | Qwen/Ministral/Granite: HF repos at pinned revisions (`config.yaml`); Ministral with `fix_mistral_regex=True`; Llama: tokenizer embedded in the Ollama GGUF |
| Generation | temperature 0, seed 42, `num_ctx` 16384, `num_predict` 4096 (all checkpoints), `think: false` where supported, no system prompt added by us, no tools, no history, `stream: false` |

## 4. Exact commands

```bash
python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
apptainer build --fakeroot containers/ollama.sif   containers/ollama.def
apptainer build --fakeroot containers/bugsinpy.sif containers/bugsinpy.def
apptainer build --fakeroot containers/bcb.sif      containers/bcb.def
containers/pull_models.sh                                   # login node: pulls the 4 checkpoints

python prepare_experiment.py promise
python prepare_experiment.py bcb
python prepare_experiment.py bugsinpy-candidates
python prepare_experiment.py metrics
python prepare_experiment.py eval-sheet
python prepare_experiment.py accept-by-authors --date 2026-12-07   # see deviation D2
# BigCodeBench ground truth (compute node; see §5.2), then:
python prepare_experiment.py bcb-eligibility
sbatch slurm/bugsinpy_eligibility.sbatch                    # resumable
python prepare_experiment.py manifest                       # freezes prompts + 2,880-call manifest
sbatch slurm/main_run.sbatch                                # 20 h, resumable: resubmit to continue
python run_experiment.py status
python run_experiment.py evaluate                           # after all inference
python analyze_results.py                                   # tables + figures from results/
python -m pytest -q tests
```

## 5. Data preparation (protocol §6 Step 1)

All sampling uses seed 42, happens before inference, and the same items are reused across every model,
pair and formulation. Per-candidate verdicts with reasons: `data/items_*.csv`; provenance:
`data/provenance/*.json`.

### 5.1 PROMISE
Authors' `Promise_NFR_dataset.csv` (sha256 in provenance). 625 rows: 253 F / 368 NF labelled + 4 malformed
(the manuscript's 255/370 counts include the malformed rows' original labels).
* **Commas stripped in the source file** (0 commas; double spaces in their place). Not restored;
  whitespace collapsed (deviation D3).
* 4 malformed rows (lines 191, 193, 409, 468; separator inside text) → ineligible.
* 37 mojibake rows repaired by reversing the misdecoding (33 cp1252, 4 cp1256), each verified and logged.
* Duplicates 108/109, 501/506: first kept. 427/461: identical text, conflicting labels → both excluded.
* Project distribution: **unavailable** (no project column).
* Eligible 251 F / 366 NF → 15 + 15 sampled within class.

### 5.2 BigCodeBench-Instruct
* Task input = `instruct_prompt` verbatim. It contains BigCodeBench's own short instruction ("…You
  should write self-contained code starting with: …"), held fixed across A/B.
* Eligibility: the official `bigcodebench.gen.util.trusted_check` (what `--check_gt_only` runs) on
  `complete_prompt + canonical_solution` vs. the task tests, default limits, **network disabled**, run
  **twice** on a compute node (`containers/bcb_gt_check.py`). 1,115 pass both runs; 24 fail both; 1 flaky.
  A first attempt on the login node failed for every task because the node's hard stack limit (8 MB) is
  below the harness's 10 MB; it is kept as `external/bcb_gt_work/bcb_gt_attempt1_*` and not used.
* Input length: every task fits (max 1,406 prompt tokens). 30 sampled from the 1,115 eligible.

### 5.3 BugsInPy
* 501 bug directories at the pinned commit (manuscript: 493). Single-function candidates: the patch
  touches one non-test `.py` file and every changed line/insertion point lies in one function of the
  buggy file (deepest common enclosing `def`, decorators included; Python 3.12 `ast`) → 275 candidates.
  Repair location = `file :: Qualified.name`.
* Input template (approved 2026-12-07): `File:` and `Repair location:` header lines, then the verbatim
  buggy function (original indentation) in a Python code block. No tests, no patch.
* Input length: prompt + 128-token template margin + `num_predict` ≤ `num_ctx`, and the function ≤ 3,584
  tokens (it must fit in the output limit) → 273/275.
* Eligibility harness (`containers/bugsinpy_harness.sh` in `bugsinpy.sif`): BugsInPy's own checkout;
  compile replicated per bug; every `run_test.sh` command run twice per version and judged by **exit
  code**. Eligible = all commands pass on the fixed version (both repeats) and ≥1 fails on the buggy
  version with the same failing set in both repeats. A missing test runner (exit 127) is never eligible.
* Sampling: candidates in one seed-42 random order; the harness runs along it and the sample is the
  first 30 eligible (equivalent to a simple random sample of 30 from the eligible pool). Later candidates
  are recorded as "not evaluated".
* Project distribution of the sample: `data/provenance/bugsinpy.json`.

## 6. Instructions and validation (protocol §2–5)

* Candidates: `data/instructions/candidates.csv`. The six protocol pairs are verbatim except PROMISE P2-B
  (23/31 words, 29.6%), replaced by r2 (generator: Claude Opus 5.5 chat, 2026-12-07; 28 words, 19.6%).
  Generator identity/settings of the protocol pairs: **missing (not provided)**.
* Text metrics (`pilot/textmetrics.py`): words = whitespace tokens stripped of edge punctuation containing
  a letter/digit; **hyphenated compounds = one word**, syllables summed over parts; sentences = `[.!?]`
  runs followed by whitespace/end (`e.g.`, `i.e.`, `etc.`, `vs.` do not end sentences); syllables from
  CMUdict (first pronunciation), deterministic rule fallback (not needed for any candidate); numerals: one
  syllable per digit. Word counts reproduce the protocol's counts exactly.
* Automatic checks: all six pairs pass (ΔW 4.3–19.6%, ΔFRE ≥ 45.6). Values: `data/metrics/pairs_auto.csv`.
* Descriptive metrics + runtimes (Table 1 inputs): `data/metrics/formulations.csv`,
  `data/metrics/metrics_provenance.json` (1 warm-up + 10 timed repetitions, median; loading excluded).
  MIS is computed for every candidate and is not a filter. The MIS package's `compute()` fails under
  numpy ≥ 2.5 (scalar conversion); the identical model call is re-implemented in `pilot/metrics.py`.
* Validation: blinded sheets were generated (`data/validation/eval_sheet_E1/E2.csv`) but **not returned**;
  the authors accepted all six pairs on 2026-12-07 (`validation_log.csv`, E1/E2 = "not performed";
  deviation D2). Main inference refuses to start unless every used pair is "accepted".

## 7. Execution (protocol §6 Steps 2–5, §7)

* **Prompt (D1):** one user message: task input → task instruction (A|B) → "Solve the task." →
  output-format block; model's own chat template; no system message added by us (a checkpoint's
  built-in default system prompt, if any, is recorded in `session.json` and is identical for A and B).
  Prompts are frozen in `data/manifest/prompts/`; an automated check verifies that each A/B pair differs
  only in the instruction span.
* **Manifest:** `data/manifest/manifest_main.csv` (2,880 rows; keys dataset, item, checkpoint, pair,
  formulation, workflow D1, repetition). Sessions run model by model (config order); dataset blocks in
  fixed order; within each dataset–model block item/pair order is shuffled separately for each repetition
  round and A/B order within each matched pair (one seed-42 RNG). Frozen once, checksum-verified at every
  start, never regenerated.
* **Cross-request cache:** Ollama offers no switch to disable prompt/KV-cache reuse. The model is
  therefore **unloaded and reloaded before every measured individual call** (outside the measurement
  window), followed by one unmeasured warm-up request ("Reply with the single word: ready", 1 output token)
  that absorbs the ~2 s lazy GPU initialisation of the first request after a load (probe:
  `data/provenance/gpu_probe_20261207.txt`). The warm-up text shares no content with any task prompt, so it
  cannot pre-fill the cache for the measured call. Smoke tests verify that without reload a repeated prompt is partly served from cache and that
  with reload it is evaluated in full; every call records `prompt_eval_count` and Ollama's load duration
  (a reload inside the window is a technical failure). Within a reference *block* (5 identical
  consecutive calls measured as one unit) reload is impossible; per-call counts are recorded.
* **Energy:** CodeCarbon task per measured unit, started immediately before the HTTP request and stopped
  immediately after the response; CPU/GPU/RAM/total kWh and J (×3,600,000), CO₂e separate. NVML cumulative
  GPU energy counter read before/after as complementary evidence. Each record carries the number of 1-s
  monitor ticks and the largest gap (sampling verification).
* **Smoke tests (each session start; failure aborts before paired data):** server env sequential; 1-s
  sampling (5-s idle window); no reasoning trace (all models); finite positive energy; chat-template
  overhead from `prompt_eval_count` vs. tokenizer; load outside window; cache disabling; exactly one GPU
  visible to NVML/CodeCarbon. Results: `results/raw/smoke.jsonl`.
* **Reference workload:** at the start and end of every session: 5 individual PROMISE calls, 5
  individual BCB calls (fixed items, P1-A, chosen with seed 42 before measurement,
  `data/manifest/reference_plan.json`) and one block of 5 identical PROMISE calls (stored only as a block,
  with total/5). Segment order randomised per boundary.
* **Logging:** append-only `results/raw/main_calls.jsonl` (one record per attempt: request body,
  response, thinking, energy components, CO₂e, tokens, latency, window duration, timestamps, cache
  diagnostics, invalid/truncation/reasoning flags, session ID, status, attempt), response files in
  `results/raw/responses/`, session environment in `results/sessions/`. Invalid outputs are retained.
  Technical failures (request errors, nonfinite/non-positive energy, reload inside the window) are retried
  up to 3 times with identical settings; all attempts are kept.
* **Resume:** completed calls are skipped; a new session measures its own start/end boundaries
  (extra reference calls, reported separately).

## 8. Evaluation and analysis (protocol §8)

* PROMISE: response must be exactly `F` or `NF`; macro-F1 per formulation × repetition, averaged.
* BigCodeBench: exactly one fenced code block; pass@1 with the official harness in `bcb.sif`, network
  disabled, exactly as `bigcodebench.evaluate` does for one sample: `sanitize(block, entry_point)` then
  `untrusted_check` with the default limits and the task's ground-truth time (pass 1 of
  `data/eligibility/bcb_gt.jsonl`; 20 s if none) (`containers/bcb_eval_check.py`).
* BugsInPy: exactly one fenced code block; the function at the repair location is replaced (AST span,
  re-indented) in a fresh buggy checkout; **plausible** = all of the bug's `run_test.sh` commands pass
  (manuscript: "applies and passes predefined tests"). The model's function of that name (outermost
  definition, with its decorators) replaces the original span; a block without that function, or a file
  that no longer parses, is a failure. One test run per patched file (`eval_test_repeats`); byte-identical
  patched files (e.g. the two repetitions at temperature 0) are evaluated once.
* Run with `sbatch slurm/evaluate.sbatch` (CPU only; resumable) → `results/evaluation/outcomes.csv`.
* Invalid responses count as failures; technical failures are reported separately; unavailable harness
  results are reported as unavailable.
* `analyze_results.py`: paired log-energy contrasts d_i, workload-adjusted contrasts (exploratory),
  CV summaries, reference start/end and block-vs-individual comparisons, effectiveness, illustrative
  savings baseline; Tables 1–4 (CSV + LaTeX), Figures 1–3 (PDF); no hypothesis tests.

## 9. Deviations from the protocol

| # | Deviation | Reason / authorisation |
|---|---|---|
| D1 | Five-minute Fibonacci CPU warm-up (§6 Step 3; manuscript III-D) **not run** | Authors' decision, 2026-12-07 |
| D2 | Instruction pairs accepted **without** the two blinded independent evaluators (§2, §5); E1/E2 recorded as "not performed" | Authors' decision, 2026-12-07 |
| D3 | PROMISE text has commas stripped (source-file defect), not restored | Source file |
| D4 | Llama token counts from the GGUF tokenizer, not the HF tokenizer | HF repo gated |
| D5 | Cross-request cache disabled by unloading/reloading the model before each measured call (no Ollama switch exists); not possible inside reference blocks | Ollama limitation |
| D6 | BugsInPy environment: each bug's recorded Python version from conda-forge (3.7.4→3.7.3, 3.7.7→3.7.6 nearest available), compiler added, requirement lines word-split (`-e git+…` installs), tests judged by exit code, per-run `HOME`/`PYTHONPATH` | Upstream image uses Python 3.12 for every bug and its scripts mis-handle `-e` requirements and shared state |
| D7 | BugsInPy sample = first 30 eligible in a seed-42 order (harness not run on all candidates) | Cost; statistically equivalent to sampling from the eligible pool |
| D9 | One unmeasured warm-up request after every reload, outside the measurement window | Probe 2026-12-07: first request after a load carries ~2 s of one-off GPU initialisation that would otherwise be charged to every measured call |
| D8 | Text prompt structure follows the protocol's revised component order (role line "Solve the task." included); manuscript Table III describes D1 only in prose | Protocol is authoritative |

## 10. Limitations

* **Shared GPU nodes** (4 × H200 per node; accepted by the authors). CodeCarbon machine mode counts the
  whole machine's CPU and RAM, so other users' jobs can inflate CPU/RAM energy. GPU energy is restricted to
  our GPU (smoke test requires exactly one visible device); NVML counter readings are reported alongside.
* **Post-reload overhead.** Reloading before every call is the only way to avoid Ollama's multi-prompt
  cache (probe 3). Even with the warm-up request, a call right after a reload costs ~0.5–2 s more on long
  prompts than in a warm steady state (`data/provenance/gpu_probe2_3_20261207.txt`). The overhead is roughly
  constant per call and identical across A/B variants; it inflates absolute J/call and compresses ratios
  towards 1, but does not create differences between variants.
* **Weak benchmark tests.** Some BigCodeBench tests contain no assertions (e.g. BigCodeBench/59 only calls
  the function under mocks; a `pass` stub passes). The sample is fixed in advance and is not re-selected on
  outcomes; pass@1 is reported as the official harness defines it.
* **RAPL is not readable** on the compute nodes: CodeCarbon's CPU energy is a model-based estimate (see
  `session.json` → `meter.codecarbon_hardware`), not a measurement.
* PROMISE is classified without the original commas; BigCodeBench inputs include BCB's native instruction.
* Model release dates and training cutoffs are not available from Ollama metadata and are recorded as
  missing; contamination checks are not performed in the pilot.
* Repeatability and agreement of the reference workload do not establish absolute accuracy.

## 11. Reviewer-comment mapping

| Comment | Where addressed |
|---|---|
| R2-C2, R2-C3 (energy measurement repeatability, short calls) | Reference workload (§7 of the protocol; README §7), Table 3, Figure 1 |
| Instruction validity (meaning preservation, FRE threshold) | README §6, Table 1, `data/validation/` (note D2) |
| Workload confounding (tokens) | Workload-adjusted contrasts, Table 4, Figure 2 |

## 12. Before-delivery checklist (protocol §9)

Verified in code (`tests/`, `check_gates`, `analyze_results.py`) and reported in `results/`:
manifest = 2,880 planned calls (completed, reference and retry counts reported separately); prompts
differ only in the instruction span; settings fixed (request bodies logged per call); kWh→J conversion and
aggregation; block measurements stored only as blocks; all outputs regenerated from raw data; failed and
missing measurements and all deviations documented. An anonymised review copy (no credentials,
hostnames, usernames or absolute paths) is produced by `analyze_results.py --anonymize-copy`.
