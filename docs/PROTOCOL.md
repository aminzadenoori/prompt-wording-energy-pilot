# Protocol implementation

This package implements the operational pilot protocol (7 Dec 2026). Where the brief and the
protocol differ, the protocol is followed. Deviations are listed in [DEVIATIONS.md](DEVIATIONS.md).

## Design

| Factor | Pilot |
|---|---|
| Tasks | PROMISE 30 (15 F / 15 NF), BigCodeBench-Instruct 30, BugsInPy 30 |
| Models (Ollama, 16-bit) | `qwen3.5:9b-bf16`, `llama3.1:8b-instruct-fp16`, `ministral-3:8b-instruct-2512-fp16`, `granite4.2:8b-bf16` |
| Instructions | 2 A/B pairs per task |
| Workflow / repetitions | single prompt (D1); 2 technical repetitions |
| Main calls | 90 × 4 × 2 × 2 × 2 = **2,880** |
| Reference calls | per model and session boundary: 5 PROMISE + 5 BigCodeBench calls + 1 block of 5 PROMISE calls |

## 1. Items

All sampling uses seed 42, happens before any model is run, and the same items are used for every model,
pair and wording. Per-item verdicts: `data/items_*.csv`; sources and checksums: `data/provenance/`.

* **PROMISE**: the authors' CSV (625 rows). Malformed rows, duplicates and one pair with conflicting labels
  are excluded; 37 rows with broken character encoding are repaired. 15 F and 15 NF requirements are sampled.
* **BigCodeBench-Instruct** (v0.1.4): a task is eligible if its reference solution passes its own tests
  twice in the official test harness, with the network off. 1,115 tasks are eligible; 30 are sampled.
* **BugsInPy**: candidates are bugs whose fix changes a single function in a single file (275). A bug is
  eligible if its tests fail on the buggy version and pass on the fixed version, in two repeated runs.
  The sample is the first 30 eligible bugs in a seed-42 order (7 projects).

## 2. Instructions

Six A/B pairs (two per task), taken verbatim from the protocol except PROMISE P2-B. That one exceeded the
word-count limit and was replaced by a revision that meets it. Every pair passes the automatic checks:

* word count differs by at most 20%;
* Flesch Reading Ease differs by at least 20 points.

Further measures (sentence and syllable counts, dependency distance, word frequency, meaning-preservation
score MIS, token counts per model, metric runtimes) are reported descriptively in Table 1 and are not used
as filters. MIS is automatic and does not establish that A and B mean the same thing; the blinded two-evaluator
validation of the pairs was not performed (deviation D8 in [DEVIATIONS.md](DEVIATIONS.md)). Files: `data/instructions/`, `data/metrics/`.

## 3. Prompts

Each prompt is a single user message with this structure:

1. the task input;
2. the instruction (A or B);
3. the line "Solve the task.";
4. the required output format.

There is no system prompt and no conversation history. An automatic check confirms that each A/B prompt
pair differs only in the instruction. All prompts are frozen in `data/manifest/prompts/`.

## 4. Running the models

* One model at a time on one GPU, one request at a time (the server settings are verified at every start).
* Settings fixed for all calls: temperature 0, seed 42, context 16,384 tokens, output limit 4,096 tokens,
  "thinking" mode off.
* Fixed order: model by model; within each model and task, the order of items and pairs is shuffled for
  each repetition, and the A/B order within each pair is shuffled (seed 42). The run plan
  (`data/manifest/manifest_main.csv`) is checksum-verified and never regenerated.
* Ollama reuses cached prompts, which would make repeated or similar prompts look cheaper. The model is
  therefore reloaded before every measured call. Reloading happens outside the measurement.
* **Start checks** for each model stop the run before any data is collected if:
  * energy readings are invalid;
  * the 1-second sampling is not working;
  * the cache is not cleared;
  * a reasoning trace appears;
  * more than one GPU is visible.
* **Reference workload** at the start and end of each model's session, to check measurement stability.
* Calls that fail for technical reasons are retried up to 3 times with identical settings; every attempt
  is kept. Answers in the wrong format are kept and scored as failures.

## 5. Energy measurement

CodeCarbon (offline, 1-second sampling, Italy grid factor) measures GPU, CPU and memory energy for each call,
from just before the request to just after the response. The GPU's own energy counter (NVML) is read as a
cross-check. Energy is reported in joules (1 kWh = 3,600,000 J).

## 6. Scoring the answers

* **PROMISE**: the F/NF label; macro-F1 per wording and repetition, then averaged. If a model adds an
  explanation, the label is still scored when it is clearly stated on the first or last line (see D7).
* **BigCodeBench**: the code block is run against the task's tests in the official harness (pass@1).
* **BugsInPy**: the model's function replaces the buggy one in a fresh copy of the project. The patch is
  **plausible** if all of the bug's tests pass.
* Unanswerable or badly formatted answers count as failures. Technical failures and unavailable test
  results are reported separately.

## 7. Analysis

* **Paired energy contrast** per item: d = mean log energy of B − mean log energy of A, over the two
  repetitions (items need both repetitions valid for both wordings). It is summarised per task, model and
  pair as mean, spread and exp(mean d), the B/A energy ratio, with bootstrap uncertainty ranges.
* **Workload-adjusted contrast** (exploratory): the same contrast after accounting for differences in input
  and output length.
* **Measurement variability** (coefficient of variation) and reference-workload stability.
* **Answer quality** per wording, with A/B differences shown next to the energy ratios.
* An illustrative baseline: what 5/10/20% savings would mean at 100 calls per day.
* Descriptive only: no hypothesis tests.
