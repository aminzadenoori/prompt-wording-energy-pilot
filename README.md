# SANER 2027 RR #437 — pilot replication package

Pilot for *The Energy of Saying It Differently: Prompt Wording and LLM Workflows in Software
Engineering* (Stage 1 revision). Implements `SANER_Pilot_Protocol_Operational.pdf` (7 Dec 2026).
The pilot characterises wording, energy-measurement repeatability and paired energy variability.
It does **not** test the registered hypotheses or select a linguistic metric from energy outcomes.

> Status: **preparation stage**. Items and instructions are prepared; human validation of the
> instruction pairs is pending; no inference has been run. Sections marked *pending* are filled as
> the pipeline proceeds.

## Design (protocol §1)

| Factor | Pilot |
|---|---|
| Datasets | PROMISE 30 (15 F / 15 NF), BigCodeBench-Instruct 30, BugsInPy 30 |
| Models (Ollama, 16-bit) | `qwen3.5:9b-bf16`, `llama3.1:8b-instruct-fp16`, `ministral-3:8b-instruct-2512-fp16`, `granite4.2:8b-bf16` |
| Instructions | 2 A/B pairs per dataset (6 pairs, 12 instructions) |
| Workflow / repeats | D1 only; 2 technical repetitions |
| Main calls | 90 × 4 × 2 × 2 × 2 = **2,880** (+120 reference calls) |

## Environment

* Python 3.12 venv, `requirements.txt` (pinned `pip freeze`).
* Ollama 0.40.21 in Apptainer: `containers/ollama.def`
  (`ollama/ollama@sha256:8079c3b9ed3c128e1eb2f5f59157f5ad895b7050eb8a9fcd4c06f496b282c3fd`),
  `OLLAMA_NUM_PARALLEL=1`, `OLLAMA_MAX_LOADED_MODELS=1`. Models pulled on the login node into a
  shared `OLLAMA_MODELS` directory (`containers/pull_models.sh`); digests in `data/provenance/models.json` (*pending*).
* GPU: one NVIDIA H200 NVL (driver 580.126.20) via Slurm `srun -p gpuq --gres=gpu:h200:1`.
* Test environments: Apptainer only (`containers/bugsinpy.def`, `containers/bcb.def`, *pending*).

## Commands

```bash
python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
python prepare_experiment.py promise              # PROMISE eligibility + sample
python prepare_experiment.py bcb                  # BigCodeBench v0.1.4 (pinned revision)
python prepare_experiment.py bugsinpy-candidates  # single-function BugsInPy bugs
python prepare_experiment.py metrics              # automatic checks + Table 1 metrics
python prepare_experiment.py eval-sheet           # blinded sheets for E1/E2
python prepare_experiment.py lock-validation      # after both sheets are returned
python -m pytest -q tests
```

## Data preparation

### PROMISE
Source: authors' `Promise_NFR_dataset.csv` (tab-separated; sha256 in `data/provenance/promise.json`).
625 rows (253 F / 368 NF labelled + 4 malformed). Item IDs `PROMISE-<file line>`.

* **Commas stripped in the source file** (0 commas; double spaces in their place). Not restored;
  whitespace collapsed. *Deviation from the original benchmark text.*
* 4 malformed rows (lines 191, 193, 409, 468: separator inside text, label lost) → ineligible.
* 37 mojibake rows repaired by reversing the misdecoding: 33 were UTF-8 read as **cp1252**, 4 as
  **cp1256** (e.g. `â€‌`, `â€کadd`). Every repair is verified (no residual markers) and logged in
  `data/provenance/promise_mojibake_repairs.csv`.
* Duplicates 108/109 and 501/506: first kept. Lines 427/461 identical text with conflicting labels → both excluded.
* Project distribution: **unavailable** (no project column).
* Eligible 251 F / 366 NF; 15 + 15 sampled with `random.Random(42)` (F first, then NF; pools sorted by line).

### BigCodeBench-Instruct
`bigcode/bigcodebench` split v0.1.4, revision `b74c0d0b…`. Task input is `instruct_prompt`
**verbatim**; note that it already contains BigCodeBench's own short instruction text
("…You should write self-contained code starting with: …"), which is held fixed across A/B.
Eligibility (canonical solution passes its tests twice in `bcb.sif`; prompt fits every context) *pending*.

### BugsInPy
Commit `11c5f1e` (501 bugs, 17 projects). Candidate rule: `bug_patch.txt` touches exactly one
non-test `.py` file and every removed line / insertion point falls inside one function of the
buggy file (deepest common enclosing `def`, decorators included; Python 3.12 `ast`). 275/501 are
candidates. Abbreviated commit IDs in `bug.info` are resolved to full SHAs (GitHub raw fetch, or a
local blobless mirror). Repair location = `file :: Qualified.name`. In-container eligibility *pending*.

Input template (`data/templates/bugsinpy_input.txt`, approved 2026-12-07): `File:` and
`Repair location:` header lines, then the verbatim function source (original indentation) in a
Python code block. No tests, no patch.

## Instructions and validation (protocol §2–5)

Candidates: `data/instructions/candidates.csv`. The protocol's six pairs are used verbatim except
PROMISE P2-B (23/31 words, 29.6% > 20%), replaced by revision r2 supplied by the authors
(generator: Claude Opus 5.5 chat, 2026-12-07). Generator identity and settings of the original
protocol pairs: **missing (not provided)**.

Text metrics (`pilot/textmetrics.py`): words = whitespace tokens stripped of edge punctuation that
contain a letter/digit; **hyphenated compounds count as one word**, their syllables are the sum of
the parts; sentences = `[.!?]` runs followed by whitespace/end, with `e.g.`, `i.e.`, `etc.`, `vs.`
not ending sentences; syllables from CMUdict (cmudict 1.1.3, first pronunciation) with a
deterministic rule-based fallback (no fallback was needed for any candidate); numerals get one
syllable per digit. FRE = 206.835 − 1.015·W/S − 84.6·Y/W on the instruction alone.

Descriptive metrics (not filters): sentence count, syllables/word, mean dependency distance
(spaCy 3.8 `en_core_web_sm` 3.8.0), mean Zipf frequency (wordfreq 3.1.1), per-model token counts
(Qwen/Ministral/Granite: pinned HF tokenizers; **Llama: tokenizer embedded in the Ollama GGUF**,
because the HF repo is gated), MIS (`s-nlp/Mutual_Implication_Score@532ad70`).

Blinded validation: `data/validation/eval_sheet_E1.csv`, `eval_sheet_E2.csv` (random pair order and
random A/B order per evaluator, no labels or scores); key in `data/validation/ab_key.csv`.
Main inference refuses to start unless every used pair is `accepted` in `validation_log.csv`.

## Deviations from the protocol

| # | Deviation | Authorised / reason |
|---|---|---|
| D1 | Five-minute Fibonacci CPU warm-up (§6 Step 3) **not run** | Authors' decision, 2026-12-07 |
| D2 | PROMISE text has commas stripped (source file defect), not restored | Source file |
| D3 | Llama token counts from the GGUF tokenizer, not the HF tokenizer | HF repo gated |

## Known limitations (to be confirmed in smoke tests)

* GPU nodes have 4 H200s and are shared with other jobs; CodeCarbon machine mode then includes
  other jobs' CPU/RAM load.
* RAPL energy counters are not readable on the compute nodes, so CodeCarbon CPU energy is a
  TDP-based estimate rather than a measurement.

## Reviewer-comment mapping

| Comment | Where addressed |
|---|---|
| R2-C2, R2-C3 (measurement repeatability) | Reference workload (§7), Table 3, Figure 1 — *pending* |
