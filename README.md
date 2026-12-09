# Prompt wording and LLM energy: pilot study

Replication package for the pilot study of the SANER 2027 Registered Report *The Energy of Saying It
Differently: Prompt Wording and LLM Workflows in Software Engineering*.

## The question

When we ask a language model to do a software-engineering task, does the **wording of the instruction**
change how much **energy** the model uses, and how well it does the task?

This pilot checks that the measurement works before the full study. It measures how repeatable the energy
readings are and how much energy varies between two wordings of the same instruction. It does not test the
study's hypotheses.

## How the protocol works

1. **Three tasks, 30 items each**
   * PROMISE: classify a software requirement as functional (F) or non-functional (NF).
   * BigCodeBench: write a Python function from a description.
   * BugsInPy: repair a buggy function from a real open-source project.
2. **Two wordings per instruction.** Each task has two instruction pairs. In each pair, version A and
   version B mean the same thing but differ in readability. Everything else in the prompt is identical.
3. **Four open models**, run locally on one GPU (NVIDIA H200): Qwen 3.5 9B, Llama 3.1 8B, Ministral 3 8B
   and Granite 4.2 8B.
4. **Every combination, twice.** 90 items × 4 models × 2 pairs × 2 wordings × 2 repetitions = **2,880
   calls**, run one at a time in a fixed random order.
5. **Energy is measured for every call** (GPU, CPU and memory). Fixed reference calls run at the start and
   end of each model's session to check that the measurement stays stable.
6. **Answers are scored** with each benchmark's own tests: correct label, code passing its tests, or bug
   fix passing the project's tests.
7. **Analysis:** for each item, the energy of wording B is compared with wording A; the results are then
   summarised per task and model, next to the effect on answer quality.

The full procedure is in [docs/PROTOCOL.md](docs/PROTOCOL.md).

## What the output looks like

`results/analysis/` contains:

* **Table 1**: the instructions and their readability and length measures.
* **Table 2**: for each task, model and wording, the average energy per call, tokens, time and answer
  quality.
* **Table 3**: reference checks showing how stable the energy measurement was over each session.
* **Table 4**: the main result: how much more or less energy wording B uses than A (for example "B uses
  6% less energy"), with an uncertainty range, next to the change in answer quality.
* **Figures 1–3**: measurement variability, adjusted vs unadjusted comparisons, and the spread of the B-vs-A
  differences per task and model.

Every table is saved as CSV and LaTeX, and every figure as PDF. Table layouts and an example
measured call are shown in [docs/OUTPUTS.md](docs/OUTPUTS.md).

## Results

The pilot was run in full on 8 December 2026: all 2,880 calls completed with valid energy readings.
A compact summary of the findings (completeness, energy and carbon, measurement stability, B-vs-A energy changes
and answer quality) is in **[docs/RESULTS.md](docs/RESULTS.md)**. Every table and figure, with the exact model
versions and the exploratory analyses, is in **[docs/RESULTS_FULL.md](docs/RESULTS_FULL.md)**.

## Where the data is

| Folder | Contents |
|---|---|
| [`results/raw/`](results/raw/) | raw run traces: every call with its prompt, response, tokens, timings and energy readings (`main_calls.jsonl`), full answers (`responses/`), reference measurements and smoke checks |
| [`results/sessions/`](results/sessions/) | one folder per model session: run settings and the Ollama server log (gzipped) |
| [`results/evaluation/`](results/evaluation/) | scoring: `outcomes.csv` (one row per call) plus the BigCodeBench and BugsInPy test results and patched files |
| [`results/analysis/`](results/analysis/) | Tables 1–4 (CSV and LaTeX), Figures 1–3 (PDF and PNG) and `summary.json` |
| [`results/analysis/exploratory/`](results/analysis/exploratory/) | exploratory analyses (not part of the registered protocol): figures E1, E2 and E4, and tables E1–E5 |
| [`data/`](data/) | the sampled items, prompts, eligibility checks and provenance notes |

## Quick start

```bash
python analyze_results.py          # rebuild the protocol tables and figures from results/ (no GPU needed)
python exploratory_analysis.py     # exploratory analyses
python scripts/make_full_report.py # regenerate docs/RESULTS_FULL.md
python -m pytest -q tests   # unit tests
```

Setup and the full sequence of commands: [docs/REPRODUCE.md](docs/REPRODUCE.md).
Deviations from the protocol and known limitations: [docs/DEVIATIONS.md](docs/DEVIATIONS.md).
