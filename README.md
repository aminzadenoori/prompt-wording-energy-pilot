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

## Current status (8 Dec 2026, 10:00)

| Step | State |
|---|---|
| Item selection, instruction checks, frozen run plan | done |
| Test run on the GPU (all 4 models, all 3 tasks) | done, no technical failures |
| Main experiment (2,880 calls) | **running**: Qwen finished (720/720), Llama starting; expected to end this evening |
| Answer scoring | starts automatically after the main run |
| Tables and figures | after scoring |

## What the output looks like

When the run is finished, `results/analysis/` contains:

* **Table 1**: the instructions and their readability and length measures.
* **Table 2**: for each task, model and wording, the average energy per call, tokens, time and answer
  quality.
* **Table 3**: reference checks showing how stable the energy measurement was over each session.
* **Table 4**: the main result: how much more or less energy wording B uses than A (for example "B uses
  6% less energy"), with an uncertainty range, next to the change in answer quality.
* **Figures 1–3**: measurement variability, adjusted vs unadjusted comparisons, and the spread of the B-vs-A
  differences per task and model.

Every table is saved as CSV and LaTeX, and every figure as PDF. Example layouts and one real measured call
from the test run are shown in [docs/OUTPUTS.md](docs/OUTPUTS.md).

## Quick start

```bash
python run_experiment.py status        # progress of the main run
python analyze_results.py              # rebuild all tables and figures from results/ (no GPU needed)
python -m pytest -q tests              # unit tests
```

Setup and the full sequence of commands: [docs/REPRODUCE.md](docs/REPRODUCE.md).
Deviations from the protocol and known limitations: [docs/DEVIATIONS.md](docs/DEVIATIONS.md).
