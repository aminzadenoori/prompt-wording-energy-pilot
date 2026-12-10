# Deviations, limitations and checks

## Deviations from the protocol

| # | Deviation | Reason |
|---|---|---|
| D1 | Commas are missing from the PROMISE text and are not restored | Defect in the source file |
| D2 | Llama token counts come from the tokenizer embedded in the model file | The Hugging Face repository is gated |
| D3 | The model is reloaded before every measured call, followed by one short unmeasured request | Ollama has no switch to disable its prompt cache; the first request after a load carries ~2 s of GPU start-up |
| D4 | BugsInPy environments: each bug's own Python version, a compiler, corrected requirement installation, tests judged by exit code | The upstream setup uses Python 3.12 for every bug and mis-installs some requirements |
| D5 | The BugsInPy sample is the first 30 eligible bugs in a seed-42 order | Cost; equivalent to sampling from the eligible pool |
| D6 | The prompt follows the protocol's component order (with "Solve the task.") | The protocol takes precedence over earlier descriptions of the design |
| D7 | PROMISE answers that include an explanation are scored on the label when it is clearly stated on the first or last line; no label is inferred from wording. Strict "exactly F/NF" compliance is reported separately (Table 2; figures D2 and D5) | Authors' decision, 8 Dec 2026: Llama 3.1 adds explanations |
| D8 | The blinded validation of the instruction pairs by two independent evaluators (protocol §2 and §5) was not performed. The pairs were accepted by the authors on the automatic checks alone (word count, Flesch Reading Ease) | Authors' decision, 7 Dec 2026. The evaluator sheets were prepared but not returned (`data/validation/lock.json`, `validation_log.csv`) |
| D9 | The 300-s CPU warm-up before the measurements (protocol §6, step 3) was not run | Authors' decision, 7 Dec 2026; set in `config.yaml` (`cpu_warmup.enabled: false`) and recorded in every `results/sessions/*/session.json` |

The run-time records use an earlier internal numbering:
- "deviation D1" in `session.json` and `run_experiment.py` is D9 here, the omitted CPU warm-up;
- "deviation D9" in `config.yaml` is D3 here, the warm-up request after each reload.

## Limitations

* **Semantic equivalence of A and B is not established.** MIS is an automatic score of mutual implication between
  the two texts. It is reported descriptively and does not show that A and B mean the same thing. No independent
  blinded check exists (D8). MIS is low for both PROMISE pairs (0.12 and 0.18) and 0.86–0.96 for the others
  (Table 1, figure A3).
* **Shared GPU nodes.** CPU and memory energy are measured for the whole machine, so they may include other
  users' load. GPU energy covers only our GPU and is cross-checked with the GPU's own counter. CPU energy
  is an estimate, because the CPU energy counters are not readable on the cluster.
* **No CPU warm-up (D9).** Measurements began without the planned CPU warm-up. The first calls of a session may
  therefore run in a different thermal and frequency state from later ones. The reference calls at the start and
  end of each session (Table 3, figure B1) show the drift over a session, but they cannot separate this effect from
  other sources of drift.
* **Reload overhead.** Each measured call follows a reload and an unmeasured warm-up request (D3). Calls right after
  a reload may still cost ~0.5–2 s more on long prompts than in a warm steady state. This overhead is part of every
  measured call and raises the energy per call. Whether it is the same for A and B, and how it affects the B/A
  ratios, was not measured. It may differ with prompt or answer length, so it may bias the ratios in either
  direction.
* **Blocks vs individual calls.** Five PROMISE calls run back-to-back in a block cost less energy per call than
  individual calls (Table 3). The two conditions differ in several ways:
  - individual calls are each preceded by a reload and a warm-up request; calls inside a block are not;
  - later calls in a block may reuse the prompt cache (figure B2: the first call of a block is 4–26 times slower
    than the others).

  The existing data cannot separate these contributions. The difference is therefore not evidence of a fixed
  per-call overhead of any particular origin.
* **Very short calls.**
  - The GPU energy counter advances in steps of roughly 10 J, so a call shorter than about 0.1 s (e.g. a one-word
    PROMISE answer) can read 0 J. The protocol treats such readings as invalid and retries the call (up to 3
    attempts, all kept).
  - 15 attempts were rejected in this way, for 12 calls (Llama and Ministral on PROMISE). Every final call has a
    valid energy reading (figure B3).
  - Keeping only the non-zero attempt may slightly overestimate the energy of the shortest calls.
  - CodeCarbon samples power once per second. Most PROMISE calls end before the first periodic sample (figure B3),
    so their energy rests on the reading taken when the measurement stops. A missing periodic sample is not a
    missing measurement.
* **Token counts and energy.** Energy differences between A and B are strongly associated with differences in
  output length (figure C2). This is an association: the data do not show that the wording changes energy through
  answer length, or by any other route.
* **Workload-adjusted contrasts.** The adjusted contrast (Table 4, Figure 2) is a conditional association: the
  B − A contrast expected at zero token difference under a linear model. It is not a causal direct effect of the
  wording. It is estimable for three combinations only.
* **Answer format.** Llama 3.1 adds explanations to its PROMISE labels, which adds output tokens and energy
  to its calls.
  - Strict compliance ("exactly F or NF") and recoverable predictions (a label stated next to extra text) are kept
    apart: figures D2 and D5, Table 2.
  - Effectiveness in the analysis uses the relaxed rule (D7). Under the strict rule, Llama's macro-F1 is much
    lower (figure D5).
* **BugsInPy harness errors.** A patch is scored only if its checkout succeeds. In the main scoring, three patches
  could not be tested because cloning the project from GitHub failed (network error under about 95 parallel clones).
  They were re-scored once, independent of any outcome, and were then tested normally. The first results are kept
  in `results/evaluation/bugsinpy_results_before_retry.jsonl`.
* **Benchmark tests.** Some BigCodeBench tests contain no assertions (e.g. BigCodeBench/59). The sample was
  fixed in advance and is not changed.
* **Other.**
  - BigCodeBench inputs include the benchmark's own short instruction, identical for A and B.
  - Model release dates and training cutoffs are not available from the model metadata.
  - There are no contamination checks.
  - Stable reference measurements show repeatability, not absolute accuracy.

## Analyses added after the run

These analyses were added after the pilot run and are not part of the registered protocol analysis (§8). They are
labelled in [FIGURES.md](FIGURES.md):
- **Descriptive figures:** A1–A3, B1–B3, C1, C2 and D1–D5.
- **Exploratory figures:** E1 and E6.
- **Sensitivity analysis:** S1–S5, in [SENSITIVITY.md](SENSITIVITY.md).

None of them adds a hypothesis test, a significance marker or a p-value.

## Checks and where they are reported

| Check | Where it is reported |
|---|---|
| Repeatability of the energy measurement, short calls | reference workload; Table 3; Figure 1; figures B1–B3 |
| Instruction pairs: readability difference and word-count limit (automatic) | instruction checks; Table 1; figures A1–A3 |
| Instruction pairs: same meaning (blinded evaluation) | not performed (D8) |
| Token count as a confounder | workload-adjusted contrasts (conditional associations); Table 4; Figure 2 |
| Output compliance, strict vs relaxed | Table 2; figures D2 and D5 |

## Completion checklist (protocol §9)

* The run plan has exactly 2,880 calls. Completed, reference and retried calls are counted separately.
* A and B prompts differ only in the instruction (automatic check).
* Model settings are fixed and logged with every call.
* The energy conversion (kWh → J) and the aggregation are covered by unit tests.
* Reference blocks are stored only as blocks, never as individual calls.
* All tables and figures are regenerated from the raw data.
* Failed or missing measurements and all deviations are documented.
