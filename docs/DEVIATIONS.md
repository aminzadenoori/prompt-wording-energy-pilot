# Deviations, limitations and reviewer mapping

## Deviations from the protocol

| # | Deviation | Reason |
|---|---|---|
| D1 | Commas are missing from the PROMISE text and are not restored | Defect in the source file |
| D2 | Llama token counts come from the tokenizer embedded in the model file | The Hugging Face repository is gated |
| D3 | The model is reloaded before every measured call, followed by one short unmeasured request | Ollama has no switch to disable its prompt cache; the first request after a load carries ~2 s of GPU start-up |
| D4 | BugsInPy environments: each bug's own Python version, a compiler, corrected requirement installation, tests judged by exit code | The upstream setup uses Python 3.12 for every bug and mis-installs some requirements |
| D5 | The BugsInPy sample is the first 30 eligible bugs in a seed-42 order | Cost; equivalent to sampling from the eligible pool |
| D6 | The prompt follows the protocol's component order (with "Solve the task.") | The protocol takes precedence over the manuscript |
| D7 | PROMISE answers that include an explanation are scored on the label when it is clearly stated on the first or last line; no label is inferred from wording. Strict "exactly F/NF" compliance is reported separately | Authors' decision, 8 Dec 2026: Llama 3.1 adds explanations |

## Limitations

* **Shared GPU nodes.** CPU and memory energy are measured for the whole machine, so they may include other
  users' load. GPU energy covers only our GPU and is cross-checked with the GPU's own counter. CPU energy
  is an estimate, because the CPU energy counters are not readable on the cluster.
* **Reload overhead.** A call right after a reload costs ~0.5–2 s more on long prompts than in a warm
  steady state. This is the same for A and B, so it raises the energy per call and pulls the B/A ratios
  towards 1, but it does not create differences between wordings.
* **Very short calls.** The GPU energy counter advances in steps of roughly 10 J. A call shorter than about
  0.1 s (e.g. a one-word PROMISE answer) can therefore read 0 J. The protocol treats such readings as
  invalid and retries the call (up to 3 attempts, all kept). Keeping only the non-zero attempt slightly
  overestimates the energy of the shortest calls. The number of affected calls is reported (Table 2
  retries; `summary.json` → `failed_attempt_reasons`).
* **Answer format.** Llama 3.1 adds explanations to its PROMISE labels, which adds output tokens and energy
  to its calls. This is reported, not corrected.
* **BugsInPy harness errors.** A patch is scored only if its checkout succeeds. In the main scoring, three patches
  could not be tested because cloning the project from GitHub failed (network error under about 95 parallel clones).
  They were re-scored once, independent of any outcome, and were then tested normally. The first results are kept
  in `results/evaluation/bugsinpy_results_before_retry.jsonl`.
* **Benchmark tests.** Some BigCodeBench tests contain no assertions (e.g. BigCodeBench/59). The sample was
  fixed in advance and is not changed.
* **Other.** BigCodeBench inputs include the benchmark's own short instruction (identical for A and B).
  Model release dates and training cutoffs are not available from the model metadata. There are no
  contamination checks. Stable reference measurements show repeatability, not absolute accuracy.

## Reviewer comments

| Comment | Where it is addressed |
|---|---|
| R2-C2, R2-C3: repeatability of the energy measurement, short calls | reference workload; Table 3; Figure 1 |
| Validity of the instruction pairs (meaning, readability threshold) | instruction checks; Table 1 |
| Token count as a confounder | workload-adjusted contrasts; Table 4; Figure 2 |

## Completion checklist (protocol §9)

* The run plan has exactly 2,880 calls. Completed, reference and retried calls are counted separately.
* A and B prompts differ only in the instruction (automatic check).
* Model settings are fixed and logged with every call.
* The energy conversion (kWh → J) and the aggregation are covered by unit tests.
* Reference blocks are stored only as blocks, never as individual calls.
* All tables and figures are regenerated from the raw data.
* Failed or missing measurements and all deviations are documented.
