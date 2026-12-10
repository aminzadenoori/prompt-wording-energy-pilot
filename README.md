# Prompt wording and LLM energy: pilot study

Replication package for a pilot study on how the wording of an instruction relates to the energy that language
models use on software-engineering tasks, and to how well they do the task.

**This pilot tests the measurement, not the hypotheses.** It checks:
- how the two wordings of each instruction were built and how they differ;
- whether the energy readings are repeatable;
- which contrasts are estimable;
- whether the planned main study has enough items to detect differences of the size seen here.

The registered pilot analysis (protocol §8) produces Tables 1–4 and Figures 1–3. Every other figure was added after
the run and is labelled as descriptive, exploratory or sensitivity analysis in [docs/FIGURES.md](docs/FIGURES.md).
No figure shows a significance marker or a p-value.

## In two minutes

| | |
|---|---|
| **Design** | 3 tasks × 30 items × 4 models × 2 instruction pairs × 2 wordings (A, B) × 2 repetitions = **2,880 calls** |
| **Tasks** | PROMISE (classify a requirement as F/NF), BigCodeBench (write a function), BugsInPy (repair a bug) |
| **Models** | Qwen3.5-9B, Llama-3.1-8B-Instruct, Ministral-3-8B-Instruct-2512, Granite-4.2-8B; 16-bit, Ollama, one NVIDIA H200 |
| **Energy** | CodeCarbon per call (GPU + CPU + RAM; 1-s sampling), GPU cross-checked with NVML; 1.24 kWh and 352 g CO₂e in total |
| **Completeness** | 2,880 of 2,880 calls with a valid energy reading; all 720 item pairs complete; 15 rejected attempts (0 J on the GPU) retried and kept |
| **Contrast** | per item, d = log E(B) − log E(A); reported as exp(mean d), the ratio of geometric means, with a 95% paired item bootstrap interval (2,000 resamples, seed 42, stratified by PROMISE class) |
| **Effectiveness** | macro-F1 (PROMISE), pass@1 (BigCodeBench), plausible-patch rate (BugsInPy) |
| **Main deviations** | no blinded semantic validation of the pairs (D8); no CPU warm-up (D9); relaxed PROMISE parsing (D7); all in [docs/DEVIATIONS.md](docs/DEVIATIONS.md) |

### Main findings

1. **Instruction construction.** Every pair passes the automatic checks: B is at least 20 Flesch points easier than
   A, and the word counts differ by at most 20%.
   - The automatic meaning-preservation score MIS is 0.86–0.96 for the BigCodeBench and BugsInPy pairs and only
     0.12 and 0.18 for the two PROMISE pairs.
   - MIS does not establish semantic equivalence, and the planned blinded two-evaluator validation was not
     performed (D8).
2. **Measurement stability.** Readings are repeatable for calls of a second or more and much less so for very
   short calls.
   - Two repetitions of the same call differ by a median CV of 0.8–2.1% on BigCodeBench and BugsInPy, and 8–16% on
     PROMISE, whose calls last about 0.4 s.
   - Reference calls drift by at most 3.5% between session start and end on BigCodeBench, and by −24% to +29% on
     PROMISE.
   - Most PROMISE calls end before CodeCarbon's first periodic sample. Their energy is still measured, from the
     reading taken when the measurement stops.
3. **Estimability.** A and B differ by a constant 0–4 input tokens. The workload-adjusted contrast is therefore
   estimable for only three BigCodeBench P1 combinations (Figure 2). Where it is estimable, it is a conditional
   association, not a causal direct effect.
4. **Statistical sensitivity.** These values hold under the pilot variances and the assumed dependence structure,
   and change if those assumptions do not hold.
   - The minimum detectable effect of H1 at 80% power and α = .05/3 is 2.6–3.4% in geometric-mean energy. With
     125 or 96 eligible BugsInPy items it rises to about 2.9–3.4%.
   - For H2 and H3 the variances are assumed: the minimum detectable effect is at most 27% for an item-level SD up
     to 1.
   - The eligible BugsInPy pool may be smaller than the planned 160 items: about 125 (96–154).
5. **Energy B vs A.** The ratio ranges from 0.52 (Ministral, BugsInPy P1) to 2.12 (Llama, PROMISE P2). No direction
   holds across tasks or models, and most intervals at 30 items are wide.
6. **Energy and output length.** Within each task and model, the item-level change in output tokens and the energy
   ratio are strongly associated, with Spearman ρ of 0.87–0.97. The exception is Qwen on BugsInPy (0.58), and three
   PROMISE models never change their output length. This is an association, not evidence of a causal path.
7. **Effectiveness and output compliance.**
   - Most combinations change effectiveness by at most ±0.1. Qwen on PROMISE P2 falls from 0.97 to 0.62.
   - Llama on PROMISE breaks the strict "one label" format in 65% (A) and 88% (B) of its answers.
   - The analysis scores such answers on a clearly stated label (D7). Under strict parsing, Llama's macro-F1 is
     0.06–0.53 instead of 0.62–0.72 (figure D5).

## Start here: figures by what the pilot checks

All figures, with captions, status and data files, are in [docs/FIGURES.md](docs/FIGURES.md).

### 1. Instruction construction

**A3: how B differs from A.** For each instruction pair, the B − A differences in readability, length, word
frequency and syntax, with the automatic MIS score. MIS is not a validation of equivalence (D8).

![A3](results/analysis/figures/a3_linguistic_characteristics.png)

### 2. Measurement stability

**Figure 1 (registered): repeatability against call duration.** Variation between the two repetitions of a call.
Calls shorter than the 1-s CodeCarbon sampling interval (dashed line) vary most.

![Figure 1](results/analysis/figure1_cv_vs_duration.png)

**B3: measurement diagnostics.** For each task and model:
- calls with no periodic CodeCarbon sample (these still have an energy measurement);
- zero GPU readings and retries;
- calls without a valid energy measurement (none).

![B3](results/analysis/figures/b3_measurement_diagnostics.png)

### 3. Estimability

**Figure 2 (registered): where the workload-adjusted contrast exists.** The top panel shows which combinations
allow the adjustment for token differences. The bottom panel compares the adjusted and unadjusted contrasts where
both exist.

![Figure 2](results/analysis/figure2_adjusted_vs_unadjusted.png)

### 4. Statistical sensitivity

**S2: power of the planned confirmatory tests.** Power against the size of the energy difference, under the
variance projected from the pilot (blue), the observed variance (orange) and assumed SDs (grey).

![S2](results/analysis/sensitivity/figure_s2_power_curves.png)

**S5: minimum detectable effect of H1 against the number of eligible items.** Shown under the projected,
observed and assumed SDs.

![S5](results/analysis/sensitivity/figure_s5_sample_size_vs_mde.png)

### 5. The energy contrast itself

**C1: energy of B relative to A, all 24 combinations.** Each point is the ratio of geometric means, from the
registered Table 4, and the bar its 95% paired bootstrap interval. Left of 0 means B used less energy.

![C1](results/analysis/figures/c1_paired_energy_ratios.png)

## Where each question is answered

| Question | Where |
|---|---|
| How do A and B differ? Was meaning preservation validated? | Table 1; A1–A3; [DEVIATIONS.md](docs/DEVIATIONS.md) D8 |
| Is the energy measurement repeatable? Does it drift? Are any readings missing? | Table 3; Figure 1; B1–B3 |
| Which contrasts are estimable, and what does the adjusted contrast mean? | Table 4; Figure 2 |
| Can the main study detect differences of this size, and under which assumptions? | [SENSITIVITY.md](docs/SENSITIVITY.md); S2–S5 |
| How much more or less energy does B use than A? | Table 4; C1; Figure 3 (every item); E1 |
| How are energy and output length associated? | C2 |
| Does the wording change effectiveness or output compliance? | D1; D2; D3; D5 (strict vs relaxed parsing) |
| How do energy and effectiveness change together? | D4 |
| What deviated from the protocol, and what are the limits? | [DEVIATIONS.md](docs/DEVIATIONS.md) |

## All figures

R: registered protocol analysis · D: descriptive, added after the run · X: exploratory · S: sensitivity analysis,
added after the run.

| Group | Figure | | What it shows |
|---|---|---|---|
| Instructions | A1 | D | Flesch Reading Ease of A and B for each instruction pair |
| | A2 | D | instruction length in words and in each model's tokens |
| | A3 | D | B − A differences in readability, length, word frequency and syntax, with MIS |
| Measurement | Figure 1 | R | variation between repetitions against call duration |
| | B1 | D | reference calls at session start and end |
| | B2 | D | duration of the five calls in a reference block (the first is 4–26 times slower; cause not identifiable) |
| | B3 | D | zero GPU readings, retries, calls without periodic samples, calls without valid energy |
| Energy | C1 | D | B/A energy ratios of Table 4 with 95% intervals |
| | Figure 2 | R | where the workload-adjusted contrast is estimable, and adjusted vs unadjusted |
| | Figure 3 | R | B/A ratio of every item, with median and interquartile range |
| | C2 | D | output-token difference vs energy ratio, per item (association) |
| | E1 | X | mean energy per call under A and B, per model and pair (log scale) |
| Effectiveness | D1 | D | effectiveness under A and B on a common 0–1 axis, per repetition |
| | D2 | D | strict-valid, relaxed-only and invalid outputs |
| | D3 | D | calls stopped at the output limit (Granite only) |
| | D4 | D | effectiveness change vs energy ratio, uncertainty on both axes |
| | D5 | D | PROMISE macro-F1 under strict and relaxed output parsing |
| Sensitivity | S2 | S | power curves of H1–H3 |
| | S3 | S | minimum detectable effect against the item-level SD |
| | S4 | S | power of H2/H3 by SD and correlation, at a 10% difference |
| | S5 | S | minimum detectable effect against the number of BugsInPy and PROMISE items |
| Supplementary | S1 | S | normal Q–Q plots of the item contrasts |
| | E6 | X | energy of every item under A vs B |

Format:
- every figure is a vector PDF and a 300-dpi PNG, with a data file of the values it plots;
- fonts are embedded (STIX, Times-compatible);
- ratio axes are logarithmic;
- colours are fixed: wording A is light grey and B dark grey; each model has its own colour and marker, chosen to
  stay distinguishable under colour-vision deficiency.

## How the protocol works

1. **Three tasks, 30 items each**, sampled in advance with seed 42.
2. **Two wordings per instruction.** Each task has two instruction pairs. In each pair, A and B were written to say
   the same thing with different readability. That they do was checked only by the automatic MIS score, not by
   blinded evaluators (D8). Everything else in the prompt is identical, which is checked automatically.
3. **Four open models**, run locally with fixed settings (temperature 0, seed 42, output limit 4,096 tokens),
   logged with every call.
4. **Every combination twice**, one call at a time, in a fixed random order. The model is reloaded before every
   measured call and receives one short unmeasured request (D3). The planned CPU warm-up was not run (D9).
5. **Energy for every call.** Blocks of fixed reference calls run at the start and end of each model's session.
6. **Scoring with each benchmark's own tests.**
7. **Analysis per item:** B is compared with A on the log scale, then summarised per task, model and pair, next to
   the change in effectiveness.

The full procedure is in [docs/PROTOCOL.md](docs/PROTOCOL.md). The nine deviations and the known limitations are in
[docs/DEVIATIONS.md](docs/DEVIATIONS.md). The limitations cover:
- shared CPU and memory on the cluster nodes;
- reload overhead, which may differ between A and B;
- block vs individual measurements, whose differences cannot be attributed with the existing data;
- the roughly 10 J step of the GPU counter;
- Llama's answer format;
- three BugsInPy patches re-scored after a network error.

## Results documents

- [docs/RESULTS.md](docs/RESULTS.md): compact summary with Table 4 in full.
- [docs/RESULTS_FULL.md](docs/RESULTS_FULL.md): every table and figure, with exact model versions, measurement
  diagnostics and strict vs relaxed scoring. It is generated from the result files.
- [docs/FIGURES.md](docs/FIGURES.md): every figure with status, caption, unit of analysis and data file.
- [docs/SENSITIVITY.md](docs/SENSITIVITY.md): sensitivity analysis of the planned confirmatory tests. It is not
  part of the registered pilot analysis.
- [docs/OUTPUTS.md](docs/OUTPUTS.md): table layouts and an example measured call.

## Where the data is

| Folder | Contents |
|---|---|
| [`results/raw/`](results/raw/) | every attempt with its prompt, response, tokens, timings and energy readings (`main_calls.jsonl`), full answers (`responses/`), reference measurements and smoke checks |
| [`results/sessions/`](results/sessions/) | one folder per model session: run settings and the Ollama server log (gzipped) |
| [`results/evaluation/`](results/evaluation/) | scoring: `outcomes.csv` (one row per call), BigCodeBench and BugsInPy test results, patched files |
| [`results/analysis/`](results/analysis/) | Tables 1–4 (CSV and LaTeX), Figures 1–3 and `summary.json` |
| [`results/analysis/figures/`](results/analysis/figures/) | figures A1–D5, each with its CSV |
| [`results/analysis/exploratory/`](results/analysis/exploratory/) | exploratory figure E1 |
| [`results/analysis/sensitivity/`](results/analysis/sensitivity/) | sensitivity analysis: pilot variances, minimum detectable effects, power, figures S2–S5, LaTeX table |
| [`results/analysis/supplementary/`](results/analysis/supplementary/) | supplementary diagnostics S1 and E6 |
| [`data/`](data/) | sampled items, prompts, run manifest, instruction metrics, the unreturned validation sheets, provenance notes |

## Reproduce

No GPU and no model call is needed to rebuild the tables, figures and reports from the recorded data:

```bash
pip install -r requirements.txt
python analyze_results.py          # Tables 1–4, Figures 1–3
python exploratory_analysis.py     # E1, E6
python sensitivity_analysis.py     # sensitivity analysis, S1–S5
python pilot_figures.py            # A1–D5 with their data, docs/FIGURES.md (about 1 minute)
python scripts/make_full_report.py # docs/RESULTS_FULL.md
python -m pytest -q tests          # unit tests
```

Rerunning the inference itself needs a GPU node. Setup, containers and the full command sequence are in
[docs/REPRODUCE.md](docs/REPRODUCE.md).
