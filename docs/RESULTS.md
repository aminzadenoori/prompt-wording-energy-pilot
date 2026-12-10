# Results of the pilot run

Run on 8 December 2026 on one NVIDIA H200: inference 07:13–17:54 CET, scoring and analysis 17:55–18:43 CET.
All numbers below are copied from `results/analysis/`. That folder is the authoritative source. The complete set of tables and figures, with exact model versions and the exploratory analyses, is in [RESULTS_FULL.md](RESULTS_FULL.md).

Models: Qwen3.5-9B, Llama-3.1-8B-Instruct, Ministral-3-8B-Instruct-2512 and Granite-4.2-8B, all with 16-bit weights,
served by Ollama. The short names Qwen, Llama, Ministral and Granite are used below.

## Completeness

* **2,880 of 2,880 calls** completed with a valid energy reading, and no call failed permanently.
  15 attempts were retried, all on very short PROMISE calls whose GPU counter read 0 J (5 Llama, 10 Ministral).
* All 8 reference blocks and 80 reference calls are valid. All 720 item pairs are complete, so no item was excluded.
* **Scoring:**
  * PROMISE: 924 answers scored, 36 invalid.
  * BigCodeBench: 950 scored, 10 invalid (not exactly one code block).
  * BugsInPy: 926 scored, 34 invalid.
* **Harness retries:** three BugsInPy patches first failed because their repository clone from GitHub broke off
  (network error while about 95 clones ran at once), so they were never tested. They were re-scored once, and all
  three were then tested normally. The first results are kept in `results/evaluation/bugsinpy_results_before_retry.jsonl`.

## Energy and carbon

| | Qwen | Llama | Ministral | Granite | Total |
|---|---|---|---|---|---|
| Energy of the 720 main calls, incl. retried attempts (GPU + CPU + RAM) | 0.31 kWh | 0.21 kWh | 0.24 kWh | 0.48 kWh | **1.24 kWh** |
| CO₂e (CodeCarbon, Italian grid) | 88 g | 59 g | 69 g | 137 g | **352 g** |

These figures exclude model reloads and warm-up requests, which run outside the measured window.

Typical energy per call, averaged over wording A:

* PROMISE: 61–154 J
* BigCodeBench: 1.2–2.4 kJ
* BugsInPy: 2.0–4.5 kJ

## Measurement stability (Table 3, Figure 1)

* **Reference calls, coefficient of variation (CV) within a session:**
  * BigCodeBench: **1.4–5.5 %**
  * PROMISE: **15–41 %**

  PROMISE calls last about 0.4 s, close to the resolution of the GPU energy counter.
* **End of session vs start, median energy:**
  * BigCodeBench: within **±3.5 %** for every model.
  * PROMISE: −24 % to +29 %.
* **Two repetitions of the same main call, median CV:**
  * BigCodeBench: 0.9–1.5 %
  * BugsInPy: 0.8–2.1 %
  * PROMISE: 8–16 %
* **Blocks vs individual calls:** five PROMISE calls run back-to-back in one measured block cost **40–78 % less
  per call** than individual calls.
  - The two conditions differ in reloads and warm-up requests (before every individual call, not within a block) and
    possibly in prompt-cache reuse within a block.
  - The existing data cannot separate these contributions, so the difference is not attributed to any one of them
    (see [DEVIATIONS.md](DEVIATIONS.md)).
* **Diagnostics (figure B3):**
  - 15 attempts read 0 J on the GPU and were retried, for 12 PROMISE calls (Llama and Ministral). No final call lacks
    a valid energy reading.
  - Most PROMISE calls end before CodeCarbon's first 1-s periodic sample, so their energy rests on the reading taken
    when the measurement stops.

## Wording B vs wording A (Table 4, Figure 3)

The energy change is `exp(mean d) − 1`, where d is the per-item difference in log energy (B − A).

* The range is a 95 % paired bootstrap interval (2,000 resamples, seed 42). The intervals are descriptive; no
  significance marker is used.
* The quality metric is:
  * PROMISE: macro-F1
  * BigCodeBench: pass@1
  * BugsInPy: plausible-patch rate (share of patches that pass all the bug's tests)

| Dataset | Model | Pair | Energy B vs A | 95 % interval | Quality A → B |
|---|---|---|---|---|---|
| bigcodebench | granite | P1 | +2.7% | -12.8% to +21.6% | 0.33 → 0.33 |
| bigcodebench | granite | P2 | -9.5% | -22.1% to +5.6% | 0.40 → 0.40 |
| bigcodebench | llama | P1 | -3.1% | -8.2% to +1.3% | 0.27 → 0.33 |
| bigcodebench | llama | P2 | -7.6% | -13.0% to -3.1% | 0.37 → 0.37 |
| bigcodebench | ministral | P1 | +4.5% | +0.7% to +9.3% | 0.43 → 0.40 |
| bigcodebench | ministral | P2 | -10.7% | -18.2% to -3.3% | 0.37 → 0.47 |
| bigcodebench | qwen | P1 | +11.0% | +4.6% to +20.1% | 0.40 → 0.37 |
| bigcodebench | qwen | P2 | -0.1% | -5.4% to +5.4% | 0.40 → 0.47 |
| bugsinpy | granite | P1 | -16.2% | -36.9% to +8.2% | 0.10 → 0.03 |
| bugsinpy | granite | P2 | +37.6% | +3.7% to +92.8% | 0.10 → 0.03 |
| bugsinpy | llama | P1 | -26.2% | -42.3% to -8.4% | 0.07 → 0.00 |
| bugsinpy | llama | P2 | -5.1% | -24.8% to +16.5% | 0.03 → 0.03 |
| bugsinpy | ministral | P1 | -48.4% | -62.5% to -30.6% | 0.13 → 0.07 |
| bugsinpy | ministral | P2 | -20.1% | -38.7% to -0.5% | 0.13 → 0.13 |
| bugsinpy | qwen | P1 | -1.5% | -3.8% to +0.5% | 0.07 → 0.07 |
| bugsinpy | qwen | P2 | +0.1% | -1.6% to +2.0% | 0.07 → 0.07 |
| promise | granite | P1 | -4.0% | -10.8% to +3.5% | 0.83 → 0.97 |
| promise | granite | P2 | -0.7% | -6.6% to +5.6% | 0.97 → 0.93 |
| promise | llama | P1 | -13.4% | -26.9% to +2.2% | 0.72 → 0.62 |
| promise | llama | P2 | +112.1% | +63.1% to +184.2% | 0.69 → 0.69 |
| promise | ministral | P1 | +31.0% | +7.1% to +63.5% | 0.97 → 0.86 |
| promise | ministral | P2 | +21.9% | +2.1% to +48.7% | 0.97 → 0.86 |
| promise | qwen | P1 | +0.6% | -4.7% to +6.2% | 0.86 → 0.75 |
| promise | qwen | P2 | +13.3% | -2.0% to +37.6% | 0.97 → 0.62 |

**Reading the table:**

* **No consistent direction.** Wording B is cheaper in some cells and more expensive in others. With 30 items
  per cell, most intervals include 0.
* **Large changes go with changes in output length.** This is an association (figure C2); the data do not show that
  the wording changes energy through answer length.
  * Llama PROMISE P2 (+112 %): under wording B, Llama's answers are 25 output tokens longer on average and more
    often include an explanation.
  * Ministral BugsInPy P1 (−48 %): answers are 446 tokens shorter on average.
* **Qwen barely changes.** Its energy moves by at most about 1.5 % on BugsInPy, with tight intervals.
* **PROMISE estimates are less precise.** Its calls are very short, and their readings vary most between
  repetitions (see above).
* **Input length.** The two wordings differ by 0–4 input tokens. The workload-adjusted estimate (Figure 2) can
  only be computed where that difference is zero (BigCodeBench P1 for Granite, Llama and Qwen). Elsewhere the
  constant difference makes it non-estimable, as the protocol anticipates. Where it is estimable it is a conditional
  association, not a causal direct effect of the wording.

## Answer quality

| Quality, mean over both pairs (A / B) | Qwen | Llama | Ministral | Granite |
|---|---|---|---|---|
| PROMISE, macro-F1 | 0.92 / 0.69 | 0.71 / 0.66 | 0.97 / 0.86 | 0.90 / 0.95 |
| BigCodeBench, pass@1 | 0.40 / 0.42 | 0.32 / 0.35 | 0.40 / 0.43 | 0.37 / 0.37 |
| BugsInPy, plausible rate | 0.07 / 0.07 | 0.05 / 0.02 | 0.13 / 0.10 | 0.10 / 0.03 |

**Llama's answer format:** Llama 3.1 did not follow "Return only one label". 184 of its 240 PROMISE answers broke the
strict format (78 with wording A, 106 with B). Of these, 148 stated the label on the first or last line and were
scored on that label (deviation D7). The other 36 had no clear label and count as wrong. The extra explanation adds output tokens and energy to Llama's PROMISE calls.

Under strict parsing (only "exactly F or NF" counts), Llama's PROMISE macro-F1 per pair and wording is 0.06–0.53,
against 0.62–0.72 under the relaxed rule used above (figure D5). For the other three models both rules give the same
values.

## Where the data is

| Folder | Contents |
|---|---|
| `results/raw/main_calls.jsonl` | one record per attempt: prompt, request, response, tokens, timings, energy (CodeCarbon and NVML), status |
| `results/raw/responses/` | the model's full answer for every call |
| `results/raw/reference_*.jsonl`, `smoke.jsonl` | reference measurements and per-model smoke checks |
| `results/sessions/` | per-model session record and the Ollama server log (gzipped) |
| `results/evaluation/` | scoring: `outcomes.csv` (one row per call), BigCodeBench and BugsInPy test results, patched files |
| `results/analysis/` | Tables 1–4 (CSV and LaTeX), Figures 1–3 (PDF), `summary.json` |
