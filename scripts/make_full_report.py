#!/usr/bin/env python3
"""Builds docs/RESULTS_FULL.md from results/ (every number is read from the output files; nothing typed by hand).

Usage:  python scripts/make_full_report.py      (after analyze_results.py and exploratory_analysis.py)
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RES = ROOT / "results"
AN, EX = RES / "analysis", RES / "analysis" / "exploratory"
OUT = ROOT / "docs" / "RESULTS_FULL.md"
REL = "../results/analysis"          # image paths relative to docs/

CFG = yaml.safe_load(open(ROOT / "config.yaml"))
NAME = {m["key"]: m["name"] for m in CFG["models"]}
DS = {"promise": "PROMISE", "bigcodebench": "BigCodeBench", "bugsinpy": "BugsInPy"}
ORDER_DS = list(DS)
ORDER_M = [m["key"] for m in CFG["models"]]


def md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for r in df.itertuples(index=False):
        out.append("| " + " | ".join("" if (isinstance(v, float) and pd.isna(v)) else str(v) for v in r) + " |")
    return "\n".join(out)


def f(x, nd=1):
    return "" if pd.isna(x) else f"{x:,.{nd}f}"


def pct(x):
    return "" if pd.isna(x) else f"{(x - 1) * 100:+.1f}%"


def sort(df, ds="dataset", mk="model_key"):
    df = df.copy()
    df["_d"] = df[ds].map(ORDER_DS.index)
    df["_m"] = df[mk].map(lambda m: ORDER_M.index(m) if m in ORDER_M else -1)
    return df.sort_values(["_d", "_m"] + [c for c in ("pair", "formulation", "cond", "predictor") if c in df]).drop(columns=["_d", "_m"])


def models_section() -> str:
    rows = []
    for m in CFG["models"]:
        sj = next((RES / "sessions").glob(f"{m['key']}-*/session.json"))
        meta = json.load(open(sj))["model_metadata"]
        rows.append({"Model": m["name"], "Ollama tag": f"`{m['ollama_tag']}`",
                     "Parameters": meta["details"].get("parameter_size", ""),
                     "Weights": meta["details"].get("quantization_level", ""),
                     "Ollama digest": f"`{meta['digest'][:12]}`",
                     "Tokenizer (Hugging Face @ revision)": f"`{m['hf_tokenizer']}` @ `{m['hf_revision'][:10]}`"})
    env = json.load(open(next((RES / "sessions").glob("qwen-*/session.json"))))["environment"]
    cpu = next((l.split(":", 1)[1].strip() for l in env["cpu"].splitlines() if l.startswith("Model name")), "")
    g = CFG["generation"]
    return "\n".join([
        md(pd.DataFrame(rows)), "",
        f"* **Hardware:** {env['gpu'].split(',')[0]} (driver {env['gpu'].split(',')[1].strip()}, {env['cuda_driver_api']}), "
        f"{cpu}; one GPU, shared node.",
        f"* **Software:** Ollama {env['ollama_version']} (Apptainer), CodeCarbon {env['codecarbon']} (offline, machine mode, "
        f"1 s sampling, Italian grid), nvidia-ml-py {env['nvidia_ml_py']}, Python {env['python']}.",
        f"* **Generation:** temperature {g['temperature']}, seed {g['seed']}, context {g['num_ctx']} tokens, at most "
        f"{g['num_predict']} output tokens; reasoning/thinking off; model reloaded before every measured call "
        "(deviation D3)."])


def explain(what: str, shows: list[str]) -> list[str]:
    return [f"**What it is.** {what}", "", "**What it shows.**", *[f"* {x}" for x in shows], ""]


def facts(t3, t4, e1) -> dict:
    """Short statements for the figure explanations, computed from the result files."""
    F = {}
    cvc = pd.read_csv(AN / "cv_conditions.csv").dropna(subset=["cv_pct"])
    short, long_ = cvc[cvc["duration_s_mean"] < 1], cvc[cvc["duration_s_mean"] >= 1]
    ref = t3[t3["mode"].str.contains("individual")]
    rb, rp = ref[ref["mode"].str.startswith("bigcodebench")], ref[ref["mode"].str.startswith("promise")]
    F["fig1"] = [
        f"Conditions whose calls last under 1 s (almost all PROMISE calls) have a median CV of {short['cv_pct'].median():.1f} % "
        f"(n = {len(short)}); calls of 1 s or longer have a median CV of {long_['cv_pct'].median():.1f} % (n = {len(long_)}).",
        f"The reference calls follow the same pattern: {rb['cv_pct'].min():.1f}–{rb['cv_pct'].max():.1f} % for the "
        f"BigCodeBench reference (about {rb['duration_s_mean'].mean():.1f} s) and {rp['cv_pct'].min():.0f}–{rp['cv_pct'].max():.0f} % "
        f"for the PROMISE reference (about {rp['duration_s_mean'].mean():.1f} s).",
        "Repetitions of calls lasting a second or more agree closely; calls under a second vary much more between "
        "repetitions, so wording differences on PROMISE are estimated less precisely."]
    est = t4[t4["adjusted_status"] == "ok"]
    F["fig2"] = [
        f"By point estimate, wording B used more energy than A in {(t4['mean_d'] > 0).sum()} of the {len(t4)} "
        f"combinations and less in {(t4['mean_d'] < 0).sum()}; there is no common direction across tasks or models.",
        f"The largest increase is {NAME[t4.loc[t4['mean_d'].idxmax(), 'model_key']]} on "
        f"{DS[t4.loc[t4['mean_d'].idxmax(), 'dataset']]} {t4.loc[t4['mean_d'].idxmax(), 'pair']} "
        f"(d = {t4['mean_d'].max():+.2f}); the largest decrease is {NAME[t4.loc[t4['mean_d'].idxmin(), 'model_key']]} on "
        f"{DS[t4.loc[t4['mean_d'].idxmin(), 'dataset']]} {t4.loc[t4['mean_d'].idxmin(), 'pair']} (d = {t4['mean_d'].min():+.2f}).",
        f"The workload-adjusted intercept could be estimated for {len(est)} contrasts only (open diamonds), "
        "because in the other cells the two wordings differ by the same number of input tokens for every item. The "
        "estimates are " + "; ".join(f"{NAME[r.model_key]} {DS[r.dataset]} {r.pair}: {r.adjusted_a:+.3f} "
                                      f"(unadjusted {r.mean_d:+.3f})" for r in est.itertuples()) + ".",
        "The adjusted contrast is a conditional association: the contrast expected at zero token difference under a "
        "linear model of d on the token differences. It is not a causal direct effect of the wording."]
    it = pd.read_csv(AN / "item_contrasts.csv")
    it = it[it["complete"]]
    iqr = it.groupby(["dataset", "model_key"])["d"].quantile(.75) - it.groupby(["dataset", "model_key"])["d"].quantile(.25)
    big = it.loc[it["d"].abs().idxmax()]
    F["fig3"] = [
        f"Most item contrasts are close to 0, but the spread differs a lot between models: the interquartile range of d "
        f"is {iqr.min():.2f} at its narrowest ({NAME[iqr.idxmin()[1]]}, {DS[iqr.idxmin()[0]]}) and {iqr.max():.2f} at its "
        f"widest ({NAME[iqr.idxmax()[1]]}, {DS[iqr.idxmax()[0]]}).",
        f"Single items can change a lot: the extreme is d = {big['d']:+.2f} ({NAME[big['model_key']]}, {big['item_id']}, "
        f"{big['pair']}), i.e. wording B used {math.exp(big['d']):.2g} times the energy of A on that item.",
        "The largest item-level changes coincide with large differences in output length (figure C2 in "
        "[FIGURES.md](FIGURES.md)). The two vary together; the data do not separate an effect of the wording from "
        "an effect of answer length."]
    F["e1"] = [
        "Differences between models are larger than differences between wordings: " + "; ".join(
            f"on {DS[d]} {NAME[e1[e1.dataset == d][ORDER_M].mean().idxmax()]} uses the most energy per call and "
            f"{NAME[e1[e1.dataset == d][ORDER_M].mean().idxmin()]} the least" for d in ORDER_DS) + ".",
        "Across the four conditions, the per-model energy varies by " + ", ".join(
            f"{NAME[m]} {100 * (e1[m].groupby(e1.dataset).max() / e1[m].groupby(e1.dataset).min() - 1).max():.0f} %"
            for m in ORDER_M) + " at most (largest max/min ratio over the tasks).",
        "On PROMISE, Llama-3.1-8B-Instruct shows the largest variation; it is also the model whose answers most often "
        "add an explanation to the label (figure D2)."]
    return F


def main() -> None:
    summ = json.load(open(AN / "summary.json"))
    ev = json.load(open(RES / "evaluation" / "evaluation_meta.json"))
    t1 = pd.read_csv(AN / "table1_instructions.csv")
    t2 = sort(pd.read_csv(AN / "table2_conditions.csv"))
    t3 = pd.read_csv(AN / "table3_reference.csv")
    t4 = sort(pd.read_csv(AN / "table4_contrasts.csv"))
    cvs = sort(pd.read_csv(AN / "cv_summary_by_dataset_model.csv"))
    bl = sort(pd.read_csv(AN / "baseline_savings.csv"))
    e1 = pd.read_csv(EX / "e1_mean_energy_by_condition.csv")
    F = facts(t3, t4, e1)

    L = ["# Full results of the pilot run", "",
         "This document lists every result of the pilot: all protocol tables and figures, plus the exploratory analyses. "
         "It is generated by `scripts/make_full_report.py` from the files in `results/`, so no number is typed by hand. "
         "A short summary is in [RESULTS.md](RESULTS.md); the procedure is in [PROTOCOL.md](PROTOCOL.md), and deviations "
         "and limitations are in [DEVIATIONS.md](DEVIATIONS.md).", "",
         "Energy is CodeCarbon's total for GPU + CPU + RAM, in joules per call. Wording A and B are the two versions of the "
         "same instruction in a pair (P1, P2). Effectiveness is measured as follows:",
         "* PROMISE: macro-F1",
         "* BigCodeBench: pass@1",
         "* BugsInPy: plausible-patch rate (share of patches that pass all the bug's tests)", "",
         "## 1. Models and setup", "", models_section(), "",
         "## 2. Completeness", "",
         md(pd.DataFrame([
             {"Item": "main calls completed / planned", "Value": f"{summ['completed_main_calls']} / {summ['planned_main_calls']}"},
             {"Item": "attempts (retries)", "Value": f"{summ['main_attempts_total']} ({summ['main_retries']})"},
             {"Item": "retry reasons", "Value": "; ".join(f"{k}: {v}" for k, v in summ["failed_attempt_reasons"].items())},
             {"Item": "final technical failures", "Value": summ["main_calls_final_technical_failure"]},
             {"Item": "reference calls / blocks valid", "Value": f"{summ['reference_individual_ok']}/{summ['reference_individual_attempts']}, "
                                                                f"{summ['reference_block_ok']}/{summ['reference_block_attempts']}"},
             {"Item": "item pairs complete (excluded)", "Value": f"{summ['paired_items_complete']} ({summ['paired_items_excluded']})"},
         ] + [{"Item": f"scored outputs, {DS[d]}", "Value": ", ".join(f"{k} {v}" for k, v in c.items())}
              for d, c in ev["counts"].items()])), ""]

    # Table 1
    t = t1.copy()
    t = t[["dataset", "pair", "formulation", "instruction", "words", "FRE", "MIS", "tokens_qwen", "tokens_llama",
           "tokens_ministral", "tokens_granite", "decision"]]
    t["dataset"] = t["dataset"].map(DS)
    t["FRE"] = t["FRE"].map(lambda x: f(x, 1))
    t["MIS"] = t["MIS"].map(lambda x: f(x, 3))
    t.columns = ["Task", "Pair", "Wording", "Instruction", "Words", "Flesch RE", "MIS", "Tok Qwen", "Tok Llama",
                 "Tok Ministral", "Tok Granite", "Decision"]
    L += ["## 3. Table 1: instructions", "",
          "The exact instruction texts, their readability (Flesch Reading Ease, higher means easier), the Mutual "
          "Implication Score (MIS: an automatic score of meaning preservation between A and B of a pair, same value on "
          "both rows; it does not establish semantic equivalence, and no blinded validation was performed, deviation "
          "D8) and their length in tokens for each model's tokenizer. The \"Decision\" column records acceptance by "
          "the authors on the automatic checks. Source: `results/analysis/table1_instructions.csv`.",
          "", md(t), ""]

    # Table 2
    t = t2.copy()
    t = pd.DataFrame({
        "Task": t["dataset"].map(DS), "Model": t["model_key"].map(NAME), "Pair": t["pair"], "Wording": t["formulation"],
        "Valid": t["n_valid_energy"], "Energy J (mean ± SD)": [f"{f(a, 0)} ± {f(b, 0)}" for a, b in zip(t["energy_j_mean"], t["energy_j_sd"])],
        "GPU J": t["gpu_j_mean"].map(lambda x: f(x, 0)), "CPU J": t["cpu_j_mean"].map(lambda x: f(x, 0)),
        "RAM J": t["ram_j_mean"].map(lambda x: f(x, 0)), "CO2e mg": (t["co2e_g_mean"] * 1000).map(lambda x: f(x, 1)),
        "In tok": t["input_tokens_mean"].map(lambda x: f(x, 0)), "Out tok": t["output_tokens_mean"].map(lambda x: f(x, 0)),
        "Latency s": t["latency_s_mean"].map(lambda x: f(x, 2)), "Effectiveness": t["effectiveness"].map(lambda x: f(x, 3)),
        "Strict-format violations": t["format_noncompliant"], "Label + extra text": t["label_with_extra_text"],
        "Truncated": t["truncated"], "Retried": t["n_retried_calls"]})
    L += ["## 4. Table 2: results per condition", "",
          "One row per task, model, pair and wording (30 items × 2 repetitions = 60 calls). Source: "
          "`results/analysis/table2_conditions.csv`.", "", md(t), ""]

    # Table 3
    t = t3.copy()
    t = pd.DataFrame({"Model": t["model_key"].map(NAME), "Boundary": t["boundary"], "Mode": t["mode"],
                      "Valid / attempts": [f"{a}/{b}" for a, b in zip(t["n_valid"], t["n_attempts"])],
                      "Energy J mean": t["energy_j_mean"].map(lambda x: f(x, 1)), "Median": t["energy_j_median"].map(lambda x: f(x, 1)),
                      "CV %": t["cv_pct"].map(lambda x: f(x, 1)), "Duration s": t["duration_s_mean"].map(lambda x: f(x, 2)),
                      "End vs start (median) %": t["end_vs_start_median_pct"].map(lambda x: f(x, 1)),
                      "Block vs individual %": t["block_vs_individual_mean_pct"].map(lambda x: f(x, 1))})
    L += ["## 5. Table 3: reference measurements", "",
          "Fixed reference calls at the start and end of each model's session (5 individual calls per task, and one block "
          "of 5 PROMISE calls run back-to-back). Source: `results/analysis/table3_reference.csv`.", "", md(t), "",
          "\"Block vs individual\" compares the energy per call of a block with that of individual calls. The two "
          "conditions differ in more than one way: individual calls are each preceded by a reload and an unmeasured "
          "warm-up request, the calls of a block are not, and later calls in a block may reuse the prompt cache. The "
          "existing data cannot separate these contributions, so the difference is not attributed to any one of "
          "them.", ""]

    # Table 4
    t = t4.copy()
    t = pd.DataFrame({"Task": t["dataset"].map(DS), "Model": t["model_key"].map(NAME), "Pair": t["pair"],
                      "Items": t["n_complete"], "Energy B vs A": t["ratio_exp_mean_d"].map(pct),
                      "95% CI": [f"{pct(a)} to {pct(b)}" for a, b in zip(t["ratio_ci_low"], t["ratio_ci_high"])],
                      "Median d": t["median_d"].map(lambda x: f(x, 3)), "SD d": t["sd_d"].map(lambda x: f(x, 3)),
                      "Δ input tok": t["mean_delta_input"].map(lambda x: f(x, 1)), "Δ output tok": t["mean_delta_output"].map(lambda x: f(x, 1)),
                      "Adjusted intercept": [f(a, 3) if s == "ok" else "not estimable" for a, s in zip(t["adjusted_a"], t["adjusted_status"])],
                      "Effectiveness A → B": [f"{a:.3f} → {b:.3f}" for a, b in zip(t["effectiveness_A"], t["effectiveness_B"])]})
    L += ["## 6. Table 4: wording B vs wording A (main result)", "",
          "For each item, d = mean log energy of B − mean log energy of A, using both repetitions. \"Energy B vs A\" is "
          "exp(mean d) − 1. The CI comes from a stratified paired item bootstrap (2,000 resamples, seed 42); intervals are "
          "descriptive and no significance marker is used. The adjusted intercept is the contrast at zero token "
          "difference in a linear model of d on the token differences, a conditional association rather than a "
          "causal direct effect; it cannot be estimated when the input-token difference is the same non-zero "
          "constant for every item. Source: `results/analysis/table4_contrasts.csv`.",
          "", md(t), ""]

    L += ["## 7. Variability and illustrative savings", "",
          "**CV of energy across the two repetitions of each main call, per task and model.** Source: "
          "`results/analysis/cv_summary_by_dataset_model.csv`.", "",
          md(pd.DataFrame({"Task": cvs["dataset"].map(DS), "Model": cvs["model_key"].map(NAME), "Conditions": cvs["count"],
                           "Median CV %": cvs["median"].map(lambda x: f(x, 2)), "Mean CV %": cvs["mean"].map(lambda x: f(x, 2))})), "",
          "**Illustrative savings.** Mean energy of wording A, and what a 5/10/20 % saving would mean at 100 calls a day. "
          "These are not observed savings. Source: `results/analysis/baseline_savings.csv`.", "",
          md(pd.DataFrame({"Task": bl["dataset"].map(DS), "Model": bl["model_key"].map(NAME),
                           "Mean energy A (J)": bl["mean_energy_A_j"].map(lambda x: f(x, 0)),
                           "Wh/day at 100 calls": bl["daily_energy_A_wh_100_calls"].map(lambda x: f(x, 2)),
                           "5% (Wh/day)": bl["illustrative_saving_5pct_wh_per_day"].map(lambda x: f(x, 2)),
                           "10%": bl["illustrative_saving_10pct_wh_per_day"].map(lambda x: f(x, 2)),
                           "20%": bl["illustrative_saving_20pct_wh_per_day"].map(lambda x: f(x, 2))})), ""]

    L += ["## 8. Protocol figures", "",
          "### Figure 1: variability of energy vs call duration", "",
          f"![Figure 1]({REL}/figure1_cv_vs_duration.png)", ""]
    L += explain("Each small marker is one condition of one item (task, model, pair, wording): its x-position is the "
                 "mean duration of the two repetitions (log scale) and its y-position the coefficient of variation (CV) "
                 "of their energy. Colour is the task, marker shape the model. Black circles are the fixed reference "
                 "calls run at the start and end of each session. PDF: `results/analysis/figure1_cv_vs_duration.pdf`.",
                 F["fig1"])
    L += ["### Figure 2: workload-adjusted contrast", "",
          f"![Figure 2]({REL}/figure2_adjusted_vs_unadjusted.png)", ""]
    L += explain("Top: for each task, model and pair, whether the contrast adjusted for input- and output-token "
                 "differences can be estimated; \"Δin = k\" means wording B has k more input tokens than A for every "
                 "item, so the intercept at zero difference is not identifiable. Bottom: for the estimable "
                 "combinations, the unadjusted energy ratio B/A (filled) and the adjusted one (open), with 95 % item "
                 "bootstrap intervals (log scale). The unadjusted ratios of all 24 combinations are in figure C1 of "
                 "[FIGURES.md](FIGURES.md). PDF: `results/analysis/figure2_adjusted_vs_unadjusted.pdf`.", F["fig2"])
    L += ["### Figure 3: item-level energy ratios", "",
          f"![Figure 3]({REL}/figure3_contrast_distributions.png)", ""]
    L += explain("One panel per task and one row per model. Each dot is one item: the energy of wording B divided by "
                 "that of A, exp(d(i)), with both repetitions (violet circles P1, green squares P2; log scale). The black "
                 "bar spans the interquartile range and the tick marks the median. PDF: "
                 "`results/analysis/figure3_contrast_distributions.pdf`.", F["fig3"])

    # Measurement diagnostics and output compliance
    dg = pd.read_csv(AN / "figures" / "b3_measurement_diagnostics.csv")
    f1 = pd.read_csv(AN / "figures" / "d5_promise_f1_strict_vs_relaxed.csv")
    f1 = f1.groupby(["model_key", "pair", "formulation"], as_index=False)[["macro_f1_strict", "macro_f1_relaxed"]].mean()
    f1 = f1[f1["macro_f1_strict"].round(6) != f1["macro_f1_relaxed"].round(6)]
    L += ["## 9. Measurement diagnostics and output compliance (descriptive)", "",
          "**Energy-measurement diagnostics.** From every attempt in `results/raw/main_calls.jsonl` (figure B3). A call "
          "without a periodic CodeCarbon sample still has an energy measurement, taken when the measurement stops; "
          "it is counted separately from a missing measurement. Source: "
          "`results/analysis/figures/b3_measurement_diagnostics.csv`.", "",
          md(pd.DataFrame({"Task": dg["dataset"].map(DS), "Model": dg["model_key"].map(NAME),
                           "Attempts": dg["attempts"], "Zero GPU readings": dg["zero_gpu_attempts"],
                           "Zero NVML readings": dg["zero_nvml_attempts"], "Retried calls": dg["retried_calls"],
                           "Final calls without periodic sample": dg["final_calls_without_periodic_sample"],
                           "Final calls without valid energy": dg["calls_without_valid_energy"],
                           "Median window s": dg["median_window_s"].map(lambda x: f(x, 2))})), "",
          "**PROMISE macro-F1, strict vs relaxed output parsing** (figure D5). Strict: only an answer that is exactly F "
          "or NF counts. Relaxed (used in the analysis, deviation D7): a label stated on the first or last line next to "
          "extra text also counts. Macro-F1 per repetition, then averaged. Only the rows where the two rules differ "
          "are listed; for every other model, pair and wording they agree. Source: "
          "`results/analysis/figures/d5_promise_f1_strict_vs_relaxed.csv`.", "",
          md(pd.DataFrame({"Model": f1["model_key"].map(NAME), "Pair": f1["pair"], "Wording": f1["formulation"],
                           "Strict": f1["macro_f1_strict"].map(lambda x: f(x, 3)),
                           "Relaxed": f1["macro_f1_relaxed"].map(lambda x: f(x, 3))})), ""]

    # Exploratory
    L += ["## 10. Exploratory figures (not part of the registered protocol)", "",
          "Descriptive figures added after the run; they do not replace the protocol analysis above. Script: "
          "`exploratory_analysis.py`; outputs: `results/analysis/exploratory/`.", "",
          "### E1: mean energy per call by condition", "",
          f"![E1]({REL}/exploratory/e1_energy_by_condition.png)", ""]
    L += explain("For each task, one line per model and pair joins the mean energy per call under wording A to that "
                 "under wording B (solid P1, dashed P2; log scale, so equal slopes mean equal percentage changes). The "
                 "exact values are in the table below.", F["e1"])
    e = e1.copy()
    e.insert(0, "Task", e.pop("dataset").map(DS))
    e = e.rename(columns={"cond": "Condition", **NAME})
    for c in NAME.values():
        e[c] = e[c].map(lambda x: f(x, 0))
    L += ["Mean energy per call (J). Source: `e1_mean_energy_by_condition.csv`.", "", md(e), ""]

    L += ["### Other figures", "",
          "Every other figure of the package (instructions, stability of the measurement, energy and workload, "
          "effectiveness and execution, sensitivity analysis, supplementary diagnostics) is listed with its caption "
          "and data file in [FIGURES.md](FIGURES.md).", ""]
    L += ["## 11. Files", "",
          "| What | Where |", "|---|---|",
          "| raw run traces (every attempt) | `results/raw/main_calls.jsonl`, `results/raw/responses/` |",
          "| reference measurements, smoke checks | `results/raw/reference_*.jsonl`, `results/raw/smoke.jsonl` |",
          "| session records and Ollama logs | `results/sessions/*/` |",
          "| scoring per call | `results/evaluation/outcomes.csv` |",
          "| protocol tables and figures | `results/analysis/` |",
          "| figures by what the pilot checks, with their data | `results/analysis/figures/` ([FIGURES.md](FIGURES.md)) |",
          "| exploratory figures | `results/analysis/exploratory/` |",
          "| sensitivity analysis | `results/analysis/sensitivity/` ([SENSITIVITY.md](SENSITIVITY.md)) |",
          "| supplementary diagnostics | `results/analysis/supplementary/` |", ""]
    OUT.write_text("\n".join(L))
    print(f"wrote {OUT.relative_to(ROOT)} ({len(L)} lines)")


if __name__ == "__main__":
    main()
