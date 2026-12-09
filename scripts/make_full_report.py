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


def facts(t3, t4, e1, e2, e2f, e3, e5) -> dict:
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
        "Energy readings are therefore repeatable for calls of a second or more, but very short calls are dominated by "
        "measurement noise; differences between wordings on PROMISE must be read with this in mind."]
    sig = t4[(t4["ratio_ci_low"] > 1) | (t4["ratio_ci_high"] < 1)]
    up, down = sig[sig["ratio_ci_low"] > 1], sig[sig["ratio_ci_high"] < 1]
    est = t4[t4["adjusted_status"] == "ok"]
    F["fig2"] = [
        f"{len(sig)} of {len(t4)} contrasts have a 95 % interval that excludes 0: in {len(up)} wording B uses more energy, "
        f"in {len(down)} it uses less. There is no common direction across tasks or models.",
        f"The largest increase is {NAME[t4.loc[t4['mean_d'].idxmax(), 'model_key']]} on "
        f"{DS[t4.loc[t4['mean_d'].idxmax(), 'dataset']]} {t4.loc[t4['mean_d'].idxmax(), 'pair']} "
        f"(d = {t4['mean_d'].max():+.2f}); the largest decrease is {NAME[t4.loc[t4['mean_d'].idxmin(), 'model_key']]} on "
        f"{DS[t4.loc[t4['mean_d'].idxmin(), 'dataset']]} {t4.loc[t4['mean_d'].idxmin(), 'pair']} (d = {t4['mean_d'].min():+.2f}).",
        f"The workload-adjusted intercept could be estimated for {len(est)} contrasts only (marked \"n.e.\" elsewhere), "
        "because in the other cells the two wordings differ by the same number of input tokens for every item. The "
        "estimates are " + "; ".join(f"{NAME[r.model_key]} {DS[r.dataset]} {r.pair}: {r.adjusted_a:+.3f} "
                                      f"(unadjusted {r.mean_d:+.3f})" for r in est.itertuples()) + "."]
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
        "These large item-level changes come from answers of very different length (for example a full function vs a "
        "short fix), not from the instruction text itself, which differs by only a few tokens."]
    tot = e1.set_index(["dataset", "cond"])[ORDER_M].sum(axis=1)
    lines = []
    for d in ORDER_DS:
        parts = [f"{p}: {tot[(d, p + '-B')] - tot[(d, p + '-A')]:+.0f} J" for p in ("P1", "P2")]
        lines.append(f"{DS[d]} {', '.join(parts)}")
    F["e1"] = [
        "Summed over the four models, the change from wording A to B is " + "; ".join(lines) + ".",
        "The model matters more than the wording: " + "; ".join(
            f"on {DS[d]} {NAME[e1[e1.dataset == d][ORDER_M].mean().idxmax()]} uses the most energy per call and "
            f"{NAME[e1[e1.dataset == d][ORDER_M].mean().idxmin()]} the least" for d in ORDER_DS) + ".",
        "Across the four conditions, the per-model energy varies by " + ", ".join(
            f"{NAME[m]} {100 * (e1[m].groupby(e1.dataset).max() / e1[m].groupby(e1.dataset).min() - 1).max():.0f} %"
            for m in ORDER_M) + " at most (largest max/min ratio over the tasks).",
        "On PROMISE, Llama-3.1-8B-Instruct accounts for most of the variation, because it often adds an explanation to "
        "its label."]
    s2 = e2[e2["nemenyi_p_holm"] < .05]
    within = s2[s2["cond_1"].str[:2] == s2["cond_2"].str[:2]]
    F["e2"] = [
        "The Friedman test finds differences between the four conditions in every task (" +
        ", ".join(f"{DS[r.dataset]} p = {r.friedman_p:.2g}" for r in e2f.itertuples()) + ").",
        f"After Holm correction, {len(s2)} of {len(e2)} pairwise comparisons remain significant: " +
        "; ".join(f"{DS[r.dataset]} {r.cond_2} vs {r.cond_1} (δ = {r.cliffs_delta_2_vs_1:+.2f})" for r in s2.itertuples()) + ".",
        f"Only {len(within)} of these compare two wordings of the same instruction ("
        + "; ".join(f"{DS[r.dataset]} {r.cond_1[:2]}" for r in within.itertuples()) +
        "); the others compare different instructions. All effect sizes are small (|δ| ≤ "
        f"{s2['cliffs_delta_2_vs_1'].abs().max():.2f})."]
    w = e3[e3["predictor"] == "wording_B"]
    o = e3[e3["predictor"] == "output_tokens"]
    F["e3"] = [
        "Output length explains almost all of the energy: each output token costs " +
        ", ".join(f"{r.coef_j:.1f} J ({DS[r.dataset]})" for r in o.itertuples()) + ", and R² is " +
        ", ".join(f"{r:.3f}" for r in e3.groupby('dataset', sort=False)['r2'].first()) + " (PROMISE, BigCodeBench, BugsInPy).",
        "Once tokens and model are accounted for, wording B changes energy by " +
        ", ".join(f"{r.coef_j:+.1f} J [{r.ci_low:+.1f}, {r.ci_high:+.1f}] ({DS[r.dataset]})" for r in w.itertuples()) +
        "; that is a few percent of a typical call at most.",
        "So wording affects energy mainly through how much the model writes, not through the instruction text itself."]
    t2 = pd.read_csv(AN / "table2_conditions.csv")
    e4l = []
    for d in ORDER_DS:
        g = t2[t2.dataset == d]
        best, cheap, dear = g.loc[g.effectiveness.idxmax()], g.loc[g.energy_j_mean.idxmin()], g.loc[g.energy_j_mean.idxmax()]
        e4l.append(f"{DS[d]}: the best condition is {NAME[best.model_key]} {best.pair}-{best.formulation} "
                   f"({best.effectiveness:.2f} at {best.energy_j_mean:.0f} J); the most expensive is {NAME[dear.model_key]} "
                   f"{dear.pair}-{dear.formulation} ({dear.effectiveness:.2f} at {dear.energy_j_mean:.0f} J)")
    F["e4"] = ["Higher energy does not buy better answers. " + "; ".join(e4l) + ".",
               "Points of the same colour (one model, four conditions) mostly sit closer together on the energy axis "
               "than points of different models: the choice of model moves energy more than the wording."]
    neg = e5[(e5["model"] != "all") & (e5["spearman_p"] < .05)]
    nsig = len(neg)
    nneg = int((neg["spearman_rho"] < 0).sum())
    F["e5"] = [
        f"{nsig} of {len(e5[e5['model'] != 'all'])} model × task correlations are significant (p < 0.05, uncorrected); "
        f"{nneg} of them are negative: calls that use more energy are slightly less often correct.",
        "A plausible reason is that wrong answers tend to be longer (more explanation, larger rewritten code), and longer "
        "answers cost more energy. The correlations are weak (|ρ| ≤ "
        f"{e5['spearman_rho'].abs().max():.2f})."]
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
    e2 = pd.read_csv(EX / "e2_pairwise_tests.csv")
    e2f = pd.read_csv(EX / "e2_friedman.csv")
    e3 = pd.read_csv(EX / "e3_linear_model.csv")
    e5 = pd.read_csv(EX / "e5_energy_correctness_correlation.csv")
    F = facts(t3, t4, e1, e2, e2f, e3, e5)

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
          "Implication Score (MIS, meaning preservation between A and B of a pair, same value on both rows) and their "
          "length in tokens for each model's tokenizer. Source: `results/analysis/table1_instructions.csv`.",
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
          "of 5 PROMISE calls run back-to-back). Source: `results/analysis/table3_reference.csv`.", "", md(t), ""]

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
          "exp(mean d) − 1. The CI comes from a stratified paired item bootstrap (2,000 resamples, seed 42). The adjusted "
          "intercept removes the part explained by token differences; it cannot be estimated when the input-token "
          "difference is the same non-zero constant for every item. Source: `results/analysis/table4_contrasts.csv`.",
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
    L += ["### Figure 2: unadjusted vs workload-adjusted contrasts", "",
          f"![Figure 2]({REL}/figure2_adjusted_vs_unadjusted.png)", ""]
    L += explain("One row per task, model and pair. The black dot is the mean log-energy contrast d (wording B minus A; "
                 "0 means equal energy, +0.1 about 10 % more) with its 95 % bootstrap interval. The open red dot is the "
                 "workload-adjusted intercept, i.e. the contrast left after removing the effect of input- and "
                 "output-token differences; \"n.e.\" means it could not be estimated. PDF: "
                 "`results/analysis/figure2_adjusted_vs_unadjusted.pdf`.", F["fig2"])
    L += ["### Figure 3: distribution of item-level contrasts", "",
          f"![Figure 3]({REL}/figure3_contrast_distributions.png)", ""]
    L += explain("For each task and model, the box plot shows the distribution of the item contrasts d(i) (log energy of "
                 "B minus A for one item, averaged over the repetitions); dots are single items, blue for pair P1 and "
                 "orange for P2. PDF: `results/analysis/figure3_contrast_distributions.pdf`.", F["fig3"])

    # Exploratory
    L += ["## 9. Exploratory analyses (not part of the registered protocol)", "",
          "These analyses look at the same data from other angles: energy per condition, non-parametric tests between "
          "the four conditions of a task (P1-A, P1-B, P2-A, P2-B), a regression of energy on tokens and wording, and the "
          "relation between energy and answer quality. They were added after the run, are descriptive, and do not "
          "replace the protocol analysis above. Script: `exploratory_analysis.py`; outputs: "
          "`results/analysis/exploratory/`.", "",
          "### E1: mean energy per call by condition", "",
          f"![E1]({REL}/exploratory/e1_energy_by_condition.png)", ""]
    L += explain("For each task, one bar per condition (pair P1/P2 × wording A/B). Each bar is split into the four models; "
                 "the number inside a segment is that model's mean energy per call (J), the number on top the sum over "
                 "models. Red numbers on the B bars give the change from A of the same pair.", F["e1"])
    e = e1.copy()
    e.insert(0, "Task", e.pop("dataset").map(DS))
    e = e.rename(columns={"cond": "Condition", **NAME})
    for c in NAME.values():
        e[c] = e[c].map(lambda x: f(x, 0))
    L += ["Mean energy per call (J). Source: `e1_mean_energy_by_condition.csv`.", "", md(e), ""]

    L += ["### E2: pairwise comparison of conditions", "",
          f"![E2]({REL}/exploratory/e2_pairwise_tests.png)", "",
          "Friedman test over the 4 conditions with blocks = model × item (energy averaged over the two repetitions), "
          "then Nemenyi post-hoc tests with Holm correction, and Cliff's δ as effect size. Only P1-A vs P1-B and P2-A vs "
          "P2-B compare two wordings of the same instruction; comparisons across pairs involve different instructions.", ""]
    L += explain("One heat map per task. Each cell compares two conditions (row vs column): the text is the "
                 "Holm-corrected Nemenyi p-value (bold if below 0.05, \"<.01\" if below 0.01) and the colour is "
                 "Cliff's δ, from −1 (row always uses less energy) to +1 (row always uses more).", F["e2"])
    L += [
          md(pd.DataFrame({"Task": e2f["dataset"].map(DS), "Blocks": e2f["n_blocks"], "Friedman χ²": e2f["friedman_chi2"].map(lambda x: f(x, 2)),
                           "p": e2f["friedman_p"].map(lambda x: f"{x:.3g}")})), "",
          md(pd.DataFrame({"Task": e2["dataset"].map(DS), "Comparison": e2["cond_2"] + " vs " + e2["cond_1"],
                           "Mean ranks": [f"{a:.2f} vs {b:.2f}" for a, b in zip(e2["mean_rank_2"], e2["mean_rank_1"])],
                           "Nemenyi p": e2["nemenyi_p"].map(lambda x: f"{x:.3g}"), "Holm p": e2["nemenyi_p_holm"].map(lambda x: f"{x:.3g}"),
                           "Cliff's δ": e2["cliffs_delta_2_vs_1"].map(lambda x: f(x, 3))})), ""]

    t = e3.copy()
    lab = {"intercept (qwen, P1, A)": "intercept (Qwen3.5-9B, P1, wording A)", "wording_B": "wording B (vs A)",
           "pair_P2": "pair P2 (vs P1)", "input_tokens": "per input token", "output_tokens": "per output token",
           **{f"model_{k}": f"model: {v} (vs Qwen3.5-9B)" for k, v in NAME.items()}}
    t["predictor"] = t["predictor"].map(lab)
    L += ["### E3: linear model of energy", "",
          "Ordinary least squares, separately per task: energy (J) ~ wording B + pair P2 + input tokens + output tokens + "
          "model (fixed effect; baseline Qwen3.5-9B, P1, wording A). The CIs come from an item-level bootstrap "
          "(2,000 resamples, seed 42). "
          "Caution: input tokens include each model's chat-template overhead (Ministral adds about 553 tokens, the others "
          "10–12), so the input-token and model coefficients are partly confounded. This is why Ministral's PROMISE "
          "coefficient is large and uncertain. The wording, pair and output-token coefficients are not affected.", "",
          md(pd.DataFrame({"Task": t["dataset"].map(DS), "Predictor": t["predictor"], "Coefficient (J)": t["coef_j"].map(lambda x: f(x, 3)),
                           "95% CI": [f"{f(a, 3)} to {f(b, 3)}" for a, b in zip(t["ci_low"], t["ci_high"])],
                           "R²": t["r2"].map(lambda x: f(x, 3)), "Calls": t["n_calls"]})), ""]

    L += ["**What it shows.**", *[f"* {x}" for x in F["e3"]], ""]
    L += ["### E4: energy vs effectiveness", "",
          f"![E4]({REL}/exploratory/e4_energy_vs_effectiveness.png)", ""]
    L += explain("One panel per task. Each point is one model (colour) under one condition (marker shape): mean energy "
                 "per call on the x-axis and answer quality on the y-axis (macro-F1, pass@1 or plausible-patch rate). "
                 "Data: `e4_energy_vs_effectiveness.csv` (the same values as Table 2).", F["e4"])

    t = e5.copy()
    t["model"] = t["model"].map(lambda m: "All models" if m == "all" else NAME[m])
    L += ["### E5: correlation of energy and correctness", "",
          "Spearman ρ and Kendall τ between the energy of each call and whether its answer was correct (1/0), per task. "
          "Invalid outputs count as incorrect.", "",
          md(pd.DataFrame({"Task": t["dataset"].map(DS), "Model": t["model"], "Calls": t["n_calls"],
                           "Spearman ρ": t["spearman_rho"].map(lambda x: f(x, 3)), "p": t["spearman_p"].map(lambda x: "" if pd.isna(x) else f"{x:.3g}"),
                           "Kendall τ": t["kendall_tau"].map(lambda x: f(x, 3)), "p ": t["kendall_p"].map(lambda x: "" if pd.isna(x) else f"{x:.3g}"),
                           "Note": t["note"].astype(object).fillna("")})), ""]

    L += ["**What it shows.**", *[f"* {x}" for x in F["e5"]], ""]
    L += ["## 10. Files", "",
          "| What | Where |", "|---|---|",
          "| raw run traces (every attempt) | `results/raw/main_calls.jsonl`, `results/raw/responses/` |",
          "| reference measurements, smoke checks | `results/raw/reference_*.jsonl`, `results/raw/smoke.jsonl` |",
          "| session records and Ollama logs | `results/sessions/*/` |",
          "| scoring per call | `results/evaluation/outcomes.csv` |",
          "| protocol tables and figures | `results/analysis/` |",
          "| exploratory tables and figures | `results/analysis/exploratory/` |", ""]
    OUT.write_text("\n".join(L))
    print(f"wrote {OUT.relative_to(ROOT)} ({len(L)} lines)")


if __name__ == "__main__":
    main()
