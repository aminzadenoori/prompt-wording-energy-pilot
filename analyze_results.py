#!/usr/bin/env python
"""Pilot analysis (protocol §8). Regenerates every table and figure from data/ and
results/ alone: no GPU, no HPC, no network.

  python analyze_results.py                              # -> results/analysis/
  python analyze_results.py --anonymize-copy DEST        # anonymised review copy of the package

Outputs (results/analysis/):
  table1_instructions.{csv,tex}   instructions, linguistic metrics, token counts, metric runtimes, validation
  table2_conditions.{csv,tex}     energy, tokens, latency, effectiveness, invalid/truncated by task/model/pair/form.
  table3_reference.{csv,tex}      reference checks: start/end, individual vs block, CV, invalid readings
  table4_contrasts.{csv,tex}      paired log contrasts, ratios, SD, adjusted contrasts (exploratory)
  figure1_cv_vs_duration.pdf, figure2_adjusted_vs_unadjusted.pdf, figure3_contrast_distributions.pdf
  item_contrasts.csv              item-level d_i (for the authors' H1 sensitivity analysis) + exclusions
  cv_conditions.csv, effectiveness_by_repetition.csv, baseline_savings.{csv,tex}, summary.json
Descriptive only: no hypothesis tests, no selection by p-value.
"""
from __future__ import annotations

import argparse
import gzip
import csv
import datetime as dt
import getpass
import json
import math
import os
import re
import shutil
import socket
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = Path(os.environ["RR437_RESULTS"]) if os.environ.get("RR437_RESULTS") else ROOT / "results"
RAW, EVAL, OUT = RESULTS / "raw", RESULTS / "evaluation", RESULTS / "analysis"
ENERGY = "total_energy_j"          # primary energy: CodeCarbon total (CPU + GPU + RAM), J
KWH_TO_J = 3_600_000.0
N_BOOT, SEED = 2000, 42
DATASETS = ["promise", "bigcodebench", "bugsinpy"]
DS_LABEL = {"promise": "PROMISE", "bigcodebench": "BigCodeBench", "bugsinpy": "BugsInPy"}
MODELS = ["qwen", "llama", "ministral", "granite"]
MODEL_LABEL = {"qwen": "Qwen3.5-9B", "llama": "Llama-3.1-8B-Instruct", "ministral": "Ministral-3-8B-Instruct-2512",
               "granite": "Granite-4.2-8B"}
SAVINGS = (0.05, 0.10, 0.20)
CALLS_PER_DAY = 100


# ============================================================================ helpers
def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def kwh_to_j(kwh: float) -> float:
    return float(kwh) * KWH_TO_J


def valid_energy(x) -> bool:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return False
    return math.isfinite(x) and x > 0


def cv(values) -> float:
    """CV = 100 x sample SD / arithmetic mean on positive readings; NaN if undefined (n < 2)."""
    v = np.asarray([x for x in values if valid_energy(x)], float)
    if len(v) < 2:
        return float("nan")
    return float(100 * v.std(ddof=1) / v.mean())


def d_value(e_a, e_b) -> float:
    """d(i) = mean(log E_B) - mean(log E_A) over the repetitions."""
    return float(np.mean(np.log(np.asarray(e_b, float))) - np.mean(np.log(np.asarray(e_a, float))))


def fmt(x, nd=3) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return ""
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    if isinstance(x, (float, np.floating)):
        return f"{x:.{nd}f}"
    return str(x)


def tex_escape(s: str) -> str:
    rep = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{",
           "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    return "".join(rep.get(c, c) for c in str(s))


def write_table(df: pd.DataFrame, name: str, caption: str, nd: int = 3) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / f"{name}.csv", index=False)
    cols = list(df.columns)
    lines = [r"\begin{table*}[t]", r"\centering\scriptsize", f"\\caption{{{tex_escape(caption)}}}",
             f"\\label{{tab:{name}}}", r"\begin{tabular}{" + "l" * len(cols) + "}", r"\toprule",
             " & ".join(tex_escape(c) for c in cols) + r" \\", r"\midrule"]
    for _, r in df.iterrows():
        lines.append(" & ".join(tex_escape(fmt(r[c], nd)) for c in cols) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    (OUT / f"{name}.tex").write_text("\n".join(lines))


# ============================================================================ loading
def final_records() -> dict[str, dict]:
    """call_id -> last ok attempt (else last attempt); same rule as pilot/evaluate.py."""
    out: dict[str, dict] = {}
    for r in read_jsonl(RAW / "main_calls.jsonl"):
        prev = out.get(r["call_id"])
        if prev is None or prev.get("status") != "ok" or r.get("status") == "ok":
            out[r["call_id"]] = r
    return out


def load_main() -> pd.DataFrame:
    man = pd.read_csv(DATA / "manifest" / "manifest_main.csv", dtype=str)
    attempts = pd.Series([r["call_id"] for r in read_jsonl(RAW / "main_calls.jsonl")], dtype=str).value_counts()
    fin = final_records()
    rows = []
    for m in man.to_dict("records"):
        r = fin.get(m["call_id"], {})
        rows.append({**m, "run": bool(r), "status": r.get("status", "not_run"),
                     "attempts": int(attempts.get(m["call_id"], 0)),
                     "technical_failure_reason": r.get("technical_failure_reason", ""),
                     **{k: r.get(k) for k in ("total_energy_j", "cpu_energy_j", "gpu_energy_j", "ram_energy_j",
                                              "co2e_kg", "input_tokens", "output_tokens", "latency_s",
                                              "measurement_window_s", "valid_output", "truncated",
                                              "reasoning_trace")},
                     "nvml_energy_j": (r.get("nvml_energy_j") or [None])[0]})
    df = pd.DataFrame(rows)
    df["repetition"] = df["repetition"].astype(int)
    for c in ("total_energy_j", "cpu_energy_j", "gpu_energy_j", "ram_energy_j", "co2e_kg", "input_tokens",
              "output_tokens", "latency_s", "measurement_window_s", "nvml_energy_j"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["valid_reading"] = (df["status"] == "ok") & df[ENERGY].apply(valid_energy)
    return df


def item_strata() -> dict[tuple, str]:
    """(dataset, item_id) -> bootstrap stratum / cluster label."""
    s = {}
    for r in csv.DictReader(open(DATA / "items_promise.csv")):
        s[("promise", r["item_id"])] = r["label"]
    p = DATA / "bugsinpy_candidates.csv"
    if p.exists():
        for r in csv.DictReader(open(p)):
            s[("bugsinpy", r["item_id"])] = r["project"]
    return s


# ============================================================================ paired contrasts
def paired_items(df: pd.DataFrame) -> pd.DataFrame:
    strata = item_strata()
    out = []
    for (ds, mk, pair, item), g in df.groupby(["dataset", "model_key", "pair", "item_id"], sort=True):
        reasons, e, tin, tout = [], {}, {}, {}
        for f in ("A", "B"):
            gf = g[g["formulation"] == f].set_index("repetition")
            for rep in (1, 2):
                if rep not in gf.index:
                    reasons.append(f"{f} r{rep}: not in manifest")
                    continue
                r = gf.loc[rep]
                if r["status"] == "not_run":
                    reasons.append(f"{f} r{rep}: not run")
                elif r["status"] != "ok":
                    reasons.append(f"{f} r{rep}: technical failure ({r['technical_failure_reason']})")
                elif not valid_energy(r[ENERGY]):
                    reasons.append(f"{f} r{rep}: energy not finite/positive")
            ok = gf[gf["valid_reading"]]
            e[f], tin[f], tout[f] = ok[ENERGY].tolist(), ok["input_tokens"].tolist(), ok["output_tokens"].tolist()
        complete = not reasons and len(e["A"]) == 2 and len(e["B"]) == 2
        row = {"dataset": ds, "model_key": mk, "pair": pair, "item_id": item,
               "stratum": strata.get((ds, item), "all") if ds != "bugsinpy" else "all",
               "project": strata.get((ds, item), "") if ds == "bugsinpy" else "",
               "complete": complete, "exclusion_reason": "; ".join(reasons)}
        if complete:
            row.update(d=d_value(e["A"], e["B"]), mean_log_E_A=float(np.mean(np.log(e["A"]))),
                       mean_log_E_B=float(np.mean(np.log(e["B"]))), mean_E_A_j=float(np.mean(e["A"])),
                       mean_E_B_j=float(np.mean(e["B"])),
                       delta_input=float(np.mean(tin["B"]) - np.mean(tin["A"])),
                       delta_output=float(np.mean(tout["B"]) - np.mean(tout["A"])))
        out.append(row)
    return pd.DataFrame(out)


def fit_adjusted(d, din, dout) -> tuple[float | None, str, dict]:
    """Intercept a of d = a + b*din + c*dout. A predictor that is identically zero is omitted; a constant
    non-zero predictor makes the zero-difference intercept non-identifiable; rank deficiency or fewer than
    two residual degrees of freedom -> non-estimable."""
    d, din, dout = (np.asarray(x, float) for x in (d, din, dout))
    cols, names = [np.ones_like(d)], ["a"]
    for x, nm in ((din, "b_delta_input"), (dout, "b_delta_output")):
        if np.all(x == 0):
            continue                                   # omitted: identically zero
        if np.all(x == x[0]):
            return None, f"non-estimable: {nm[2:]} constant non-zero ({x[0]:g}); intercept not identifiable", {}
        cols.append(x)
        names.append(nm)
    X = np.column_stack(cols)
    if len(d) - X.shape[1] < 2:
        return None, f"non-estimable: insufficient data (n={len(d)}, p={X.shape[1]})", {}
    if np.linalg.matrix_rank(X) < X.shape[1]:
        return None, "non-estimable: rank deficient", {}
    beta, *_ = np.linalg.lstsq(X, d, rcond=None)
    return float(beta[0]), "ok", dict(zip(names, map(float, beta)))


def bootstrap(items: pd.DataFrame, stat, rng: np.random.Generator) -> tuple[float, float, int]:
    """Paired item bootstrap (resample items, keeping each item's matched A/B observations), stratified by
    `stratum` (PROMISE class). Returns (2.5%, 97.5%, number of estimable resamples)."""
    groups = [g.index.to_numpy() for _, g in items.groupby("stratum")]
    vals = []
    for _ in range(N_BOOT):
        idx = np.concatenate([rng.choice(ix, size=len(ix), replace=True) for ix in groups])
        v = stat(items.loc[idx])
        if v is not None and math.isfinite(v):
            vals.append(v)
    if len(vals) < 0.95 * N_BOOT:
        return float("nan"), float("nan"), len(vals)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)), len(vals)


def contrast_summary(items: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    rows = []
    for (ds, mk, pair), g in items.groupby(["dataset", "model_key", "pair"], sort=True):
        c = g[g["complete"]].reset_index(drop=True)
        row = {"dataset": ds, "model_key": mk, "pair": pair, "n_items": len(g), "n_complete": len(c),
               "n_excluded": int((~g["complete"]).sum())}
        if len(c):
            d = c["d"].to_numpy()
            lo, hi, _ = bootstrap(c, lambda x: float(x["d"].mean()), rng) if len(c) >= 2 else (np.nan, np.nan, 0)
            a, why, coef = fit_adjusted(d, c["delta_input"], c["delta_output"])
            alo = ahi = np.nan
            nb = 0
            if a is not None:
                alo, ahi, nb = bootstrap(c, lambda x: fit_adjusted(x["d"], x["delta_input"], x["delta_output"])[0], rng)
            row.update(mean_d=d.mean(), mean_d_ci_low=lo, mean_d_ci_high=hi,
                       sd_d=d.std(ddof=1) if len(d) > 1 else np.nan, median_d=np.median(d),
                       q1_d=np.percentile(d, 25), q3_d=np.percentile(d, 75), ratio_exp_mean_d=math.exp(d.mean()),
                       ratio_ci_low=math.exp(lo) if math.isfinite(lo) else np.nan,
                       ratio_ci_high=math.exp(hi) if math.isfinite(hi) else np.nan,
                       mean_delta_input=c["delta_input"].mean(), mean_delta_output=c["delta_output"].mean(),
                       adjusted_a=a, adjusted_ci_low=alo, adjusted_ci_high=ahi, adjusted_status=why,
                       adjusted_coefficients=json.dumps(coef) if coef else "", adjusted_boot_estimable=nb,
                       n_projects=c["project"].nunique() if ds == "bugsinpy" else np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


# ============================================================================ effectiveness
def macro_f1(pred: list[str], gold: list[str]) -> float:
    f1s = []
    for c in ("F", "NF"):
        tp = sum(p == c and g == c for p, g in zip(pred, gold))
        npred, ngold = sum(p == c for p in pred), sum(g == c for g in gold)
        prec = tp / npred if npred else 0.0
        rec = tp / ngold if ngold else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return float(np.mean(f1s))


def effectiveness() -> tuple[pd.DataFrame, pd.DataFrame]:
    p = EVAL / "outcomes.csv"
    if not p.exists():
        return pd.DataFrame(), pd.DataFrame()
    o = pd.read_csv(p, dtype=str, keep_default_na=False)
    reps = []
    for (ds, mk, pair, f, rep), g in o.groupby(["dataset", "model_key", "pair", "formulation", "repetition"]):
        scored = g[g["eval_status"].isin(["evaluated", "invalid_output"])]
        if ds == "promise":
            val = macro_f1(scored["prediction"].tolist(), scored["gold"].tolist()) if len(scored) else np.nan
        else:
            val = scored["correct"].astype(int).mean() if len(scored) else np.nan
        reps.append({"dataset": ds, "model_key": mk, "pair": pair, "formulation": f, "repetition": int(rep),
                     "metric": {"promise": "macro-F1", "bigcodebench": "pass@1", "bugsinpy": "plausible rate"}[ds],
                     "value": val, "n_scored": len(scored), "n_invalid": int((g["eval_status"] == "invalid_output").sum()),
                     "n_technical_failure": int((g["eval_status"] == "technical_failure").sum()),
                     "n_unavailable": int((g["eval_status"] == "unavailable").sum()),
                     "n_not_run": int((g["eval_status"] == "not_run").sum())})
    reps = pd.DataFrame(reps)
    agg = (reps.groupby(["dataset", "model_key", "pair", "formulation", "metric"], as_index=False)
           .agg(effectiveness=("value", "mean"), eff_reps=("value", "count"), n_invalid=("n_invalid", "sum"),
                n_unavailable=("n_unavailable", "sum")))
    return reps, agg


# ============================================================================ tables
def table1() -> pd.DataFrame:
    log = pd.read_csv(DATA / "validation" / "validation_log.csv", dtype=str, keep_default_na=False)
    form = pd.read_csv(DATA / "metrics" / "formulations.csv", dtype=str, keep_default_na=False).set_index("candidate_id")
    pairs = pd.read_csv(DATA / "metrics" / "pairs_auto.csv", dtype=str, keep_default_na=False)
    pairs = pairs.set_index(pairs["A_id"] + "|" + pairs["B_id"])
    rows = []
    for _, v in log.iterrows():
        pa = pairs.loc[v["A_id"] + "|" + v["B_id"]]
        for f, cid in (("A", v["A_id"]), ("B", v["B_id"])):
            r = form.loc[cid]
            rows.append({"dataset": r["dataset"], "pair": r["pair"], "formulation": f, "instruction": r["text"],
                         "words": r["words"], "sentences": r["sentences"], "syll_per_word": r["mean_syll_per_word"],
                         "FRE": r["fre"], "dep_distance": r["mean_dep_distance"], "zipf": r["mean_zipf_freq"],
                         **{f"tokens_{m}": r[f"tokens_{m}"] for m in MODELS},
                         "delta_words_pct": pa["delta_words_pct"], "delta_FRE": pa["delta_fre"], "MIS": pa["mis"],
                         "rt_ms_FRE": r["runtime_ms_fre_counts"], "rt_ms_dep": r["runtime_ms_dep_distance"],
                         "rt_ms_zipf": r["runtime_ms_lexfreq"], "rt_ms_MIS": pa["runtime_ms_mis"],
                         "E1": v["E1"], "E2": v["E2"], "decision": v["decision"]})
    return pd.DataFrame(rows)


def table2(df: pd.DataFrame, eff: pd.DataFrame) -> pd.DataFrame:
    rows = []
    oc = EVAL / "outcomes.csv"
    extra = (pd.read_csv(oc, dtype=str, keep_default_na=False) if oc.exists() else pd.DataFrame())
    for (ds, mk, pair, f), g in df.groupby(["dataset", "model_key", "pair", "formulation"], sort=True):
        v = g[g["valid_reading"]]
        run = g[g["run"]]
        row = {"dataset": ds, "model_key": mk, "pair": pair, "formulation": f, "n_planned": len(g),
               "n_run": len(run), "n_valid_energy": len(v), "n_technical_failure": int((run["status"] != "ok").sum()),
               "n_retried_calls": int((g["attempts"] > 1).sum()), "energy_j_mean": v[ENERGY].mean(),
               "energy_j_sd": v[ENERGY].std(ddof=1), "gpu_j_mean": v["gpu_energy_j"].mean(),
               "cpu_j_mean": v["cpu_energy_j"].mean(), "ram_j_mean": v["ram_energy_j"].mean(),
               "nvml_gpu_j_mean": v["nvml_energy_j"].mean(), "co2e_g_mean": 1000 * v["co2e_kg"].mean(),
               "input_tokens_mean": v["input_tokens"].mean(), "output_tokens_mean": v["output_tokens"].mean(),
               "latency_s_mean": v["latency_s"].mean(),
               "format_noncompliant": int((run["valid_output"] == False).sum()),  # noqa: E712  strict rule
               "label_with_extra_text": (int((extra[(extra["dataset"] == ds) & (extra["model_key"] == mk) &
                                                   (extra["pair"] == pair) & (extra["formulation"] == f)]
                                             .get("label_with_extra_text", pd.Series(dtype=str)) == "1").sum())
                                         if len(extra) and ds == "promise" else np.nan),
               "truncated": int((run["truncated"] == True).sum())}  # noqa: E712
        if len(eff):
            e = eff[(eff["dataset"] == ds) & (eff["model_key"] == mk) & (eff["pair"] == pair) & (eff["formulation"] == f)]
            row.update(metric=e["metric"].iloc[0] if len(e) else "", effectiveness=e["effectiveness"].iloc[0] if len(e) else np.nan,
                       eval_unavailable=int(e["n_unavailable"].iloc[0]) if len(e) else np.nan)
        else:
            row.update(metric="unavailable (evaluation not run)", effectiveness=np.nan, eval_unavailable=np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


def reference_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    ind = pd.DataFrame(read_jsonl(RAW / "reference_individual.jsonl"))
    blk = pd.DataFrame(read_jsonl(RAW / "reference_blocks.jsonl"))
    rows, cvrows = [], []
    if len(ind):
        ind["valid"] = (ind["status"] == "ok") & ind[ENERGY].apply(valid_energy)
        ind["ts"] = pd.to_datetime(ind["timestamp_start"])
        ind["te"] = pd.to_datetime(ind["timestamp_end"])
        for (mk, sess, b, ds), g in ind.groupby(["model_key", "session_id", "boundary", "dataset"], sort=True):
            g = g.sort_values("ts")
            v = g[g["valid"]]
            gaps = (g["ts"].iloc[1:].to_numpy() - g["te"].iloc[:-1].to_numpy()) / np.timedelta64(1, "s") if len(g) > 1 else []
            rows.append({"model_key": mk, "session_id": sess, "boundary": b, "mode": f"{ds} individual",
                         "n_attempts": len(g), "n_valid": len(v), "n_invalid_reading": int((~g["valid"]).sum()),
                         "energy_j_mean": v[ENERGY].mean(), "energy_j_median": v[ENERGY].median(),
                         "energy_j_sd": v[ENERGY].std(ddof=1), "cv_pct": cv(v[ENERGY]),
                         "duration_s_mean": v["latency_s"].mean(), "inter_call_gap_s_median": float(np.median(gaps)) if len(gaps) else np.nan,
                         "nvml_gpu_j_mean": np.mean([x[0] for x in v["nvml_energy_j"] if x and x[0] is not None]) if len(v) else np.nan})
            cvrows.append({"source": "reference", "dataset": ds, "model_key": mk, "cv_pct": cv(v[ENERGY]),
                           "duration_s_mean": v["latency_s"].mean()})
    if len(blk):
        blk["valid"] = (blk["status"] == "ok") & blk[ENERGY].apply(valid_energy)
        for (mk, sess, b), g in blk.groupby(["model_key", "session_id", "boundary"], sort=True):
            v = g[g["valid"]]
            rows.append({"model_key": mk, "session_id": sess, "boundary": b, "mode": "promise block of 5 (per call)",
                         "n_attempts": len(g), "n_valid": len(v), "n_invalid_reading": int((~g["valid"]).sum()),
                         "energy_j_mean": v["total_energy_j_per_call"].mean(), "energy_j_median": np.nan,
                         "energy_j_sd": np.nan, "cv_pct": np.nan,
                         "duration_s_mean": (v["block_latency_s"] / v["block_size"]).mean(),
                         "inter_call_gap_s_median": np.nan, "block_total_j": v[ENERGY].mean()})
    t = pd.DataFrame(rows)
    if len(t):
        # start/end comparison (medians of individual calls) and block-vs-individual (means) per session
        t["end_vs_start_median_pct"] = np.nan
        t["block_vs_individual_mean_pct"] = np.nan
        for i, r in t.iterrows():
            same = t[(t["model_key"] == r["model_key"]) & (t["session_id"] == r["session_id"]) & (t["mode"] == r["mode"])]
            if r["boundary"] == "end" and r["mode"].endswith("individual"):
                s = same[same["boundary"] == "start"]
                if len(s) and valid_energy(s["energy_j_median"].iloc[0]):
                    t.at[i, "end_vs_start_median_pct"] = 100 * (r["energy_j_median"] / s["energy_j_median"].iloc[0] - 1)
            if r["mode"].startswith("promise block"):
                ii = t[(t["model_key"] == r["model_key"]) & (t["session_id"] == r["session_id"]) &
                       (t["boundary"] == r["boundary"]) & (t["mode"] == "promise individual")]
                if len(ii) and valid_energy(ii["energy_j_mean"].iloc[0]):
                    t.at[i, "block_vs_individual_mean_pct"] = 100 * (r["energy_j_mean"] / ii["energy_j_mean"].iloc[0] - 1)
    return t, pd.DataFrame(cvrows)


def cv_conditions(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for key, g in df[df["valid_reading"]].groupby(["dataset", "model_key", "pair", "formulation", "item_id"]):
        rows.append({**dict(zip(["dataset", "model_key", "pair", "formulation", "item_id"], key)), "n": len(g),
                     "cv_pct": cv(g[ENERGY]), "duration_s_mean": g["latency_s"].mean(), "energy_j_mean": g[ENERGY].mean()})
    return pd.DataFrame(rows)


def baseline(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    a = df[(df["formulation"] == "A") & df["valid_reading"]]
    for (ds, mk), g in a.groupby(["dataset", "model_key"], sort=True):
        m = g[ENERGY].mean()
        row = {"dataset": ds, "model_key": mk, "n_A_readings": len(g), "mean_energy_A_j": m,
               "daily_energy_A_wh_100_calls": m * CALLS_PER_DAY / 3600}
        for s in SAVINGS:
            row[f"illustrative_saving_{int(s * 100)}pct_wh_per_day"] = m * CALLS_PER_DAY * s / 3600
        rows.append(row)
    return pd.DataFrame(rows)


# ============================================================================ figures
# Colours: a categorical palette checked for colour-vision deficiency (adjacent pairs) and, for the two pairs,
# all-pairs; marker shape repeats every colour so that no figure depends on colour alone. Wording A is drawn in
# light grey (open markers) and wording B in dark grey (filled markers) in every figure.
TASK_COLOR = {"promise": "#257de0", "bigcodebench": "#f47230", "bugsinpy": "#00b894"}
MODEL_COLOR = {"qwen": "#257de0", "llama": "#f47230", "ministral": "#00b894", "granite": "#f2a600"}
MODEL_MARKER = {"qwen": "o", "llama": "s", "ministral": "^", "granite": "D"}
PAIR_STYLE = {"P1": ("#6a4ce2", "o"), "P2": ("#008a17", "s")}
FORM_COLOR = {"A": "#a6a6a6", "B": "#3d3d3d"}
INK, MUTED, RULE = "#191919", "#666666", "#d9d9d9"
SAMPLING_S = 1.0          # CodeCarbon measure_power_secs (config.yaml)


def plot_style() -> None:
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams.update({
        "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix", "savefig.dpi": 300, "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "text.color": INK, "axes.labelcolor": INK,
        "axes.edgecolor": MUTED, "axes.linewidth": .6, "xtick.color": MUTED, "ytick.color": MUTED,
        "xtick.labelcolor": INK, "ytick.labelcolor": INK, "xtick.major.width": .6, "ytick.major.width": .6,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False, "grid.color": RULE,
        "grid.linewidth": .5, "legend.frameon": False, "savefig.bbox": "tight", "savefig.pad_inches": .02})


def ratio_axis(ax, ticks: list[float], percent: bool, axis: str = "x") -> None:
    """Log scale for a B/A ratio, labelled as a percentage change or as a multiple."""
    import matplotlib.ticker as mt
    set_scale, get_axis = (ax.set_xscale, ax.xaxis) if axis == "x" else (ax.set_yscale, ax.yaxis)
    set_scale("log")
    lab = [("0" if t == 1 else f"{100 * (t - 1):+.0f}%") if percent else
           (f"{t:g}" if t >= 1 else f"1/{1 / t:g}") for t in ticks]
    get_axis.set_major_locator(mt.FixedLocator(ticks))
    get_axis.set_major_formatter(mt.FixedFormatter(lab))
    get_axis.set_minor_locator(mt.NullLocator())
    (ax.axvline if axis == "x" else ax.axhline)(1, c=MUTED, lw=.6, zorder=0)
    ax.grid(True, axis=axis, zorder=0)


def log_ticks(ax, axis: str = "y", subs=(1, 2, 5)) -> None:
    """Plain-number labels on a log axis (300, 1000, 3000 rather than 3 x 10^2)."""
    import matplotlib.ticker as mt
    a = ax.yaxis if axis == "y" else ax.xaxis
    a.set_major_locator(mt.LogLocator(subs=subs))
    a.set_major_formatter(mt.FuncFormatter(lambda v, _: f"{v:g}"))
    a.set_minor_locator(mt.NullLocator())


def pair_legend(fig, extra=()) -> None:
    from matplotlib.lines import Line2D
    h = [Line2D([], [], c=c, marker=m, ls="", ms=5, label=f"pair {p}") for p, (c, m) in PAIR_STYLE.items()]
    fig.legend(handles=h + list(extra), loc="lower center", ncol=len(h) + len(extra), bbox_to_anchor=(.5, -.02))


def figures(cvc: pd.DataFrame, cvref: pd.DataFrame, summ: pd.DataFrame, items: pd.DataFrame) -> list[str]:
    plot_style()
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    made = []

    # Figure 1: CV vs mean inference duration
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for (ds, mk), g in cvc.dropna(subset=["cv_pct"]).groupby(["dataset", "model_key"]) if len(cvc) else []:
        ax.scatter(g["duration_s_mean"], g["cv_pct"], s=8, alpha=.5, c=TASK_COLOR[ds], marker=MODEL_MARKER.get(mk, "o"),
                   lw=0, label=f"{DS_LABEL[ds]} / {MODEL_LABEL.get(mk, mk)}")
    if len(cvref):
        r = cvref.dropna(subset=["cv_pct"])
        ax.scatter(r["duration_s_mean"], r["cv_pct"], s=40, facecolors="none", edgecolors=INK, label="reference (individual)")
    ax.set_xscale("log")
    log_ticks(ax, "x")
    ax.grid(True, which="major")
    ax.axvline(SAMPLING_S, c=INK, lw=.8, ls=(0, (4, 2)), zorder=1)
    ax.text(SAMPLING_S * 1.06, ax.get_ylim()[1] * .97, "CodeCarbon sampling\ninterval (1 s)", va="top", fontsize=7)
    ax.set_xlabel("mean inference duration per condition (s, log scale)")
    ax.set_ylabel("CV of energy (%)")
    ax.set_title("Figure 1. CV vs inference duration (main: n = 2 per condition)")
    h = [Line2D([], [], c=c, marker="o", ls="", ms=5, label=DS_LABEL[d]) for d, c in TASK_COLOR.items()]
    h += [Line2D([], [], c=MUTED, marker=m, ls="", ms=4, label=MODEL_LABEL[k]) for k, m in MODEL_MARKER.items()]
    h += [Line2D([], [], marker="o", mfc="none", mec=INK, ls="", ms=7, label="reference (individual)")]
    ax.legend(handles=h, ncol=4, loc="upper center", bbox_to_anchor=(.5, -.14))
    fig.savefig(OUT / "figure1_cv_vs_duration.pdf")
    fig.savefig(OUT / "figure1_cv_vs_duration.png", dpi=300)
    plt.close(fig)
    made.append("figure1_cv_vs_duration.pdf")

    # Figure 2: where the workload-adjusted contrast is identifiable, and how it compares with the unadjusted one
    s = summ.dropna(subset=["mean_d"]) if len(summ) and "mean_d" in summ else pd.DataFrame()
    fig = plt.figure(figsize=(7.16, 3.6))
    ax, bx = fig.add_axes((.24, .47, .74, .3)), fig.add_axes((.24, .1, .45, .22))
    cols = [(ds, p) for ds in DATASETS for p in ("P1", "P2")]
    for i, m in enumerate(MODELS):
        for j, (ds, pair) in enumerate(cols):
            r = s[(s["dataset"] == ds) & (s["model_key"] == m) & (s["pair"] == pair)] if len(s) else s
            if not len(r):
                continue
            st = str(r["adjusted_status"].iloc[0])
            ok = st == "ok"
            k = re.search(r"constant non-zero \(([-\d.]+)\)", st)
            ax.add_patch(plt.Rectangle((j - .48, i - .46), .96, .92, color="#cce3fd" if ok else "#f2f2f2", lw=0))
            ax.text(j, i, "yes" if ok else (f"Δin = {k.group(1)}" if k else "n.e."), ha="center", va="center",
                    fontsize=6.5, color=INK if ok else MUTED, fontweight="bold" if ok else "normal")
    ax.set_xlim(-.5, len(cols) - .5)
    ax.set_ylim(len(MODELS) - .5, -.5)
    ax.set_xticks(range(len(cols)), [p for _, p in cols])
    for j, ds in enumerate(DATASETS):
        ax.text(2 * j + .5, -.75, DS_LABEL[ds], ha="center", va="bottom", fontsize=7.5)
    ax.set_yticks(range(len(MODELS)), [MODEL_LABEL[m] for m in MODELS])
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("Is the workload-adjusted contrast identifiable? Δin = k: B has k more input tokens than A for "
                 "every item,\nso the intercept at zero difference is not identifiable.", pad=18, fontsize=7.5)
    est = s[s["adjusted_status"] == "ok"] if len(s) else s
    for k, r in enumerate(est.itertuples()):
        for y, (lo, mid, hi), mk, mfc in ((k - .12, (r.mean_d_ci_low, r.mean_d, r.mean_d_ci_high), "o", INK),
                                          (k + .12, (r.adjusted_ci_low, r.adjusted_a, r.adjusted_ci_high), "D", "white")):
            bx.plot(np.exp([lo, hi]), [y, y], c=INK, lw=1, solid_capstyle="round")
            bx.plot(math.exp(mid), y, mk, c=INK, mfc=mfc, ms=4.5, mew=1)
    ratio_axis(bx, [.8, .9, 1, 1.1, 1.25], percent=True)
    bx.set_yticks(range(len(est)), [f"{DS_LABEL[r.dataset]} · {MODEL_LABEL[r.model_key]} · {r.pair}"
                                    for r in est.itertuples()])
    bx.set_ylim(len(est) - .5, -.5)
    bx.spines["left"].set_visible(False)
    bx.tick_params(axis="y", length=0)
    bx.set_xlabel("energy of B relative to A (log scale; 95% item bootstrap CI)")
    bx.set_title("Estimable combinations only", fontsize=7.5)
    bx.legend(handles=[Line2D([], [], c=INK, marker="o", ms=4.5, label="unadjusted"),
                       Line2D([], [], c=INK, marker="D", mfc="white", ms=4.5, label="workload-adjusted")],
              loc="center left", bbox_to_anchor=(1.03, .5))
    fig.suptitle("Figure 2. Workload-adjusted contrast: identifiability and comparison with the unadjusted contrast",
                 y=1.04)
    fig.savefig(OUT / "figure2_adjusted_vs_unadjusted.pdf")
    fig.savefig(OUT / "figure2_adjusted_vs_unadjusted.png", dpi=300)
    plt.close(fig)
    made.append("figure2_adjusted_vs_unadjusted.pdf")

    # Figure 3: item-level ratios B/A by task, model and pair (dots: items; bar: interquartile range; tick: median)
    c = items[items["complete"]] if len(items) else items
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.7), sharex=True, sharey=True)
    rng = np.random.default_rng(SEED)
    for ax, ds in zip(axes, DATASETS):
        sub = c[c["dataset"] == ds] if len(c) else c
        for i, m in enumerate(MODELS):
            for pair, off in (("P1", -.2), ("P2", .2)):
                x = np.exp(sub[(sub["model_key"] == m) & (sub["pair"] == pair)]["d"].to_numpy()) if len(sub) else []
                if not len(x):
                    continue
                col, mk = PAIR_STYLE[pair]
                ax.scatter(x, i + off + rng.uniform(-.09, .09, len(x)), s=6, c=col, marker=mk, alpha=.45, lw=0, zorder=2)
                q1, med, q3 = np.quantile(x, [.25, .5, .75])
                ax.plot([q1, q3], [i + off] * 2, c=INK, lw=2.2, solid_capstyle="round", zorder=3)
                ax.plot([med, med], [i + off - .13, i + off + .13], c=INK, lw=1.4, zorder=4)
        ratio_axis(ax, [1 / 16, 1 / 4, 1, 4, 16], percent=False)
        ax.set_title(DS_LABEL[ds])
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    axes[0].set_yticks(range(len(MODELS)), [MODEL_LABEL[m] for m in MODELS])
    axes[0].set_ylim(len(MODELS) - .5, -.5)
    axes[1].set_xlabel("energy of wording B / wording A for one item (both repetitions; log scale)")
    pair_legend(fig, [Line2D([], [], c=INK, lw=2.2, label="interquartile range, median")])
    fig.suptitle("Figure 3. Item-level energy ratios of wording B vs A by task, model and pair", y=1.0)
    fig.tight_layout(rect=(0, .07, 1, 1))
    fig.savefig(OUT / "figure3_contrast_distributions.pdf")
    fig.savefig(OUT / "figure3_contrast_distributions.png", dpi=300)
    plt.close(fig)
    made.append("figure3_contrast_distributions.pdf")
    return made


# ============================================================================ main analysis
def analyze() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_main()
    reps, eff = effectiveness()
    items = paired_items(df)
    summ = contrast_summary(items)
    t3, cvref = reference_tables()
    cvc = cv_conditions(df)

    t1 = table1()
    write_table(t1, "table1_instructions", "Instructions, linguistic metrics, token counts, metric runtimes (ms) and validation")
    t2 = table2(df, eff)
    write_table(t2, "table2_conditions", "Energy (J), tokens, latency, effectiveness and invalid/truncated outputs by task/model/pair/formulation")
    write_table(t3, "table3_reference", "Reference checks: start/end, individual vs block (per call), CV and invalid readings")
    t4 = summ.copy()
    if len(t4) and len(eff):
        for f in ("A", "B"):
            e = eff[eff["formulation"] == f][["dataset", "model_key", "pair", "effectiveness"]].rename(columns={"effectiveness": f"effectiveness_{f}"})
            t4 = t4.merge(e, on=["dataset", "model_key", "pair"], how="left")
        t4["effectiveness_B_minus_A"] = t4["effectiveness_B"] - t4["effectiveness_A"]
    write_table(t4, "table4_contrasts", "Paired log-energy contrasts (B vs A), ratios exp(mean d), SD across items; "
                "workload-adjusted intercepts (exploratory); effectiveness difference")
    items.to_csv(OUT / "item_contrasts.csv", index=False)
    cvc.to_csv(OUT / "cv_conditions.csv", index=False)
    reps.to_csv(OUT / "effectiveness_by_repetition.csv", index=False)
    bl = baseline(df)
    write_table(bl, "baseline_savings", f"Mean energy of A and ILLUSTRATIVE 5/10/20% savings at {CALLS_PER_DAY} calls/day "
                "(not observed savings; not a validated practical threshold)")
    cv_summary = (cvc.groupby(["dataset", "model_key"])["cv_pct"].agg(["count", "median", "mean"]).reset_index()
                  if len(cvc) else pd.DataFrame())
    cv_summary.to_csv(OUT / "cv_summary_by_dataset_model.csv", index=False)
    figs = figures(cvc, cvref, summ, items)
    ref_ind = read_jsonl(RAW / "reference_individual.jsonl")
    ref_blk = read_jsonl(RAW / "reference_blocks.jsonl")
    summary = {
        "generated": dt.datetime.now(dt.timezone.utc).isoformat(),
        "planned_main_calls": len(df), "completed_main_calls": int((df["status"] == "ok").sum()),
        "main_calls_not_run": int((df["status"] == "not_run").sum()),
        "main_calls_final_technical_failure": int(((df["status"] != "ok") & (df["status"] != "not_run")).sum()),
        "main_attempts_total": len(read_jsonl(RAW / "main_calls.jsonl")),
        "main_retries": int((df["attempts"] - 1).clip(lower=0).sum()),
        "failed_attempt_reasons": dict(__import__("collections").Counter(
            r.get("technical_failure_reason", "") for r in read_jsonl(RAW / "main_calls.jsonl") if r.get("status") != "ok")),
        "reference_individual_attempts": len(ref_ind),
        "reference_individual_ok": sum(r.get("status") == "ok" for r in ref_ind),
        "reference_block_attempts": len(ref_blk), "reference_block_ok": sum(r.get("status") == "ok" for r in ref_blk),
        "paired_items_complete": int(items["complete"].sum()) if len(items) else 0,
        "paired_items_excluded": int((~items["complete"]).sum()) if len(items) else 0,
        "effectiveness_available": bool(len(eff)), "energy_metric": ENERGY, "bootstrap": {"B": N_BOOT, "seed": SEED},
        "figures": figs,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps(summary, indent=1, default=str))


# ============================================================================ anonymised copy
def identity_strings(extra: list[str]) -> dict[str, str]:
    """Strings to remove, found at run time (nothing identifying is stored in this script)."""
    subs: dict[str, str] = {}
    home = str(Path.home())
    subs[str(ROOT)] = "<REPO>"
    subs[home] = "<HOME>"
    parent = str(Path(home).parent)
    if parent not in ("/", "/home"):
        subs[parent] = "<HOME_ROOT>"
    user = getpass.getuser()
    subs[user] = "<USER>"
    for cmd in (["git", "config", "--global", "user.email"], ["git", "config", "--global", "user.name"]):
        try:
            v = subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout.strip()
            if v:
                subs[v] = "<IDENTITY>"
        except Exception:  # noqa: BLE001
            pass
    hosts = {socket.gethostname(), socket.getfqdn()}
    for p in (RESULTS / "sessions").glob("*/session.json"):
        try:
            env = json.loads(p.read_text()).get("environment", {})
            for k in ("hostname", "host", "node"):
                if env.get(k):
                    hosts.add(str(env[k]))
        except Exception:  # noqa: BLE001
            pass
    for h in hosts:
        # a reverse-DNS name (e.g. 1.0.0.127.in-addr.arpa) or a fragment such as "1" is not an identity: replacing it
        # would rewrite ordinary digits and words throughout the copy
        if not h or h == "localhost" or h.endswith((".in-addr.arpa", ".ip6.arpa")):
            continue
        for v in (h, h.split(".")[0]):
            if len(v) >= 3 and not v.isdigit():
                subs[v] = "<HOST>"
    for x in extra:
        subs[x] = "<REDACTED>"
    return dict(sorted(subs.items(), key=lambda kv: -len(kv[0])))


SECRET_PATTERNS = [re.compile(p) for p in (r"hf_[A-Za-z0-9]{30,}", r"gh[pousr]_[A-Za-z0-9]{30,}",
                                           r"(?i)(api[_-]?key|token|password|secret)\s*[=:]\s*['\"]?[A-Za-z0-9_\-]{16,}")]
NODE_PATTERN = re.compile(r"\bg?node\d+\b")
IP_PATTERN = re.compile(r"\b(?!127\.0\.0\.1\b)(?!0\.0\.0\.0\b)(?:\d{1,3}\.){3}\d{1,3}\b")


def anonymize_copy(dest: Path, extra: list[str]) -> None:
    dest = dest.resolve()
    if dest.exists():
        raise SystemExit(f"{dest} exists; choose a new directory")
    tracked = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True).stdout.split()
    files = sorted(set(tracked) | {str(p.relative_to(ROOT)) for p in RESULTS.rglob("*") if p.is_file()})
    subs = identity_strings(extra)
    report = {"replacements": {}, "files": 0, "binary_copied": [], "remaining_hits": []}
    for rel in files:
        src, out = ROOT / rel, dest / rel
        if not src.is_file():
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        raw = src.read_bytes()
        is_gz = rel.endswith(".gz")
        if is_gz:  # gzipped logs are cleaned like text and re-compressed
            raw = gzip.decompress(raw)
        # logs may contain stray non-UTF-8 bytes: keep them byte-exact (surrogateescape) but still clean the text
        errs = "surrogateescape" if (is_gz or rel.endswith(".log")) else "strict"
        try:
            text = raw.decode("utf-8", errs)
        except UnicodeDecodeError:
            shutil.copy2(src, out)
            report["binary_copied"].append(rel)
            continue
        for k, v in subs.items():
            n = text.count(k)
            if n:
                text = text.replace(k, v)
                report["replacements"][v] = report["replacements"].get(v, 0) + n
        for pat, v in [(p, "<SECRET>") for p in SECRET_PATTERNS] + [(NODE_PATTERN, "<NODE>")] + \
                      ([(IP_PATTERN, "<IP>")] if rel.startswith("results/sessions") else []):
            text, n = pat.subn(v, text)
            if n:
                report["replacements"][v] = report["replacements"].get(v, 0) + n
        if is_gz:
            out.write_bytes(gzip.compress(text.encode("utf-8", errs), mtime=0))
        else:
            out.write_bytes(text.encode("utf-8", errs))
        report["files"] += 1
    # verification pass
    for p in dest.rglob("*"):
        if p.is_file() and str(p.relative_to(dest)) not in report["binary_copied"]:
            b = p.read_bytes()
            t = (gzip.decompress(b) if p.suffix == ".gz" else b).decode("utf-8", "replace")
            for k in subs:
                if k in t:
                    report["remaining_hits"].append(f"{p.relative_to(dest)}: {subs[k]}")
    pdfs = [b for b in report["binary_copied"] if b.endswith(".pdf")]
    lines = ["# Anonymisation report", "", f"Generated {dt.datetime.now(dt.timezone.utc).isoformat()} by "
             "`analyze_results.py --anonymize-copy`.", "",
             "Removed: absolute paths, home directory, user name, git identity, host names, compute-node names, "
             "IP addresses in session snapshots, credential-like strings. Not copied: `.git/`, `external/` "
             "(models, mirrors, workspaces), `.venv/`, `logs/` (Slurm logs).", "",
             f"Text files rewritten: {report['files']}", "", "| placeholder | occurrences |", "|---|---|"]
    lines += [f"| `{k}` | {v} |" for k, v in sorted(report["replacements"].items())]
    lines += ["", f"Binary files copied unchanged: {len(report['binary_copied'])} "
              f"(figures generated by this script: {', '.join(pdfs) or 'none'}).", "",
              f"Remaining identifying strings after verification: {len(report['remaining_hits'])}"]
    lines += [f"- {h}" for h in report["remaining_hits"]]
    (dest / "ANONYMIZATION_REPORT.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    if report["remaining_hits"]:
        raise SystemExit("anonymisation incomplete: see ANONYMIZATION_REPORT.md")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--anonymize-copy", metavar="DEST", type=Path)
    ap.add_argument("--scrub", action="append", default=[], help="extra string to redact in the copy (repeatable)")
    a = ap.parse_args()
    if a.anonymize_copy:
        anonymize_copy(a.anonymize_copy, a.scrub)
    else:
        analyze()


if __name__ == "__main__":
    main()
