#!/usr/bin/env python3
"""Figures of the replication package, grouped by what the pilot is meant to check.

Descriptive only: no significance tests and no p-values. Runs no model; reads data/ and results/ only. Every
figure is written as vector PDF and 300-dpi PNG, next to the CSV of the values it plots, to
results/analysis/figures/. docs/FIGURES.md lists every figure of the package (also those written by
analyze_results.py, exploratory_analysis.py and sensitivity_analysis.py) with its caption and data file.

  A  Instructions   A1 readability of A and B; A2 word and token counts; A3 linguistic characteristics
  B  Measurement    B1 reference workload at session start and end; B2 call duration within reference blocks;
                    B3 measurement diagnostics (zero GPU readings, retries, calls without periodic samples)
  C  Energy         C1 paired B/A energy ratios; C2 output-token differences vs energy differences
  D  Effectiveness  D1 effectiveness by wording; D2 output validity; D3 generation-limit truncation;
                    D4 change in effectiveness vs change in energy (paired item bootstrap on both axes);
                    D5 PROMISE macro-F1 under strict and relaxed output parsing

Usage:  python pilot_figures.py   (after analyze_results.py, exploratory_analysis.py and sensitivity_analysis.py)
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats

import analyze_results as A

OUTF = A.OUT / "figures"
DOC = A.ROOT / "docs" / "FIGURES.md"
SHORT = {"qwen": "Qwen3.5-9B", "llama": "Llama-3.1-8B", "ministral": "Ministral-3-8B", "granite": "Granite-4.2-8B"}
METRIC = {"promise": "macro-F1", "bigcodebench": "pass@1", "bugsinpy": "plausible rate"}
VALIDITY = {"valid": "#0aac23", "recoverable": "#fbb315", "invalid": "#dc3c3d"}     # status colours, always labelled
PAIRS = ("P1", "P2")


def rows_ds_pair() -> list[tuple[str, str]]:
    return [(ds, p) for ds in A.DATASETS for p in PAIRS]


def save(fig, name: str, data: pd.DataFrame) -> str:
    import matplotlib.pyplot as plt
    fig.savefig(OUTF / f"{name}.pdf")
    fig.savefig(OUTF / f"{name}.png", dpi=300)
    plt.close(fig)
    data.to_csv(OUTF / f"{name}.csv", index=False)
    return name


def form_legend(fig, extra=(), y=-.02) -> None:
    from matplotlib.lines import Line2D
    h = [Line2D([], [], c=A.FORM_COLOR["A"], marker="o", mfc="white", mew=1.2, ls="", ms=5, label="wording A"),
         Line2D([], [], c=A.FORM_COLOR["B"], marker="o", ls="", ms=5, label="wording B")]
    fig.legend(handles=h + list(extra), loc="lower center", ncol=2 + len(extra), bbox_to_anchor=(.5, y))


# ----------------------------------------------------------------------------------------------- A instructions
def instructions() -> pd.DataFrame:
    t = pd.read_csv(A.OUT / "table1_instructions.csv")
    w = t.pivot_table(index=["dataset", "pair"], columns="formulation",
                      values=["FRE", "words", "zipf", "dep_distance", "MIS", "tokens_qwen", "tokens_llama",
                              "tokens_ministral", "tokens_granite"])
    return w.reindex(pd.MultiIndex.from_tuples(rows_ds_pair()))


def a1(plt) -> str:
    w = instructions()
    data = pd.DataFrame({"dataset": [d for d, _ in w.index], "pair": [p for _, p in w.index],
                         "FRE_A": w[("FRE", "A")].to_numpy(), "FRE_B": w[("FRE", "B")].to_numpy()})
    data["delta_FRE"] = data["FRE_B"] - data["FRE_A"]
    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    for i, r in data.iterrows():
        ax.plot([r.FRE_A, r.FRE_B], [i, i], c=A.RULE, lw=2.4, solid_capstyle="round", zorder=1)
        ax.plot(r.FRE_A, i, "o", c=A.FORM_COLOR["A"], mfc="white", mew=1.2, ms=5.5, zorder=2)
        ax.plot(r.FRE_B, i, "o", c=A.FORM_COLOR["B"], ms=5.5, zorder=3)
        ax.text(max(r.FRE_A, r.FRE_B) + 4, i, f"{r.delta_FRE:+.0f}", va="center", fontsize=7, color=A.MUTED)
    ax.set_yticks(range(len(data)), [f"{A.DS_LABEL[d]} {p}" for d, p in zip(data.dataset, data.pair)])
    ax.set_ylim(len(data) - .5, -.5)
    ax.set_xlim(data[["FRE_A", "FRE_B"]].min().min() - 8, data[["FRE_A", "FRE_B"]].max().max() + 18)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.grid(True, axis="x")
    ax.set_xlabel("Flesch Reading Ease (higher = easier to read)")
    form_legend(fig, y=-.08)
    fig.tight_layout(rect=(0, .06, 1, 1))
    return save(fig, "a1_fre_dumbbell", data)


def a2(plt) -> str:
    w = instructions()
    measures = [("words", "words")] + [(f"tokens_{m}", f"tokens, {SHORT[m]}") for m in A.MODELS]
    rows = []
    fig, axes = plt.subplots(1, len(measures), figsize=(7.16, 2.4), sharey=True)
    for ax, (col, title) in zip(axes, measures):
        for i, (ds, p) in enumerate(w.index):
            for f, off in (("A", -.19), ("B", .19)):
                v = w.loc[(ds, p), (col, f)]
                rows.append({"dataset": ds, "pair": p, "formulation": f, "measure": col, "value": v})
                ax.barh(i + off, v, height=.36, color=A.FORM_COLOR[f], lw=0)
                ax.text(v + .6, i + off, f"{v:.0f}", va="center", fontsize=5.5, color=A.INK)
        ax.set_title(title, fontsize=7)
        ax.set_xlim(0, w[col].max().max() * 1.25)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    axes[0].set_yticks(range(len(w)), [f"{A.DS_LABEL[d]} {p}" for d, p in w.index])
    axes[0].set_ylim(len(w) - .5, -.6)
    axes[2].set_xlabel("count per instruction")
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=A.FORM_COLOR[f], label=f"wording {f}") for f in ("A", "B")],
               loc="lower center", ncol=2, bbox_to_anchor=(.5, -.04))
    fig.tight_layout(rect=(0, .06, 1, 1))
    return save(fig, "a2_word_and_token_counts", pd.DataFrame(rows))


def a3(plt) -> str:
    from matplotlib.colors import LinearSegmentedColormap
    w = instructions()
    cols = [("ΔFRE\n(points)", w[("FRE", "B")] - w[("FRE", "A")], "{:+.0f}", True),
            ("Δ words\n(count)", w[("words", "B")] - w[("words", "A")], "{:+.0f}", True),
            ("Δ lexical frequency\n(Zipf)", w[("zipf", "B")] - w[("zipf", "A")], "{:+.2f}", True),
            ("Δ dependency\ndistance", w[("dep_distance", "B")] - w[("dep_distance", "A")], "{:+.2f}", True),
            ("MIS\n(A vs B, 0–1)", w[("MIS", "A")], "{:.2f}", False)]
    div = LinearSegmentedColormap.from_list("div", ["#257de0", "#efefef", "#ec4647"])
    seq = LinearSegmentedColormap.from_list("seq", ["#f6f4fe", "#9887ef"])
    fig, ax = plt.subplots(figsize=(5.2, 2.5))
    for j, (label, v, fmt, diverging) in enumerate(cols):
        v = v.to_numpy(float)
        m = np.abs(v).max() or 1.0
        for i, x in enumerate(v):
            colour = div(.5 + .4 * x / m) if diverging else seq(x)        # .4: text stays readable on every cell
            ax.add_patch(plt.Rectangle((j - .48, i - .46), .96, .92, color=colour, lw=0))
            ax.text(j, i, fmt.format(x), ha="center", va="center", fontsize=7)
    ax.set_xlim(-.5, len(cols) - .5)
    ax.set_ylim(len(w) - .5, -.5)
    ax.set_xticks(range(len(cols)), [c[0] for c in cols], fontsize=6.5)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(w)), [f"{A.DS_LABEL[d]} {p}" for d, p in w.index])
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.text(.5, -.05, "Δ = B − A; own scale per column (blue < 0 < red, relative to the column's largest |Δ|);\n"
            "MIS shaded in violet from 0 to 1.", transform=ax.transAxes, ha="center", va="top", fontsize=6,
            color=A.MUTED)
    fig.tight_layout()
    data = pd.DataFrame({"dataset": [d for d, _ in w.index], "pair": [p for _, p in w.index]})
    for (label, v, _, _), key in zip(cols, ("delta_FRE", "delta_words", "delta_zipf", "delta_dep_distance", "MIS")):
        data[key] = v.to_numpy(float)
    return save(fig, "a3_linguistic_characteristics", data)


# ----------------------------------------------------------------------------------------------- B measurement
def reference_calls() -> pd.DataFrame:
    r = pd.DataFrame(A.read_jsonl(A.RAW / "reference_individual.jsonl"))
    r = r[(r["status"] == "ok") & r[A.ENERGY].apply(A.valid_energy)]
    return r[["model_key", "session_id", "boundary", "dataset", "call_index", "attempt", A.ENERGY, "latency_s"]]


def b1(plt) -> str:
    r = reference_calls()
    rng = np.random.default_rng(A.SEED)
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.5))
    for ax, ds in zip(axes, ("promise", "bigcodebench")):
        s = r[r["dataset"] == ds]
        for i, m in enumerate(A.MODELS):
            med = {}
            for b, off, mfc in (("start", -.17, "white"), ("end", .17, A.INK)):
                v = s[(s["model_key"] == m) & (s["boundary"] == b)][A.ENERGY].to_numpy()
                if not len(v):
                    continue
                ax.plot(i + off + rng.uniform(-.06, .06, len(v)), v, "o", c=A.INK, mfc=mfc, ms=3.2, mew=.8, alpha=.8)
                med[b] = np.median(v)
                ax.plot([i + off - .12, i + off + .12], [med[b]] * 2, c=A.INK, lw=1.6)
            if len(med) == 2:
                ax.annotate(f"{100 * (med['end'] / med['start'] - 1):+.1f}%", (i, 1.0), xycoords=("data", "axes fraction"),
                            ha="center", va="bottom", fontsize=6.5, color=A.MUTED)
        ax.set_xticks(range(len(A.MODELS)), [SHORT[m] for m in A.MODELS], fontsize=6.5)
        ax.set_title(f"{A.DS_LABEL[ds]} reference calls", pad=12)
        ax.grid(True, axis="y")
    axes[0].set_ylabel("energy per call (J)")
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], c=A.INK, marker="o", mfc="white", ls="", ms=4, label="session start"),
                        Line2D([], [], c=A.INK, marker="o", ls="", ms=4, label="session end"),
                        Line2D([], [], c=A.INK, lw=1.6, label="median")],
               loc="lower center", ncol=3, bbox_to_anchor=(.5, -.03))
    fig.tight_layout(rect=(0, .07, 1, 1))
    return save(fig, "b1_reference_start_vs_end", r.rename(columns={A.ENERGY: "energy_j"}))


def b2(plt) -> str:
    rows = []
    for blk in A.read_jsonl(A.RAW / "reference_blocks.jsonl"):
        if blk.get("status") != "ok":
            continue
        for c in blk["calls"]:
            rows.append({"model_key": blk["model_key"], "session_id": blk["session_id"], "boundary": blk["boundary"],
                         "attempt": blk["attempt"], "position": c["j"], "latency_s": c["latency_s"],
                         "output_tokens": c["output_tokens"]})
    d = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for (m, b, sess, att), g in d.groupby(["model_key", "boundary", "session_id", "attempt"]):
        g = g.sort_values("position")
        ax.plot(g["position"], g["latency_s"], c=A.MODEL_COLOR[m], marker=A.MODEL_MARKER[m], ms=3.5, lw=1.2,
                ls="-" if b == "start" else "--", mec="white", mew=.4)
    ax.set_yscale("log")
    A.log_ticks(ax, "y", (1, 2, 5))
    ax.set_xticks(range(1, 6))
    ax.grid(True, axis="y")
    ax.set_xlabel("position of the call in the block of five identical calls")
    ax.set_ylabel("duration of the call (s, log scale)")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], c=A.MODEL_COLOR[m], marker=A.MODEL_MARKER[m], ms=3.5, lw=1.2, label=SHORT[m]) for m in A.MODELS]
    h += [Line2D([], [], c=A.MUTED, lw=1.2, label="session start"),
          Line2D([], [], c=A.MUTED, lw=1.2, ls="--", label="session end")]
    fig.legend(handles=h, loc="lower center", ncol=3, bbox_to_anchor=(.5, -.06), fontsize=6.5)
    fig.tight_layout(rect=(0, .14, 1, 1))
    return save(fig, "b2_reference_block_durations", d)


def measurement_diagnostics() -> pd.DataFrame:
    """Per task and model, from every attempt in results/raw/main_calls.jsonl: retries, zero GPU readings,
    calls without a periodic CodeCarbon sample, and calls left without a valid energy measurement."""
    r = pd.DataFrame(A.read_jsonl(A.RAW / "main_calls.jsonl"))
    r["nvml_j"] = r["nvml_energy_j"].map(lambda v: (v or [None])[0])
    fin = r.sort_values("attempt").groupby("call_id").tail(1)       # the attempt the analysis uses
    rows = []
    for (ds, m), g in r.groupby(["dataset", "model_key"]):
        f = fin[(fin["dataset"] == ds) & (fin["model_key"] == m)]
        ok = f[(f["status"] == "ok") & f[A.ENERGY].apply(A.valid_energy)]
        rows.append({
            "dataset": ds, "model_key": m, "attempts": len(g), "final_calls": len(f),
            "failed_attempts": int((g["status"] != "ok").sum()),
            "retried_calls": int(g[g["attempt"] > 1]["call_id"].nunique()),
            "zero_gpu_attempts": int((g["gpu_energy_j"] == 0).sum()),
            "zero_nvml_attempts": int((g["nvml_j"] == 0).sum()),
            "final_calls_without_periodic_sample": int((f["cc_monitor_ticks"] == 0).sum()),
            "calls_without_valid_energy": len(f) - len(ok),
            "median_window_s": float(f["measurement_window_s"].median())})
    d = pd.DataFrame(rows)
    d["dataset"] = pd.Categorical(d["dataset"], A.DATASETS, ordered=True)
    d["model_key"] = pd.Categorical(d["model_key"], A.MODELS, ordered=True)
    return d.sort_values(["dataset", "model_key"]).reset_index(drop=True)


def b3(plt) -> str:
    d = measurement_diagnostics()
    fig, ax = plt.subplots(figsize=(7.16, 3.3))
    labels = []
    for i, r in enumerate(d.itertuples()):
        share = 100 * r.final_calls_without_periodic_sample / r.final_calls
        ax.barh(i, 100, height=.62, color="#d9d9d9", lw=0)
        ax.barh(i, share, height=.62, color="#257de0", lw=0)
        ax.text(101.5, i, f"{r.final_calls_without_periodic_sample}/{r.final_calls}", va="center", fontsize=6.5)
        for x, v in ((128, r.zero_gpu_attempts), (146, r.retried_calls), (164, r.calls_without_valid_energy)):
            ax.text(x, i, f"{v}", va="center", ha="center", fontsize=6.5, color=A.INK if v else A.MUTED)
        labels.append(f"{A.DS_LABEL[r.dataset]} · {SHORT[r.model_key]}  ({r.median_window_s:.1f} s)")
    for x, h in ((101.5, "no periodic\nsample"), (128, "zero GPU\nreadings"), (146, "retried\ncalls"),
                 (164, "no valid\nenergy")):
        ax.text(x, -1.0, h, ha="left" if x == 101.5 else "center", va="bottom", fontsize=6.5, color=A.MUTED)
    for y in (3.5, 7.5):
        ax.axhline(y, c=A.RULE, lw=.6)
    ax.set_yticks(range(len(d)), labels, fontsize=6.5)
    ax.set_ylim(len(d) - .5, -1.1)
    ax.set_xlim(0, 172)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("final calls with no periodic CodeCarbon sample (%; 240 calls per task and model)")
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color="#257de0", label="no periodic sample during the call (energy from the reading "
                                                      "taken when the measurement stops)"),
                        Patch(color="#d9d9d9", label="at least one periodic sample")],
               loc="lower center", ncol=2, bbox_to_anchor=(.5, -.02), fontsize=6.5)
    fig.tight_layout(rect=(0, .06, 1, 1))
    return save(fig, "b3_measurement_diagnostics", d)


# ----------------------------------------------------------------------------------------------- C energy
def items_ab() -> pd.DataFrame:
    it = pd.read_csv(A.OUT / "item_contrasts.csv")
    return it[it["complete"].astype(bool)].copy()


def c1(plt) -> str:
    t = pd.read_csv(A.OUT / "table4_contrasts.csv")
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.5), sharex=True, sharey=True)
    for ax, ds in zip(axes, A.DATASETS):
        for i, m in enumerate(A.MODELS):
            for pair, off in (("P1", -.16), ("P2", .16)):
                r = t[(t["dataset"] == ds) & (t["model_key"] == m) & (t["pair"] == pair)].iloc[0]
                c, mk = A.PAIR_STYLE[pair]
                ax.plot([r.ratio_ci_low, r.ratio_ci_high], [i + off] * 2, c=c, lw=1.2, solid_capstyle="round")
                ax.plot(r.ratio_exp_mean_d, i + off, mk, c=c, ms=4.5, mec="white", mew=.6)
        A.ratio_axis(ax, [.5, 1, 2], percent=True)
        ax.set_title(A.DS_LABEL[ds])
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    axes[0].set_yticks(range(len(A.MODELS)), [A.MODEL_LABEL[m] for m in A.MODELS])
    axes[0].set_ylim(len(A.MODELS) - .5, -.5)
    axes[1].set_xlabel("energy of wording B relative to A (ratio of geometric means, log scale; 95% item bootstrap)")
    A.pair_legend(fig)
    fig.tight_layout(rect=(0, .07, 1, 1))
    cols = ["dataset", "model_key", "pair", "n_complete", "mean_d", "ratio_exp_mean_d", "ratio_ci_low", "ratio_ci_high"]
    return save(fig, "c1_paired_energy_ratios", t[cols])


def c2(plt) -> str:
    it = items_ab()
    fig, axes = plt.subplots(3, 4, figsize=(7.16, 5.2), sharex="row", sharey="row")
    rho = {}
    for r, ds in enumerate(A.DATASETS):
        for c, m in enumerate(A.MODELS):
            ax, s = axes[r, c], it[(it["dataset"] == ds) & (it["model_key"] == m)]
            for pair, (col, mk) in A.PAIR_STYLE.items():
                q = s[s["pair"] == pair]
                ax.scatter(q["delta_output"], np.exp(q["d"]), s=9, c=col, marker=mk, alpha=.6, lw=0, zorder=2)
            rho[(ds, m)] = (stats.spearmanr(s["delta_output"], s["d"]).statistic if s["delta_output"].nunique() > 1
                            else float("nan"))
            ax.set_xscale("symlog", linthresh=10)
            lim = 1000 if it[it["dataset"] == ds]["delta_output"].abs().max() > 150 else 100
            ax.set_xticks([-lim, -10, 0, 10, lim], [f"{-lim:,}".replace("-", "−"), "−10", "0", "10", f"{lim:,}"])
            ax.xaxis.set_minor_locator(__import__("matplotlib").ticker.NullLocator())
            A.ratio_axis(ax, [1 / 16, 1 / 4, 1, 4, 16], percent=False, axis="y")
            ax.axvline(0, c=A.MUTED, lw=.6, zorder=0)
            rt = (f"Spearman ρ = {rho[(ds, m)]:.2f}" if math.isfinite(rho[(ds, m)])
                  else "ρ undefined (no length change)")
            ax.set_title((f"{SHORT[m]}\n" if r == 0 else "") + rt, fontsize=6.5)
            if c == 0:
                ax.set_ylabel(f"{A.DS_LABEL[ds]}\nenergy B / A")
            if r == 2:
                ax.set_xlabel("output tokens, B − A")
    A.pair_legend(fig)
    fig.tight_layout(rect=(0, .04, 1, 1))
    data = it[["dataset", "model_key", "pair", "item_id", "delta_input", "delta_output", "d"]].copy()
    data["energy_ratio"] = np.exp(data["d"])
    data["spearman_rho_panel"] = [rho[(d, m)] for d, m in zip(data["dataset"], data["model_key"])]
    return save(fig, "c2_token_vs_energy_differences", data)



# ----------------------------------------------------------------------------------------------- D effectiveness
def outcomes() -> pd.DataFrame:
    o = pd.read_csv(A.EVAL / "outcomes.csv", dtype=str, keep_default_na=False)
    o["category"] = np.where(o["eval_status"] == "invalid_output", "invalid",
                             np.where(o["valid_output"] == "1", "valid", "recoverable"))
    return o


def d1(plt) -> str:
    t2 = pd.read_csv(A.OUT / "table2_conditions.csv")
    reps = pd.read_csv(A.OUT / "effectiveness_by_repetition.csv")
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.8), sharey=True)
    rows = [(m, p) for m in A.MODELS for p in PAIRS]
    for ax, ds in zip(axes, A.DATASETS):
        for i, (m, p) in enumerate(rows):
            for f, off in (("A", -.19), ("B", .19)):
                v = t2[(t2.dataset == ds) & (t2.model_key == m) & (t2.pair == p) & (t2.formulation == f)]["effectiveness"]
                ax.barh(i + off, v.iloc[0], height=.36, color=A.FORM_COLOR[f], lw=0)
                rv = reps[(reps.dataset == ds) & (reps.model_key == m) & (reps.pair == p) & (reps.formulation == f)]
                ax.plot(rv["value"], [i + off] * len(rv), "|", c=A.INK, ms=6, mew=1)
        ax.set_title(f"{A.DS_LABEL[ds]} ({METRIC[ds]})")
        ax.set_xlim(0, 1)
        ax.grid(True, axis="x")
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    axes[0].set_yticks(range(len(rows)), [f"{SHORT[m]} {p}" for m, p in rows])
    axes[0].set_ylim(len(rows) - .5, -.6)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=A.FORM_COLOR[f], label=f"wording {f} (mean of 2 repetitions)") for f in ("A", "B")]
               + [Line2D([], [], c=A.INK, marker="|", ls="", ms=6, label="single repetition")],
               loc="lower center", ncol=3, bbox_to_anchor=(.5, -.03))
    fig.tight_layout(rect=(0, .07, 1, 1))
    data = t2[["dataset", "model_key", "pair", "formulation", "metric", "effectiveness"]]
    return save(fig, "d1_effectiveness_by_wording", data)


def d2(plt) -> str:
    o = outcomes()
    cats = list(VALIDITY)
    share = (o.groupby(["dataset", "model_key", "formulation"])["category"].value_counts(normalize=True)
             .unstack(fill_value=0).reindex(columns=cats, fill_value=0))
    count = (o.groupby(["dataset", "model_key", "formulation"])["category"].value_counts()
             .unstack(fill_value=0).reindex(columns=cats, fill_value=0))
    rows = [(m, f) for m in A.MODELS for f in ("A", "B")]
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.8), sharey=True)
    for ax, ds in zip(axes, A.DATASETS):
        for i, (m, f) in enumerate(rows):
            left = 0.0
            for c in cats:
                v = 100 * share.loc[(ds, m, f), c]
                if v:
                    ax.barh(i, v, left=left, height=.72, color=VALIDITY[c], lw=0)
                left += v
            bad = 100 - 100 * share.loc[(ds, m, f), "valid"]
            if bad:
                ax.text(101, i, f"{bad:.0f}%", va="center", fontsize=6, color=A.INK)
        ax.set_xlim(0, 112)
        ax.set_xticks([0, 50, 100])
        ax.set_title(A.DS_LABEL[ds])
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    axes[0].set_yticks(range(len(rows)), [f"{SHORT[m]} {f}" for m, f in rows])
    axes[0].set_ylim(len(rows) - .5, -.5)
    n = int(count.sum(axis=1).iloc[0])
    axes[1].set_xlabel(f"share of the {n} calls per model and wording (30 items × 2 pairs × 2 repetitions; %); "
                       "number: share not valid under the strict rule")
    from matplotlib.patches import Patch
    lab = {"valid": "valid (strict)", "recoverable": "label with extra text (valid only under the relaxed rule)",
           "invalid": "invalid (not scorable)"}
    fig.legend(handles=[Patch(color=VALIDITY[c], label=lab[c]) for c in cats], loc="lower center", ncol=3,
               bbox_to_anchor=(.5, -.03), fontsize=6.5)
    fig.tight_layout(rect=(0, .07, 1, 1))
    data = count.add_prefix("n_").join(share.add_prefix("share_")).reset_index()
    return save(fig, "d2_output_validity", data)


def d3(plt) -> str:
    df = A.load_main()
    df = df[df["status"] == "ok"]
    g = (df.assign(truncated=df["truncated"].fillna(False).astype(bool))
         .groupby(["dataset", "model_key", "formulation"])["truncated"].agg(["sum", "count"]).reset_index())
    g["pct"] = 100 * g["sum"] / g["count"]
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.3), sharey=True)
    for ax, ds in zip(axes, A.DATASETS):
        for i, m in enumerate(A.MODELS):
            for f, off in (("A", -.19), ("B", .19)):
                r = g[(g.dataset == ds) & (g.model_key == m) & (g.formulation == f)].iloc[0]
                ax.bar(i + off, r.pct, width=.36, color=A.FORM_COLOR[f], lw=0)
                ax.text(i + off, r.pct + .4, f"{int(r['sum'])}", ha="center", va="bottom", fontsize=6)
        ax.set_xticks(range(len(A.MODELS)), [SHORT[m] for m in A.MODELS], fontsize=6.5, rotation=20, ha="right")
        ax.set_title(A.DS_LABEL[ds])
        ax.grid(True, axis="y")
    axes[0].set_ylabel("calls stopped at the output limit (%)")
    axes[0].set_ylim(0, max(5, g["pct"].max() * 1.3))
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=A.FORM_COLOR[f], label=f"wording {f}") for f in ("A", "B")],
               loc="lower center", ncol=2, bbox_to_anchor=(.5, -.05))
    fig.tight_layout(rect=(0, .07, 1, 1))
    return save(fig, "d3_generation_limit_truncation", g.rename(columns={"sum": "n_truncated", "count": "n_calls"}))


def effect_diff(o: pd.DataFrame, ds: str) -> float:
    """Effectiveness B minus A as in analyze_results.effectiveness(): per repetition, then the mean."""
    out = {}
    for f in ("A", "B"):
        vals = []
        for _, g in o[o["formulation"] == f].groupby("repetition"):
            vals.append(A.macro_f1(g["prediction"].tolist(), g["gold"].tolist()) if ds == "promise"
                        else g["correct"].astype(int).mean())
        out[f] = float(np.mean(vals))
    return out["B"] - out["A"]


def tradeoff_table() -> pd.DataFrame:
    """Energy ratio and effectiveness change per dataset, model and pair, with percentile intervals from one paired
    item bootstrap: each resample draws items (within PROMISE class strata) and uses them for both quantities."""
    it, o = items_ab(), outcomes()
    o = o[o["eval_status"].isin(["evaluated", "invalid_output"])]
    rng = np.random.default_rng(A.SEED)
    rows = []
    for (ds, m, p), s in it.groupby(["dataset", "model_key", "pair"], sort=False):
        oo = o[(o["dataset"] == ds) & (o["model_key"] == m) & (o["pair"] == p)]
        by_item = {i: g for i, g in oo.groupby("item_id")}
        d = s.set_index("item_id")["d"]
        strata = [g["item_id"].to_numpy() for _, g in s.groupby("stratum")]
        ratios, diffs = [], []
        for _ in range(A.N_BOOT):
            take = np.concatenate([rng.choice(x, len(x), replace=True) for x in strata])
            ratios.append(math.exp(d.loc[take].mean()))
            diffs.append(effect_diff(pd.concat([by_item[i] for i in take]), ds))
        rows.append({"dataset": ds, "model_key": m, "pair": p, "metric": METRIC[ds],
                     "energy_ratio": math.exp(d.mean()), "energy_ratio_ci_low": np.percentile(ratios, 2.5),
                     "energy_ratio_ci_high": np.percentile(ratios, 97.5), "effectiveness_diff": effect_diff(oo, ds),
                     "effectiveness_diff_ci_low": np.percentile(diffs, 2.5),
                     "effectiveness_diff_ci_high": np.percentile(diffs, 97.5), "bootstrap_resamples": A.N_BOOT})
    return pd.DataFrame(rows)


def d4(plt) -> str:
    t = tradeoff_table()
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.9), sharey=True)
    for ax, ds in zip(axes, A.DATASETS):
        s = t[t["dataset"] == ds]
        for r in s.itertuples():
            col = A.PAIR_STYLE[r.pair][0]
            ax.plot([r.effectiveness_diff_ci_low, r.effectiveness_diff_ci_high], [r.energy_ratio] * 2, c=col, lw=.8,
                    alpha=.6)
            ax.plot([r.effectiveness_diff] * 2, [r.energy_ratio_ci_low, r.energy_ratio_ci_high], c=col, lw=.8, alpha=.6)
            ax.plot(r.effectiveness_diff, r.energy_ratio, A.MODEL_MARKER[r.model_key], c=col, ms=5, mec="white", mew=.6)
        A.ratio_axis(ax, [.5, 1, 2], percent=True, axis="y")
        ax.axvline(0, c=A.MUTED, lw=.6, zorder=0)
        lim = max(.12, s[["effectiveness_diff_ci_low", "effectiveness_diff_ci_high"]].abs().max().max() * 1.1)
        ax.set_xlim(-lim, lim)
        for x, y, txt, ha, va in ((.03, .97, "B worse,\nmore energy", "left", "top"),
                                  (.97, .97, "B better,\nmore energy", "right", "top"),
                                  (.03, .03, "B worse,\nless energy", "left", "bottom"),
                                  (.97, .03, "B better,\nless energy", "right", "bottom")):
            ax.text(x, y, txt, transform=ax.transAxes, ha=ha, va=va, fontsize=6, color=A.MUTED)
        ax.set_title(A.DS_LABEL[ds])
        ax.set_xlabel(f"{METRIC[ds]}, B − A")
    axes[0].set_ylabel("energy of B relative to A (log scale)")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], c=A.MUTED, marker=A.MODEL_MARKER[k], ls="", ms=5, label=SHORT[k]) for k in A.MODELS]
    h += [Line2D([], [], c=c, lw=2, label=f"pair {p}") for p, (c, _) in A.PAIR_STYLE.items()]
    fig.legend(handles=h, loc="lower center", ncol=6, bbox_to_anchor=(.5, -.03), fontsize=6.5)
    fig.tight_layout(rect=(0, .07, 1, 1))
    return save(fig, "d4_effectiveness_vs_energy_change", t)


# ----------------------------------------------------------------------------------------------- catalogue
def promise_f1_by_rule() -> pd.DataFrame:
    """PROMISE macro-F1 per model, pair, wording and repetition under the strict rule (only an answer that is
    exactly F or NF counts) and the relaxed rule used by the analysis (deviation D7: a label stated on the first or
    last line next to extra text is scored). Both come from the archived scoring in outcomes.csv."""
    o = outcomes()
    o = o[(o["dataset"] == "promise") & o["eval_status"].isin(["evaluated", "invalid_output"])]
    rows = []
    for (m, p, f, rep), g in o.groupby(["model_key", "pair", "formulation", "repetition"]):
        strict = np.where(g["valid_output"] == "1", g["prediction"], "INVALID").tolist()
        rows.append({"model_key": m, "pair": p, "formulation": f, "repetition": int(rep), "n_calls": len(g),
                     "n_strict_valid": int((g["valid_output"] == "1").sum()),
                     "n_label_with_extra_text": int((g["label_with_extra_text"] == "1").sum()),
                     "macro_f1_strict": A.macro_f1(strict, g["gold"].tolist()),
                     "macro_f1_relaxed": A.macro_f1(g["prediction"].tolist(), g["gold"].tolist())})
    return pd.DataFrame(rows)


def d5(plt) -> str:
    t = promise_f1_by_rule()
    mean = t.groupby(["model_key", "pair", "formulation"], as_index=False)[["macro_f1_strict", "macro_f1_relaxed"]].mean()
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.7), sharey=True)
    rows = [(m, f) for m in A.MODELS for f in ("A", "B")]
    for ax, p in zip(axes, PAIRS):
        for i, (m, f) in enumerate(rows):
            r = mean[(mean.model_key == m) & (mean.pair == p) & (mean.formulation == f)].iloc[0]
            ax.plot([r.macro_f1_strict, r.macro_f1_relaxed], [i, i], c=A.RULE, lw=2, zorder=1)
            ax.plot(r.macro_f1_strict, i, "s", mfc="white", mec=A.INK, ms=4.5, mew=1, zorder=3)
            ax.plot(r.macro_f1_relaxed, i, "o", c=A.INK, ms=4.5, zorder=2)
        ax.set_xlim(0, 1)
        ax.set_title(f"PROMISE pair {p}")
        ax.grid(True, axis="x")
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.set_xlabel("macro-F1 (per repetition, then averaged)")
    axes[0].set_yticks(range(len(rows)), [f"{SHORT[m]} {f}" for m, f in rows])
    axes[0].set_ylim(len(rows) - .5, -.5)
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], marker="s", mfc="white", mec=A.INK, ls="", ms=4.5,
                               label="strict: only an answer that is exactly F or NF counts"),
                        Line2D([], [], marker="o", c=A.INK, ls="", ms=4.5,
                               label="relaxed (used in the analysis, D7): a label stated on the first or last line "
                                     "also counts")],
               loc="lower center", ncol=1, bbox_to_anchor=(.5, -.04), fontsize=6.5)
    fig.tight_layout(rect=(0, .12, 1, 1))
    return save(fig, "d5_promise_f1_strict_vs_relaxed", t)


AN, FG, EX, SE, SU = "results/analysis","results/analysis/figures", "results/analysis/exploratory", \
    "results/analysis/sensitivity", "results/analysis/supplementary"
REGISTERED = "Registered protocol analysis (protocol §8)."
DESCRIPTIVE = "Descriptive, added after the run; no significance test."
EXPLORATORY = "Exploratory, added after the run; not part of the registered protocol."
SENSITIVITY = ("Sensitivity analysis, added after the run and not registered. Its values depend on the assumed "
               "variances and dependence structure (docs/SENSITIVITY.md).")
CATALOGUE = [
    ("A. Instruction construction", [
        ("A1", f"{FG}/a1_fre_dumbbell", f"{FG}/a1_fre_dumbbell.csv", DESCRIPTIVE,
         "Readability of the two wordings. One row per instruction pair (task and pair); the open and filled markers "
         "are the Flesch Reading Ease of wording A and B, and the number is B minus A. Unit: one instruction text."),
        ("A2", f"{FG}/a2_word_and_token_counts", f"{FG}/a2_word_and_token_counts.csv", DESCRIPTIVE,
         "Length of each instruction in words and in tokens of each model's tokenizer, for wording A and B. "
         "Unit: one instruction text, counted without the task input and the chat template."),
        ("A3", f"{FG}/a3_linguistic_characteristics", f"{FG}/a3_linguistic_characteristics.csv", DESCRIPTIVE,
         "Linguistic differences between B and A for each instruction pair: Flesch Reading Ease, word count, mean "
         "Zipf word frequency, mean dependency distance, and the automatic meaning-preservation score MIS of the "
         "pair. MIS is an automatic score and does not establish semantic equivalence; the blinded two-evaluator "
         "validation was not performed (docs/DEVIATIONS.md, D8). Each column has its own colour scale. Unit: one "
         "instruction pair."),
    ]),
    ("B. Stability of the energy measurement", [
        ("Figure 1", f"{AN}/figure1_cv_vs_duration", f"{AN}/cv_conditions.csv", REGISTERED,
         "Coefficient of variation of energy over the two repetitions of each condition (task, model, pair, "
         "wording, item) against the mean duration of the call (log scale); circles are the reference calls "
         "(`table3_reference.csv`). The dashed line marks the 1-s CodeCarbon sampling interval. Unit: one condition "
         "of one item (n = 2 calls)."),
        ("B1", f"{FG}/b1_reference_start_vs_end", f"{FG}/b1_reference_start_vs_end.csv", DESCRIPTIVE,
         "Energy of the fixed reference calls run at the start and at the end of each model's session, as single "
         "calls (points) and medians (bars); the percentage above each model is the change of the median from start "
         "to end. Unit: one reference call."),
        ("B2", f"{FG}/b2_reference_block_durations", f"{FG}/b2_reference_block_durations.csv", DESCRIPTIVE,
         "Duration of each of the five identical PROMISE calls of a reference block, by position in the block, for "
         "each model and session boundary. Durations are timed per request by the client; the energy of a block is "
         "measured for the block as a whole. Later calls are faster, but the data do not identify why: a block "
         "differs from individual calls in reloads, warm-up and possible prompt-cache reuse, and these contributions "
         "cannot be separated with the existing data. Unit: one call within a block."),
        ("B3", f"{FG}/b3_measurement_diagnostics", f"{FG}/b3_measurement_diagnostics.csv", DESCRIPTIVE,
         "Energy-measurement diagnostics per task and model, from every attempt in `results/raw/main_calls.jsonl`. "
         "Bars: share of the 240 final calls during which CodeCarbon took no periodic sample (1-s interval; the "
         "median measurement window is in brackets). These calls still have an energy measurement, taken when the "
         "measurement stops; a missing periodic sample is not a missing measurement. Columns: attempts with a zero "
         "GPU energy reading (all were rejected and retried), calls that needed a retry, and final calls without a "
         "valid energy measurement. The CSV also counts zero readings of the GPU's own (NVML) counter."),
    ]),
    ("C. Energy, workload and estimability", [
        ("C1", f"{FG}/c1_paired_energy_ratios", f"{FG}/c1_paired_energy_ratios.csv",
         "Descriptive display of the registered Table 4 estimates; no significance test.",
         "Energy of wording B relative to A for the 24 task–model–pair combinations: exp(mean d), the ratio of "
         f"geometric means, with the 95% paired item bootstrap interval ({A.N_BOOT:,} resamples, stratified by "
         "PROMISE class). Unit: one item, energy averaged on the log scale over its two repetitions."),
        ("Figure 2", f"{AN}/figure2_adjusted_vs_unadjusted", f"{AN}/table4_contrasts.csv", REGISTERED,
         "Top: for each combination, whether the contrast adjusted for input- and output-token differences is "
         "identifiable; it is not when B differs from A by the same number of input tokens for every item (Δin = "
         "k). Bottom: unadjusted and adjusted contrasts, with 95% paired item bootstrap intervals, for the "
         "estimable combinations only. The adjusted contrast is a conditional association (the contrast expected "
         "at zero token difference under a linear model), not a causal direct effect of the wording."),
        ("Figure 3", f"{AN}/figure3_contrast_distributions", f"{AN}/item_contrasts.csv", REGISTERED,
         "Energy ratio B/A of every item (dots), with the interquartile range (bar) and median (tick) per "
         "combination. Unit: one item, both repetitions. Log scale."),
        ("C2", f"{FG}/c2_token_vs_energy_differences", f"{FG}/c2_token_vs_energy_differences.csv", DESCRIPTIVE,
         "Paired item-level differences: change in output tokens (B − A, mean of the two repetitions; symmetric "
         "log scale, linear between −10 and 10) against the energy ratio B/A, per task and model. Spearman ρ "
         "describes the association; it does not show that output length causes the energy change. Unit: one "
         "item of one pair."),
        ("E1", f"{EX}/e1_energy_by_condition", f"{EX}/e1_mean_energy_by_condition.csv", EXPLORATORY,
         "Mean energy per call under wording A and B for each model and pair (log scale; equal slopes mean equal "
         "percentage changes). Unit: one call; arithmetic mean over items and repetitions."),
    ]),
    ("D. Effectiveness and output compliance", [
        ("D1", f"{FG}/d1_effectiveness_by_wording", f"{FG}/d1_effectiveness_by_wording.csv", DESCRIPTIVE,
         "Effectiveness under wording A and B per model and pair, on a common 0–1 axis: macro-F1 (PROMISE), pass@1 "
         "(BigCodeBench) and plausible-patch rate (BugsInPy). Bars are the mean of the two repetitions, ticks the "
         "single repetitions. Invalid outputs count as incorrect."),
        ("D2", f"{FG}/d2_output_validity", f"{FG}/d2_output_validity.csv", DESCRIPTIVE,
         "Share of calls whose output is valid under the strict rule, valid only under the relaxed rule (a PROMISE "
         "label stated on the first or last line next to extra text; not applicable to the other tasks), or not "
         "scorable. Unit: one call (120 per model and wording: 30 items, 2 pairs, 2 repetitions)."),
        ("D3", f"{FG}/d3_generation_limit_truncation", f"{FG}/d3_generation_limit_truncation.csv", DESCRIPTIVE,
         "Share of calls that stopped at the output limit (4,096 tokens), per model and wording; the number is "
         "the count of such calls. Unit: one call (120 per model and wording)."),
        ("D4", f"{FG}/d4_effectiveness_vs_energy_change", f"{FG}/d4_effectiveness_vs_energy_change.csv", DESCRIPTIVE,
         "Change in effectiveness (B − A, x-axis) against the energy ratio B/A (y-axis, log scale) for each "
         "combination. Both intervals are 95% percentile intervals from the same paired item bootstrap (each "
         f"resample draws items and uses them for both quantities; {A.N_BOOT:,} resamples)."),
        ("D5", f"{FG}/d5_promise_f1_strict_vs_relaxed", f"{FG}/d5_promise_f1_strict_vs_relaxed.csv", DESCRIPTIVE,
         "PROMISE macro-F1 per model, pair and wording under strict output parsing (only an answer that is exactly "
         "F or NF counts; any other answer is scored as incorrect) and under the relaxed rule used in the analysis "
         "(deviation D7: a label stated on the first or last line next to extra text is scored). Macro-F1 is "
         "computed for each repetition and then averaged; computed from the archived scoring "
         "(`results/evaluation/outcomes.csv`), with no new model call. Where both rules give the same value only "
         "the square is visible; the rules differ only for Llama-3.1-8B, the one model that added text to its "
         "labels."),
    ]),
    ("E. Statistical sensitivity", [
        ("S2", f"{SE}/figure_s2_power_curves", f"{SE}/h1_sensitivity.csv", SENSITIVITY,
         "Power of H1, H2 and H3 at α = .05/3 against the relative energy difference. For H1 the pilot-observed "
         "and pilot-projected SDs are shown next to assumed SDs; H2 and H3 use assumed SDs only (ρ = .5, same "
         "direction). Data also in `joint_sensitivity.csv`."),
        ("S3", f"{SE}/figure_s3_mde_vs_sd", f"{SE}/joint_sensitivity.csv", SENSITIVITY,
         "Minimum detectable effect at 80% power against the item-level SD. Lines: H1, and H2/H3 with ρ = .5 and "
         "effects in the same direction; bands: range over all correlations and effect patterns examined."),
        ("S4", f"{SE}/figure_s4_power_heatmap", f"{SE}/figure_s4_power_heatmap.csv", SENSITIVITY,
         "Power of H2 and H3 at α = .05/3 for an illustrative 10% difference, by item-level SD and correlation "
         "between the contrasts, for three effect patterns. Every correlation matrix used is positive definite."),
        ("S5", f"{SE}/figure_s5_sample_size_vs_mde", f"{SE}/figure_s5_sample_size_vs_mde.csv", SENSITIVITY,
         "Minimum detectable effect of H1 (80% power, α = .05/3) when the number of eligible BugsInPy items (left) "
         "or PROMISE items (right) is reduced, the other datasets fixed at 617/160/160, under the pilot-projected "
         "SD, the pilot-observed SD and three assumed SDs."),
    ]),
    ("Supplementary diagnostics", [
        ("S1", f"{SU}/figure_s1_item_contrasts", f"{SE}/pilot_item_level_contrasts.csv", SENSITIVITY,
         "Normal Q–Q plots of the item-level contrasts averaged over the eight model–pair combinations."),
        ("E6", f"{SU}/e6_item_energy_a_vs_b", f"{AN}/item_contrasts.csv", EXPLORATORY,
         "Energy of every item under wording A and B (geometric mean of the two repetitions, log scales) per "
         "task and model; the grey band is B within ±25% of A."),
    ]),
]


def write_catalogue() -> None:
    lines = ["# Figures", "",
             "Every figure of the replication package, grouped by what the pilot checks. Each entry states whether it "
             "belongs to the registered protocol analysis or was added after the run (descriptive, exploratory or "
             "sensitivity analysis). No figure shows significance markers or p-values. Each figure exists as vector "
             "PDF and 300-dpi PNG; the data file holds the values it plots. Generated by `pilot_figures.py`.", ""]
    for section, figs in CATALOGUE:
        lines += [f"## {section}", ""]
        for fid, stem, csv, status, caption in figs:
            for f in (f"{stem}.pdf", f"{stem}.png", csv):
                if not (A.ROOT / f).exists():
                    raise FileNotFoundError(f"{fid}: {f} is missing; run the scripts listed in the docstring first")
            lines += [f"### {fid}", "", f"![{fid}](../{stem}.png)", "", f"*Status:* {status}", "", caption, "",
                      f"PDF: `{stem}.pdf` · data: `{csv}`", ""]
    DOC.write_text("\n".join(lines))


def main() -> None:
    A.plot_style()
    import matplotlib.pyplot as plt
    OUTF.mkdir(parents=True, exist_ok=True)
    made = [f(plt) for f in (a1, a2, a3, b1, b2, b3, c1, c2, d1, d2, d3, d4, d5)]
    write_catalogue()
    print("\n".join(made))


if __name__ == "__main__":
    main()
