#!/usr/bin/env python3
"""Exploratory descriptive figures of the pilot results.

NOT part of the registered protocol analysis (analyze_results.py). Added after the pilot run on 9 Dec 2026 and
labelled "exploratory" wherever they are reported. The figures organised by the pilot's checks (instructions,
measurement stability, energy, effectiveness) are written by pilot_figures.py.

Outputs:
  E1  mean energy per call under wording A and B, per model and pair     results/analysis/exploratory/
  E6  energy of each item under wording A vs wording B, per task/model   results/analysis/supplementary/

Usage:  python exploratory_analysis.py      (no GPU needed; reads results/raw and results/analysis)
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

import analyze_results as A

OUTX = A.OUT / "exploratory"
OUTS = A.OUT / "supplementary"
CONDS = ["P1-A", "P1-B", "P2-A", "P2-B"]
MODEL_NAME = {"qwen": "Qwen3.5-9B", "llama": "Llama-3.1-8B-Instruct", "ministral": "Ministral-3-8B-Instruct-2512",
              "granite": "Granite-4.2-8B"}
MODEL_COLOR = A.MODEL_COLOR


def load() -> pd.DataFrame:
    df = A.load_main()
    df = df[df["valid_reading"]].copy()
    df["cond"] = df["pair"] + "-" + df["formulation"]
    o = pd.read_csv(A.EVAL / "outcomes.csv", dtype=str, keep_default_na=False)
    o = o[o["eval_status"].isin(["evaluated", "invalid_output"])][["call_id", "correct"]]
    o["correct"] = o["correct"].astype(int)
    return df.merge(o, on="call_id", how="left")


def save(fig, name: str, out=None) -> list[str]:
    out = out or OUTX
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=300)
    return [f"{name}.pdf", f"{name}.png"]


# ----------------------------------------------------------------------------------------------- E1
def e1(df, plt) -> list[str]:
    means = df.groupby(["dataset", "cond", "model_key"])[A.ENERGY].mean().unstack("model_key")[A.MODELS]
    means.reset_index().to_csv(OUTX / "e1_mean_energy_by_condition.csv", index=False)
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.7))
    for ax, ds in zip(axes, A.DATASETS):
        m = means.loc[ds].reindex(CONDS)
        for mk in A.MODELS:
            for k, pair in enumerate(("P1", "P2")):
                v = m.loc[[f"{pair}-A", f"{pair}-B"], mk].to_numpy()
                ax.plot([2 * k, 2 * k + 1], v, c=MODEL_COLOR[mk], marker=A.MODEL_MARKER[mk], ms=4, lw=1.4,
                        mec="white", mew=.5, ls="-" if pair == "P1" else "--")
        ax.set_yscale("log")
        A.log_ticks(ax, "y", (1, 1.5, 2, 3, 5, 7))
        ax.set_xticks(range(4), ["A", "B", "A", "B"])
        ax.set_xlim(-.4, 3.4)
        for k, pair in enumerate(("P1", "P2")):
            ax.text(2 * k + .5, -.13, f"pair {pair}", transform=ax.get_xaxis_transform(), ha="center", va="top",
                    color=A.MUTED)
        ax.grid(True, axis="y")
        ax.set_title(A.DS_LABEL[ds])
    axes[0].set_ylabel("mean energy per call (J, log scale)")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], c=MODEL_COLOR[k], marker=A.MODEL_MARKER[k], ms=4, lw=1.4, label=MODEL_NAME[k]) for k in A.MODELS]
    fig.legend(handles=h, loc="lower center", ncol=4, bbox_to_anchor=(.5, -.03))
    fig.suptitle("E1 (exploratory). Mean energy per call under wording A and B, by model and pair", y=1.0)
    fig.tight_layout(rect=(0, .08, 1, 1))
    out = save(fig, "e1_energy_by_condition")
    plt.close(fig)
    return out


# ----------------------------------------------------------------------------------------------- E6
def items_ab() -> pd.DataFrame:
    it = pd.read_csv(A.OUT / "item_contrasts.csv")
    return it[it["complete"].astype(bool)].copy()


def e6(plt) -> list[str]:
    """Energy of every item under A and B (geometric mean of the two repetitions), one panel per task and model."""
    it = items_ab()
    fig, axes = plt.subplots(3, 4, figsize=(7.16, 5.6))
    for r, ds in enumerate(A.DATASETS):
        for c, mk in enumerate(A.MODELS):
            ax, s = axes[r, c], it[(it["dataset"] == ds) & (it["model_key"] == mk)]
            xa, xb = np.exp(s["mean_log_E_A"]), np.exp(s["mean_log_E_B"])
            lo, hi = min(xa.min(), xb.min()) / 1.3, max(xa.max(), xb.max()) * 1.3
            ax.fill_between([lo, hi], [lo / 1.25, hi / 1.25], [lo * 1.25, hi * 1.25], color="#efefef", lw=0, zorder=0)
            ax.plot([lo, hi], [lo, hi], c=A.MUTED, lw=.6, zorder=1)
            for pair, (col, m) in A.PAIR_STYLE.items():
                q = s[s["pair"] == pair]
                ax.scatter(np.exp(q["mean_log_E_A"]), np.exp(q["mean_log_E_B"]), s=9, c=col, marker=m, alpha=.7, lw=0,
                           zorder=2)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
            ax.set_aspect("equal")
            A.log_ticks(ax, "x", (1, 3))
            A.log_ticks(ax, "y", (1, 3))
            higher = f"B higher on {int((s['d'] > 0).sum())} of {len(s)}"
            ax.set_title(f"{MODEL_NAME[mk]}\n{higher}" if r == 0 else higher, fontsize=6.5)
            if c == 0:
                ax.set_ylabel(f"{A.DS_LABEL[ds]}\nwording B (J)")
            if r == 2:
                ax.set_xlabel("wording A (J)")
    from matplotlib.patches import Patch
    A.pair_legend(fig, [Patch(color="#efefef", label="within ±25% of A")])
    fig.suptitle("E6 (exploratory). Energy per item under wording A and B (above the diagonal: B used more)", y=1.0)
    fig.tight_layout(rect=(0, .04, 1, 1))
    out = save(fig, "e6_item_energy_a_vs_b", OUTS)
    plt.close(fig)
    return out


def main() -> None:
    A.plot_style()
    import matplotlib.pyplot as plt
    OUTX.mkdir(parents=True, exist_ok=True)
    OUTS.mkdir(parents=True, exist_ok=True)
    df = load()
    figs = e1(df, plt) + [f"../supplementary/{f}" for f in e6(plt)]
    meta = {"source": "exploratory_analysis.py", "not_registered": True, "energy_metric": A.ENERGY,
            "n_valid_calls": int(len(df)), "figures": figs}
    (OUTX / "exploratory_meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
