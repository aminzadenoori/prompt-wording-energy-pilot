#!/usr/bin/env python3
"""Exploratory analyses in the style of De Martino et al., "Green Prompt Engineering" (arXiv:2509.22320).

NOT part of the registered protocol analysis (analyze_results.py). These are post-hoc, descriptive companions,
added after the pilot run on 9 Dec 2026, and are labelled "exploratory" wherever they are reported.

Outputs (results/analysis/exploratory/, CSV + PDF + PNG):
  E1  mean energy per call by condition, stacked by model                      (cf. paper Fig. 2)
  E2  Friedman test + Nemenyi post-hoc (Holm-corrected) and Cliff's delta     (cf. paper Fig. 3)
  E3  linear model: energy ~ wording + pair + input/output tokens + model      (cf. paper Table 3)
  E4  mean energy vs effectiveness per model and condition                     (cf. paper Fig. 4)
  E5  Spearman / Kendall correlation of per-call energy and correctness        (cf. paper Table 4)

Differences from the paper, forced by the design: 4 conditions per task (pair P1/P2 x wording A/B) instead of
8 readability groups; blocks for the Friedman test are (model, item) with energy averaged over the two
repetitions; the model effect is a fixed effect (4 models) with item-level bootstrap CIs (B = 2000, seed 42)
instead of a random effect; correlations are computed per call (energy vs correct 0/1).

Usage:  python exploratory_analysis.py      (no GPU needed; reads results/raw and results/evaluation)
"""
from __future__ import annotations

import itertools
import json
import math

import numpy as np
import pandas as pd
from scipy import stats

import analyze_results as A

OUTX = A.OUT / "exploratory"
CONDS = ["P1-A", "P1-B", "P2-A", "P2-B"]
MODEL_NAME = {"qwen": "Qwen3.5-9B", "llama": "Llama-3.1-8B-Instruct", "ministral": "Ministral-3-8B-Instruct-2512",
              "granite": "Granite-4.2-8B"}
MODEL_COLOR = {"qwen": "#1f77b4", "llama": "#d62728", "ministral": "#ff7f0e", "granite": "#2ca02c"}
B, SEED = 2000, 42


def load() -> pd.DataFrame:
    df = A.load_main()
    df = df[df["valid_reading"]].copy()
    df["cond"] = df["pair"] + "-" + df["formulation"]
    o = pd.read_csv(A.EVAL / "outcomes.csv", dtype=str, keep_default_na=False)
    o = o[o["eval_status"].isin(["evaluated", "invalid_output"])][["call_id", "correct"]]
    o["correct"] = o["correct"].astype(int)
    return df.merge(o, on="call_id", how="left")


def holm(p: list[float]) -> list[float]:
    m = len(p)
    order = np.argsort(p)
    adj, run = np.empty(m), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * p[i]))
        adj[i] = run
    return adj.tolist()


def cliffs_delta(x, y) -> float:
    x, y = np.asarray(x), np.asarray(y)
    gt = (x[:, None] > y[None, :]).sum()
    lt = (x[:, None] < y[None, :]).sum()
    return float((gt - lt) / (len(x) * len(y)))


def save(fig, name: str) -> list[str]:
    fig.savefig(OUTX / f"{name}.pdf")
    fig.savefig(OUTX / f"{name}.png", dpi=200)
    return [f"{name}.pdf", f"{name}.png"]


# ----------------------------------------------------------------------------------------------- E1
def e1(df, plt) -> list[str]:
    means = df.groupby(["dataset", "cond", "model_key"])[A.ENERGY].mean().unstack("model_key")[A.MODELS]
    means.reset_index().to_csv(OUTX / "e1_mean_energy_by_condition.csv", index=False)
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.2))
    for ax, ds in zip(axes, A.DATASETS):
        m = means.loc[ds].reindex(CONDS)
        bottom = np.zeros(len(CONDS))
        for mk in A.MODELS:
            v = m[mk].to_numpy()
            ax.bar(CONDS, v, bottom=bottom, color=MODEL_COLOR[mk], label=MODEL_NAME[mk], edgecolor="white", lw=.5)
            for i, (b, h) in enumerate(zip(bottom, v)):
                if h > 0.06 * m.sum(axis=1).max():
                    ax.text(i, b + h / 2, f"{h:.0f}", ha="center", va="center", fontsize=6, color="white")
            bottom += v
        tot = m.sum(axis=1).to_numpy()
        for i, c in enumerate(CONDS):
            lab = f"{tot[i]:.0f}"
            if c.endswith("B"):
                lab += f"\n({tot[i] - tot[i - 1]:+.0f})"
            ax.text(i, tot[i] * 1.01, lab, ha="center", va="bottom", fontsize=6.5, color="#b00000" if c.endswith("B") else "k")
        ax.set_title(A.DS_LABEL[ds])
        ax.set_ylim(0, tot.max() * 1.18)
        ax.set_ylabel("mean energy per call (J), summed over models")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=7, frameon=False)
    fig.suptitle("E1 (exploratory). Mean energy per call by condition, stacked by model; red: B minus A of the same pair",
                 fontsize=9)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    out = save(fig, "e1_energy_by_condition")
    plt.close(fig)
    return out


# ----------------------------------------------------------------------------------------------- E2
def e2(df, plt) -> list[str]:
    rows, fried = [], []
    blk = df.groupby(["dataset", "model_key", "item_id", "cond"])[A.ENERGY].mean().unstack("cond")
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.3), layout="constrained")
    for ax, ds in zip(axes, A.DATASETS):
        X = blk.loc[ds][CONDS].dropna()
        n, k = len(X), len(CONDS)
        chi2, p_f = stats.friedmanchisquare(*[X[c] for c in CONDS])
        fried.append({"dataset": ds, "n_blocks": n, "k": k, "friedman_chi2": chi2, "friedman_p": p_f})
        R = X.rank(axis=1).mean()
        pairs = list(itertools.combinations(CONDS, 2))
        p_raw = []
        for a, b in pairs:
            q = abs(R[a] - R[b]) / math.sqrt(k * (k + 1) / (6 * n))
            p_raw.append(float(stats.studentized_range.sf(q * math.sqrt(2), k, np.inf)))
        p_adj = holm(p_raw)
        mat_p = pd.DataFrame(np.nan, CONDS, CONDS)
        mat_d = pd.DataFrame(np.nan, CONDS, CONDS)
        for (a, b), pr, pa in zip(pairs, p_raw, p_adj):
            d = cliffs_delta(X[b], X[a])
            rows.append({"dataset": ds, "cond_1": a, "cond_2": b, "mean_rank_1": R[a], "mean_rank_2": R[b],
                         "nemenyi_p": pr, "nemenyi_p_holm": pa, "cliffs_delta_2_vs_1": d})
            i, j = CONDS.index(b), CONDS.index(a)
            mat_p.iloc[i, j], mat_d.iloc[i, j] = pa, d
        im = ax.imshow(mat_d.to_numpy(float), cmap="RdBu_r", vmin=-1, vmax=1)
        for i in range(k):
            for j in range(k):
                if not np.isnan(mat_p.iloc[i, j]):
                    pv = mat_p.iloc[i, j]
                    ax.text(j, i, "<.01" if pv < 0.01 else f"{pv:.2f}", ha="center", va="center", fontsize=7,
                            fontweight="bold" if pv < 0.05 else "normal")
        ax.set_xticks(range(k), CONDS)
        ax.set_yticks(range(k), CONDS)
        ax.set_title(f"{A.DS_LABEL[ds]} (Friedman p = {p_f:.3g})", fontsize=8)
    fig.colorbar(im, ax=axes, shrink=.8, label="Cliff's delta (row vs column)")
    fig.suptitle("E2 (exploratory). Nemenyi p-values, Holm-corrected (text), and Cliff's delta (colour); "
                 "blocks = model x item; bold: p < 0.05", fontsize=9)
    out = save(fig, "e2_pairwise_tests")
    plt.close(fig)
    pd.DataFrame(rows).to_csv(OUTX / "e2_pairwise_tests.csv", index=False)
    pd.DataFrame(fried).to_csv(OUTX / "e2_friedman.csv", index=False)
    return out


# ----------------------------------------------------------------------------------------------- E3
def e3(df) -> None:
    rows = []
    rng = np.random.default_rng(SEED)
    for ds in A.DATASETS:
        d = df[df["dataset"] == ds].copy()
        terms = ["wording_B", "pair_P2", "input_tokens", "output_tokens"] + [f"model_{m}" for m in A.MODELS[1:]]
        d["wording_B"] = (d["formulation"] == "B").astype(float)
        d["pair_P2"] = (d["pair"] == "P2").astype(float)
        for m in A.MODELS[1:]:
            d[f"model_{m}"] = (d["model_key"] == m).astype(float)
        Xall = np.column_stack([np.ones(len(d))] + [d[t].to_numpy(float) for t in terms])
        y = d[A.ENERGY].to_numpy(float)
        beta = np.linalg.lstsq(Xall, y, rcond=None)[0]
        resid = y - Xall @ beta
        r2 = 1 - resid.var() / y.var()
        items = d["item_id"].unique()
        idx = {it: np.flatnonzero(d["item_id"].to_numpy() == it) for it in items}
        boots = []
        for _ in range(B):
            take = np.concatenate([idx[it] for it in rng.choice(items, len(items), replace=True)])
            boots.append(np.linalg.lstsq(Xall[take], y[take], rcond=None)[0])
        boots = np.array(boots)
        for j, name in enumerate(["intercept (qwen, P1, A)"] + terms):
            rows.append({"dataset": ds, "predictor": name, "coef_j": beta[j],
                         "ci_low": float(np.percentile(boots[:, j], 2.5)), "ci_high": float(np.percentile(boots[:, j], 97.5)),
                         "n_calls": len(d), "r2": r2})
    pd.DataFrame(rows).to_csv(OUTX / "e3_linear_model.csv", index=False)


# ----------------------------------------------------------------------------------------------- E4
def e4(plt) -> list[str]:
    t2 = pd.read_csv(A.OUT / "table2_conditions.csv")
    t2["cond"] = t2["pair"] + "-" + t2["formulation"]
    t2[["dataset", "model_key", "cond", "energy_j_mean", "metric", "effectiveness"]].to_csv(
        OUTX / "e4_energy_vs_effectiveness.csv", index=False)
    mk_marker = {"P1-A": "o", "P1-B": "s", "P2-A": "^", "P2-B": "D"}
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
    for ax, ds in zip(axes, A.DATASETS):
        s = t2[t2["dataset"] == ds]
        for r in s.itertuples():
            ax.scatter(r.energy_j_mean, r.effectiveness, color=MODEL_COLOR[r.model_key], marker=mk_marker[r.cond], s=30,
                       edgecolor="k", lw=.3)
        ax.set_xlabel("mean energy per call (J)")
        ax.set_ylabel(s["metric"].iloc[0])
        ax.set_title(A.DS_LABEL[ds])
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=c, marker="o", ls="", label=MODEL_NAME[m]) for m, c in MODEL_COLOR.items()]
    h += [Line2D([], [], color="grey", marker=mk, ls="", label=c) for c, mk in mk_marker.items()]
    axes[-1].legend(handles=h, fontsize=6, loc="best")
    fig.suptitle("E4 (exploratory). Mean energy vs effectiveness per model (colour) and condition (marker)", fontsize=9)
    fig.tight_layout()
    out = save(fig, "e4_energy_vs_effectiveness")
    plt.close(fig)
    return out


# ----------------------------------------------------------------------------------------------- E5
def e5(df) -> None:
    rows = []
    d = df.dropna(subset=["correct"])
    for ds in A.DATASETS:
        for mk in ["all"] + A.MODELS:
            s = d[(d["dataset"] == ds) & ((d["model_key"] == mk) if mk != "all" else True)]
            if s["correct"].nunique() < 2:
                rows.append({"dataset": ds, "model": mk, "n_calls": len(s), "note": "correctness constant"})
                continue
            rho, prho = stats.spearmanr(s[A.ENERGY], s["correct"])
            tau, ptau = stats.kendalltau(s[A.ENERGY], s["correct"])
            rows.append({"dataset": ds, "model": mk, "n_calls": len(s), "spearman_rho": rho, "spearman_p": prho,
                         "kendall_tau": tau, "kendall_p": ptau, "note": ""})
    pd.DataFrame(rows).to_csv(OUTX / "e5_energy_correctness_correlation.csv", index=False)


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams.update({"pdf.fonttype": 42, "font.size": 8})
    import matplotlib.pyplot as plt
    OUTX.mkdir(parents=True, exist_ok=True)
    df = load()
    figs = e1(df, plt) + e2(df, plt) + e4(plt)
    e3(df)
    e5(df)
    meta = {"source": "exploratory_analysis.py", "not_registered": True, "bootstrap": {"B": B, "seed": SEED},
            "energy_metric": A.ENERGY, "n_valid_calls": int(len(df)), "figures": figs}
    (OUTX / "exploratory_meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
