#!/usr/bin/env python3
"""Sensitivity analysis for the confirmatory tests of the planned main study (minimum detectable effects and power).

NOT part of the registered pilot analysis. It runs no model and reads only data/ and results/.

What it does
  1. Rebuilds the item-level log-energy contrasts of the pilot (D1 only) from results/raw/main_calls.jsonl, checks
     them against results/analysis/item_contrasts.csv, and averages them over the model-pair combinations of each
     item, as the confirmatory estimand does.
  2. Estimates per dataset the SD of these item-level contrasts, its uncertainty, variance components
     (item, item x model, item x pair, residual) and the repetition noise; projects the SD to the planned design
     (4 models x 4 pairs x 5 repetitions). The projection is a model-based assumption, not an observation.
  3. Computes, for H1 (1 df), H2 (2 df) and H3 (3 df), the power of the Wald test and the minimum detectable effect
     (MDE) from the noncentral chi-squared distribution, at alpha = .05/3 (Bonferroni: a lower bound on the power of
     each hypothesis under Holm) and at alpha = .05 (Holm's last step: an upper bound). For H2 and H3 the SD and the
     correlation of the contrasts are scenarios: the pilot ran D1 only.
  4. Checks the noncentral chi-squared approximation by simulation (known and estimated covariance, normal and
     heavy-tailed items), simulates Holm's procedure, gives design effects for BugsInPy projects, and expresses
     relative differences in joules and Wh from the pilot's arithmetic mean energy per call.

Figures: S2 power curves, S3 MDE vs SD, S4 power by SD and correlation for a 10% difference, S5 MDE of H1 vs the
number of eligible items; S1 (Q-Q plots of the item contrasts) goes to results/analysis/supplementary/.

Outputs: results/analysis/sensitivity/ (CSV, PDF, PNG, LaTeX). Report: docs/SENSITIVITY.md.
Usage:   python sensitivity_analysis.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats

import analyze_results as A

OUT = A.OUT / "sensitivity"
SEED, N_BOOT = 42, 5000
ALPHA_FWER = 0.05
ALPHAS = {"bonferroni_.05/3": ALPHA_FWER / 3, "holm_last_step_.05": ALPHA_FWER}
POWERS = (0.80, 0.90)
RELATIVE = (0.05, 0.10, 0.20)                 # illustrative relative energy differences
SD_GRID = (0.05, 0.10, 0.25, 0.50, 1.00)       # item-level SD of a log contrast (common to the three datasets)
RHO_GRID = (-0.25, 0.0, 0.25, 0.50, 0.75)      # correlation between the contrasts of a joint hypothesis
PATTERNS = {                                   # direction of the non-zero contrasts (equal magnitude)
    "H2": {"one": (1, 0), "same": (1, 1), "opposing": (1, -1)},
    "H3": {"one": (1, 0, 0), "same": (1, 1, 1), "opposing": (1, 1, -1)},
}
DF = {"H1": 1, "H2": 2, "H3": 3}
PLANNED = {"models": 4, "pairs": 4, "reps": 5}
PILOT = {"models": 4, "pairs": 2, "reps": 2}
# Items per dataset (PROMISE, BigCodeBench, BugsInPy). Study 2 (H2, H3) uses 80 items per dataset throughout.
STUDY1 = {
    "planned (625/160/160)": (625, 160, 160),
    "eligible PROMISE in pilot (617/160/160)": (617, 160, 160),
    "BugsInPy shortfall, expected (617/160/125)": (617, 160, 125),
    "BugsInPy shortfall, low (617/160/96)": (617, 160, 96),
}
STUDY2 = (80, 80, 80)
WORKLOADS = (100, 1_000, 10_000)


# ============================================================================ statistics
def wald_power(lam: float, df: int, alpha: float) -> float:
    """P(W > chi2_{df,1-alpha}) for W ~ noncentral chi2(df, lam): the asymptotic power of a Wald test."""
    crit = stats.chi2.ppf(1 - alpha, df)
    return float(stats.chi2.sf(crit, df) if lam <= 0 else stats.ncx2.sf(crit, df, lam))


def noncentrality_for_power(df: int, alpha: float, power: float) -> float:
    return float(optimize.brentq(lambda lam: wald_power(lam, df, alpha) - power, 1e-9, 1e4, xtol=1e-12))


def noncentrality(theta, cov) -> float:
    """lambda = theta' Sigma^{-1} theta: the Wald statistic of the true contrast vector."""
    theta = np.atleast_1d(np.asarray(theta, float))
    return float(theta @ np.linalg.solve(np.atleast_2d(cov), theta))


def equicorrelation(q: int, rho: float) -> np.ndarray:
    m = np.full((q, q), rho, float)
    np.fill_diagonal(m, 1.0)
    if np.linalg.eigvalsh(m).min() <= 1e-12:
        raise ValueError(f"correlation {rho} is not positive definite for {q} contrasts")
    return m


def mde(se: float, corr, pattern, alpha: float, power: float) -> float:
    """Magnitude delta of each non-zero contrast (theta = delta * pattern) that gives the target power."""
    u = np.asarray(pattern, float)
    corr = np.atleast_2d(corr)
    return math.sqrt(noncentrality_for_power(len(u), alpha, power) / noncentrality(u, se ** 2 * corr))


def contrast_se(sds, ns) -> float:
    """SE of a contrast that averages, with equal weight, the item means of each dataset:
    Var = (1/D^2) sum_d sigma_d^2 / n_d. Model and pair are averaged inside the item-level contrast."""
    sds, ns = np.asarray(sds, float), np.asarray(ns, float)
    return float(math.sqrt(np.sum(sds ** 2 / ns)) / len(sds))


def variance_components(y: np.ndarray) -> dict:
    """Method-of-moments components of a balanced items x models x pairs array (one value per cell), items random,
    models and pairs fixed: Var(item mean) = item + item_model/M + item_pair/P + residual/(M P). Raw estimates,
    possibly negative."""
    n_i, n_m, n_p = y.shape
    gm = y.mean()
    yi, ym, yp = y.mean((1, 2)), y.mean((0, 2)), y.mean((0, 1))
    yim, yip, ymp = y.mean(2), y.mean(1), y.mean(0)
    ms_i = n_m * n_p * np.sum((yi - gm) ** 2) / (n_i - 1)
    ms_im = n_p * np.sum((yim - yi[:, None] - ym[None, :] + gm) ** 2) / ((n_i - 1) * (n_m - 1))
    ms_ip = n_m * np.sum((yip - yi[:, None] - yp[None, :] + gm) ** 2) / ((n_i - 1) * (n_p - 1))
    res = (y - yim[:, :, None] - yip[:, None, :] - ymp[None, :, :] + yi[:, None, None] + ym[None, :, None]
           + yp[None, None, :] - gm)
    ms_e = np.sum(res ** 2) / ((n_i - 1) * (n_m - 1) * (n_p - 1))
    return {"item": (ms_i - ms_im - ms_ip + ms_e) / (n_m * n_p), "item_model": (ms_im - ms_e) / n_p,
            "item_pair": (ms_ip - ms_e) / n_m, "residual": ms_e}


def projected_variance(comp: dict, rep_noise: float, models: int, pairs: int, reps_pilot: int, reps: int) -> float:
    """Variance of an item-level contrast averaged over models x pairs combinations and reps repetitions.
    rep_noise = Var(log E_B) + Var(log E_A) of a single repetition; negative components count as 0."""
    c = {k: max(v, 0.0) for k, v in comp.items()}
    interaction = max(c["residual"] - rep_noise / reps_pilot, 0.0)
    return (c["item"] + c["item_model"] / models + c["item_pair"] / pairs
            + (interaction + rep_noise / reps) / (models * pairs))


def design_effect(cluster_sizes, icc: float) -> float:
    """Kish's design effect 1 + (m_eff - 1) * ICC with m_eff = sum m^2 / sum m (unequal clusters)."""
    m = np.asarray(cluster_sizes, float)
    return float(1 + (np.sum(m ** 2) / np.sum(m) - 1) * icc)


def icc_oneway(values, groups) -> float:
    """ANOVA estimator of the intraclass correlation for unbalanced groups (may be negative)."""
    df = pd.DataFrame({"v": np.asarray(values, float), "g": np.asarray(groups)})
    k, n = df["g"].nunique(), len(df)
    sizes = df.groupby("g").size().to_numpy()
    means = df.groupby("g")["v"].transform("mean")
    msb = np.sum(sizes * (df.groupby("g")["v"].mean().to_numpy() - df["v"].mean()) ** 2) / (k - 1)
    msw = np.sum((df["v"] - means) ** 2) / (n - k)
    n0 = (n - np.sum(sizes ** 2) / n) / (k - 1)
    return float((msb - msw) / (msb + (n0 - 1) * msw))


def holm_power(lams, dfs, alpha: float, nsim: int, rng) -> np.ndarray:
    """Per-hypothesis rejection rates of Holm's procedure, simulating independent Wald statistics."""
    p = np.column_stack([stats.chi2.sf(stats.ncx2.rvs(df, lam, size=nsim, random_state=rng) if lam > 0
                                       else stats.chi2.rvs(df, size=nsim, random_state=rng), df)
                         for lam, df in zip(lams, dfs)])
    order = np.argsort(p, axis=1)
    sorted_p = np.take_along_axis(p, order, axis=1)
    m = p.shape[1]
    passes = np.cumprod(sorted_p <= alpha / (m - np.arange(m)), axis=1).astype(bool)
    reject = np.zeros_like(passes)
    np.put_along_axis(reject, order, passes, axis=1)
    return reject.mean(axis=0)


def pct(log_ratio: float) -> float:
    return 100 * (math.exp(log_ratio) - 1)


def boot_sd(values, strata, rng, n_boot=N_BOOT) -> np.ndarray:
    values, strata = np.asarray(values, float), np.asarray(strata)
    groups = [np.flatnonzero(strata == s) for s in np.unique(strata)]
    out = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(g, g.size) for g in groups])
        out[b] = values[idx].std(ddof=1)
    return out


# ============================================================================ pilot data
def pilot_contrasts() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(cell contrasts per item x model x pair, item-level contrasts, per-call log energy). Rebuilt from the raw
    traces with the package's own rule (last valid attempt) and checked against item_contrasts.csv."""
    df = A.load_main()
    assert len(df) == 2880 and df["valid_reading"].all(), "the pilot must have 2,880 valid calls"
    df["log_e"] = np.log(df[A.ENERGY])
    cell = (df.groupby(["dataset", "model_key", "pair", "item_id", "formulation"])["log_e"].mean()
            .unstack("formulation"))
    cell = (cell["B"] - cell["A"]).rename("d").reset_index()
    package = pd.read_csv(A.OUT / "item_contrasts.csv")
    check = cell.merge(package[["dataset", "model_key", "pair", "item_id", "d"]],
                       on=["dataset", "model_key", "pair", "item_id"], suffixes=("", "_package"))
    assert len(check) == len(cell) == 720 and np.allclose(check["d"], check["d_package"], atol=1e-12)
    strata = package.drop_duplicates(["dataset", "item_id"]).set_index(["dataset", "item_id"])
    item = cell.groupby(["dataset", "item_id"])["d"].agg(["mean", "count"]).reset_index()
    item = item.rename(columns={"mean": "d_item", "count": "n_combinations"})
    item["stratum"] = [strata.loc[(d, i), "stratum"] for d, i in zip(item["dataset"], item["item_id"])]
    item["project"] = [strata.loc[(d, i), "project"] if d == "bugsinpy" else "" for d, i in
                       zip(item["dataset"], item["item_id"])]
    return cell, item, df


def rep_noise(df: pd.DataFrame, ds: str) -> float:
    """Var(log E) of one repetition, from the two repetitions of each cell, summed over A and B."""
    g = df[df["dataset"] == ds].pivot_table(index=["model_key", "pair", "item_id", "formulation"],
                                            columns="repetition", values="log_e")
    return float(2 * np.mean((g[1] - g[2]) ** 2 / 2))


def cube(cell: pd.DataFrame, ds: str, items=None) -> np.ndarray:
    c = cell[cell["dataset"] == ds].set_index(["item_id", "model_key", "pair"])["d"]
    items = sorted(c.index.get_level_values(0).unique()) if items is None else items
    return np.array([[[c[(i, m, p)] for p in ("P1", "P2")] for m in A.MODELS] for i in items])


def pilot_variance(cell, item, df, rng) -> pd.DataFrame:
    rows = []
    for ds in A.DATASETS:
        g = item[item["dataset"] == ds].reset_index(drop=True)
        v = g["d_item"].to_numpy()
        n = len(v)
        sd = v.std(ddof=1)
        bs = boot_sd(v, g["stratum"], rng)
        chi_lo = sd * math.sqrt((n - 1) / stats.chi2.ppf(0.975, n - 1))
        chi_hi = sd * math.sqrt((n - 1) / stats.chi2.ppf(0.025, n - 1))
        y = cube(cell, ds, list(g["item_id"]))
        comp, nu = variance_components(y), rep_noise(df, ds)
        proj = math.sqrt(projected_variance(comp, nu, PLANNED["models"], PLANNED["pairs"], PILOT["reps"],
                                            PLANNED["reps"]))
        proj_boot = []
        strata = g["stratum"].to_numpy()
        groups = [np.flatnonzero(strata == s) for s in np.unique(strata)]
        dsdf = df[df["dataset"] == ds]
        by_item = {i: x for i, x in dsdf.groupby("item_id")}
        for _ in range(1000):
            idx = np.concatenate([rng.choice(gr, gr.size) for gr in groups])
            sample = pd.concat([by_item[g["item_id"][i]].assign(item_id=f"b{k}") for k, i in enumerate(idx)])
            proj_boot.append(math.sqrt(projected_variance(variance_components(y[idx]), rep_noise(sample, ds),
                                                          PLANNED["models"], PLANNED["pairs"], PILOT["reps"],
                                                          PLANNED["reps"])))
        combo_sd = cell[cell["dataset"] == ds].groupby(["model_key", "pair"])["d"].std(ddof=1)
        rows.append({
            "dataset": ds, "n_items": n, "combinations_per_item": PILOT["models"] * PILOT["pairs"],
            "repetitions": PILOT["reps"], "mean_d_item_descriptive": v.mean(), "median_d_item": np.median(v),
            "q05": np.percentile(v, 5), "q95": np.percentile(v, 95), "min": v.min(), "max": v.max(),
            "skewness": stats.skew(v, bias=False), "excess_kurtosis": stats.kurtosis(v, bias=False),
            "shapiro_p": stats.shapiro(v).pvalue,
            "sd_observed": sd, "sd_boot_ci_low": np.percentile(bs, 2.5), "sd_boot_ci_high": np.percentile(bs, 97.5),
            "sd_chi2_ci_low": chi_lo, "sd_chi2_ci_high": chi_hi,
            "var_item": comp["item"], "var_item_model": comp["item_model"], "var_item_pair": comp["item_pair"],
            "var_residual": comp["residual"], "rep_noise_single": nu,
            "sd_projected_4x4x5": proj, "sd_projected_boot_ci_low": np.percentile(proj_boot, 2.5),
            "sd_projected_boot_ci_high": np.percentile(proj_boot, 97.5),
            "sd_single_combination_median": combo_sd.median(), "sd_single_combination_max": combo_sd.max(),
        })
    return pd.DataFrame(rows)


# ============================================================================ sensitivity tables
def sd_scenarios(pv: pd.DataFrame) -> dict[str, tuple]:
    s = {f"common sigma = {x:.2f}": (x, x, x) for x in SD_GRID}
    s["pilot observed (8 combinations, 2 reps)"] = tuple(pv["sd_observed"])
    s["pilot observed, upper 95% bootstrap"] = tuple(pv["sd_boot_ci_high"])
    s["pilot projected (16 combinations, 5 reps)"] = tuple(pv["sd_projected_4x4x5"])
    return s


def h1_table(pv: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for size_name, ns in STUDY1.items():
        for sd_name, sds in sd_scenarios(pv).items():
            se = contrast_se(sds, ns)
            for a_name, alpha in ALPHAS.items():
                row = {"sample": size_name, "sd_scenario": sd_name, "sd_promise": sds[0], "sd_bigcodebench": sds[1],
                       "sd_bugsinpy": sds[2], "alpha": a_name, "se_log": se}
                for p in POWERS:
                    d = mde(se, [[1.0]], [1], alpha, p)
                    row[f"mde_log_{int(p * 100)}"], row[f"mde_pct_{int(p * 100)}"] = d, pct(d)
                for r in RELATIVE:
                    row[f"power_at_{int(r * 100)}pct"] = wald_power(math.log(1 + r) ** 2 / se ** 2, 1, alpha)
                rows.append(row)
    return pd.DataFrame(rows)


def joint_table() -> pd.DataFrame:
    rows = []
    for h in ("H2", "H3"):
        q = DF[h]
        for sd in SD_GRID:
            se = contrast_se((sd, sd, sd), STUDY2)
            for rho in RHO_GRID:
                corr = equicorrelation(q, rho)
                for pname, pattern in PATTERNS[h].items():
                    for a_name, alpha in ALPHAS.items():
                        row = {"hypothesis": h, "df": q, "sd_item_contrast": sd, "rho": rho, "pattern": pname,
                               "pattern_vector": str(pattern), "alpha": a_name, "se_log_each": se,
                               "min_eigenvalue": np.linalg.eigvalsh(corr).min()}
                        for p in POWERS:
                            d = mde(se, corr, pattern, alpha, p)
                            row[f"mde_log_{int(p * 100)}"], row[f"mde_pct_{int(p * 100)}"] = d, pct(d)
                        for r in RELATIVE:
                            lam = noncentrality(math.log(1 + r) * np.array(pattern, float), se ** 2 * corr)
                            row[f"power_at_{int(r * 100)}pct"] = wald_power(lam, q, alpha)
                        rows.append(row)
    return pd.DataFrame(rows)


def individual_table(pv: pd.DataFrame, cell: pd.DataFrame) -> pd.DataFrame:
    """Single contrasts (1 df): one contrast of H2 or H3, and one dataset-model-pair combination (descriptive,
    reported individually; not part of the confirmatory family)."""
    rows = []
    for sd in SD_GRID:
        se = contrast_se((sd, sd, sd), STUDY2)
        for a_name, alpha in ALPHAS.items():
            rows.append({"contrast": "one contrast of H2 or H3 (80 items per dataset)", "sd": sd, "alpha": a_name,
                         "se_log": se, "mde_pct_80": pct(mde(se, [[1]], [1], alpha, 0.8)),
                         "mde_pct_90": pct(mde(se, [[1]], [1], alpha, 0.9))})
    combo = cell.groupby(["dataset", "model_key", "pair"])["d"].std(ddof=1).groupby("dataset").median()
    for ds, n in zip(A.DATASETS, STUDY1["eligible PROMISE in pilot (617/160/160)"]):
        se = combo[ds] / math.sqrt(n)
        rows.append({"contrast": f"one {A.DS_LABEL[ds]} model-pair combination, Study 1 (n = {n}), pilot median SD",
                     "sd": combo[ds], "alpha": "unadjusted_.05", "se_log": se,
                     "mde_pct_80": pct(mde(se, [[1]], [1], 0.05, 0.8)),
                     "mde_pct_90": pct(mde(se, [[1]], [1], 0.05, 0.9))})
    return pd.DataFrame(rows)


def holm_table(rng) -> pd.DataFrame:
    """Holm's per-hypothesis power by simulation, assuming independent Wald statistics (an assumption: H1 and H3
    share the D1 measurements of the Study 2 items)."""
    rows = []
    for target, q in DF.items():
        lam80 = noncentrality_for_power(q, ALPHA_FWER / 3, 0.8)
        for others in ("no effect", "same power"):
            lams = [lam80 if (h == target or others == "same power") else 0.0 for h in DF]
            rates = holm_power(lams, list(DF.values()), ALPHA_FWER, 400_000, rng)
            rows.append({"target": target, "other_hypotheses": others,
                         "power_bonferroni_.05/3": 0.8, "power_holm_simulated": rates[list(DF).index(target)],
                         "power_unadjusted_.05": wald_power(lam80, q, ALPHA_FWER)})
    return pd.DataFrame(rows)


def verification_table(rng) -> pd.DataFrame:
    """Does the noncentral chi2 approximation hold? (a) known covariance; (b) covariance estimated from 80 items per
    dataset, normal or heavy-tailed (t, 4 df) item contrasts, with the sample covariance (divisor n - 1) and with
    the divisor n that a nonparametric bootstrap converges to."""
    rows = []
    se, rho = contrast_se((0.25,) * 3, STUDY2), 0.5
    for h in ("H1", "H2", "H3"):
        q = DF[h]
        corr = equicorrelation(q, rho) if q > 1 else np.eye(1)
        cov = se ** 2 * corr
        pattern = np.ones(q)
        delta = mde(se, corr, pattern, ALPHA_FWER / 3, 0.8)
        crit = stats.chi2.ppf(1 - ALPHA_FWER / 3, q)
        for label, theta in (("no effect (type I error)", np.zeros(q)), ("at MDE 80%", delta * pattern)):
            est = rng.multivariate_normal(theta, cov, size=200_000)
            w = np.einsum("ij,jk,ik->i", est, np.linalg.inv(cov), est)
            rows.append({"hypothesis": h, "setting": "known covariance", "effect": label,
                         "rejection_rate_simulated": np.mean(w > crit),
                         "rejection_rate_formula": wald_power(noncentrality(theta, cov), q, ALPHA_FWER / 3),
                         "simulations": 200_000})
            for dist in ("normal", "t4"):
                for divisor in ("n-1", "n (bootstrap limit)"):
                    rows.append({"hypothesis": h, "setting": f"estimated covariance, {dist} items, divisor {divisor}",
                                 "effect": label, **_estimated(theta, corr, q, dist, divisor, crit, rng),
                                 "rejection_rate_formula": wald_power(noncentrality(theta, cov), q, ALPHA_FWER / 3)})
    return pd.DataFrame(rows)


def _estimated(theta, corr, q, dist, divisor, crit, rng, nsim=20_000, n=80) -> dict:
    chol = np.linalg.cholesky(0.25 ** 2 * corr)
    est = np.zeros((nsim, q))
    cov = np.zeros((nsim, q, q))
    for _ in range(3):                                      # three datasets, equal weight
        if dist == "normal":
            z = rng.standard_normal((nsim, n, q))
        else:
            z = rng.standard_t(4, (nsim, n, q)) / math.sqrt(2.0)   # unit variance
        x = theta + z @ chol.T
        mean = x.mean(axis=1)
        dev = x - mean[:, None, :]
        s = np.einsum("bni,bnj->bij", dev, dev) / (n - 1 if divisor == "n-1" else n)
        est += mean / 3
        cov += s / n / 9
    w = np.einsum("bi,bi->b", est, np.linalg.solve(cov, est[..., None])[..., 0])
    return {"rejection_rate_simulated": float(np.mean(w > crit)), "simulations": nsim}


def clustering_table(item: pd.DataFrame, pv: pd.DataFrame, rng) -> tuple[pd.DataFrame, dict]:
    """BugsInPy items of one project may share their behaviour. Design effects for the planned samples, if the
    sample follows the project mix of the single-function candidates (an assumption)."""
    bugs = item[item["dataset"] == "bugsinpy"]
    icc = icc_oneway(bugs["d_item"], bugs["project"])
    boot = []
    projects = bugs["project"].unique()
    for _ in range(2000):
        chosen = rng.choice(projects, projects.size)
        sample = pd.concat([bugs[bugs["project"] == p].assign(project=f"{p}#{k}") for k, p in enumerate(chosen)])
        if sample["project"].nunique() > 1:
            boot.append(icc_oneway(sample["d_item"], sample["project"]))
    cand = pd.read_csv(A.DATA / "bugsinpy_candidates.csv")
    mix = cand[cand["candidate"]].groupby("project").size()
    mix = mix / mix.sum()
    rows = []
    sd_proj = pv.set_index("dataset").loc["bugsinpy", "sd_projected_4x4x5"]
    for n in (160, 125, 80):
        sizes = (mix * n).to_numpy()
        m_eff = float(np.sum(sizes ** 2) / np.sum(sizes))
        for rho in (0.0, 0.02, 0.05, 0.10, 0.20):
            deff = design_effect(sizes, rho)
            rows.append({"bugsinpy_items": n, "projects": int(mix.size), "m_eff": m_eff, "icc": rho,
                         "design_effect": deff, "effective_items": n / deff,
                         "sd_projected": sd_proj, "se_bugsinpy_mean_iid": sd_proj / math.sqrt(n),
                         "se_bugsinpy_mean_clustered": sd_proj * math.sqrt(deff / n)})
    info = {"pilot_icc": icc, "pilot_icc_cluster_bootstrap_ci": [float(np.percentile(boot, 2.5)),
                                                                  float(np.percentile(boot, 97.5))],
            "pilot_projects": int(bugs["project"].nunique()),
            "pilot_items_per_project": bugs.groupby("project").size().to_dict()}
    return pd.DataFrame(rows), info


def h1_clustered(pv: pd.DataFrame, clus: pd.DataFrame) -> pd.DataFrame:
    rows = []
    sds = tuple(pv["sd_projected_4x4x5"])
    for n_b in (160, 125):
        for _, c in clus[clus["bugsinpy_items"] == n_b].iterrows():
            ns = (617, 160, n_b)
            var = (sds[0] ** 2 / ns[0] + sds[1] ** 2 / ns[1] + c["design_effect"] * sds[2] ** 2 / ns[2]) / 9
            se = math.sqrt(var)
            rows.append({"study1_items": str(ns), "bugsinpy_icc": c["icc"], "design_effect": c["design_effect"],
                         "se_log": se, "mde_pct_80_bonferroni": pct(mde(se, [[1]], [1], ALPHA_FWER / 3, 0.8)),
                         "power_at_5pct_bonferroni": wald_power(math.log(1.05) ** 2 / se ** 2, 1, ALPHA_FWER / 3)})
    return pd.DataFrame(rows)


def practical_table(df: pd.DataFrame) -> pd.DataFrame:
    """What a relative difference means in energy, from the pilot's ARITHMETIC mean per D1 call (all models and
    both formulations, CPU + GPU + RAM of the whole node). Confirmatory contrasts are ratios of GEOMETRIC means."""
    rows = []
    for ds in A.DATASETS:
        e = df.loc[df["dataset"] == ds, A.ENERGY]
        for r in RELATIVE:
            for n in WORKLOADS:
                joules = e.mean() * n * r
                rows.append({"dataset": ds, "mean_energy_per_call_j": e.mean(),
                             "geometric_mean_per_call_j": math.exp(np.log(e).mean()),
                             "median_energy_per_call_j": e.median(), "relative_difference": r, "executions": n,
                             "energy_difference_j": joules, "energy_difference_wh": joules / 3600,
                             "baseline_energy_wh": e.mean() * n / 3600})
    return pd.DataFrame(rows)


def ratio_kinds(df: pd.DataFrame) -> pd.DataFrame:
    """Pilot B/A ratios as a geometric-mean ratio and as an arithmetic-mean ratio (descriptive, not a target)."""
    rows = []
    for ds in A.DATASETS:
        g = df[df["dataset"] == ds]
        a, b = g.loc[g["formulation"] == "A", A.ENERGY], g.loc[g["formulation"] == "B", A.ENERGY]
        rows.append({"dataset": ds, "geometric_mean_ratio_B_over_A": math.exp(np.log(b).mean() - np.log(a).mean()),
                     "arithmetic_mean_ratio_B_over_A": b.mean() / a.mean()})
    return pd.DataFrame(rows)


def design_counts() -> pd.DataFrame:
    rows = []
    per_item = PLANNED["models"] * PLANNED["pairs"] * 2 * PLANNED["reps"]          # 160 D1 calls per item
    for name, ns in STUDY1.items():
        s1 = sum(ns) * per_item
        s2 = sum(STUDY2) * per_item * 3 * 4                                       # SR4, AR4, IP4, 4 calls each
        rows.append({"scenario": name, "study1_items": sum(ns), "study1_calls": s1, "study2_calls": s2,
                     "total_calls": s1 + s2})
    return pd.DataFrame(rows)


# ============================================================================ outputs
def sample_size_mde(pv: pd.DataFrame) -> pd.DataFrame:
    """MDE of H1 (80% power, alpha = .05/3) when fewer BugsInPy or PROMISE items are eligible, for the pilot
    projected and observed SDs and three assumed SDs; the other datasets stay at 617/160/160."""
    pv = pv.set_index("dataset").loc[["promise", "bigcodebench", "bugsinpy"]]
    scen = {"pilot projected SD": tuple(pv["sd_projected_4x4x5"]), "pilot observed SD": tuple(pv["sd_observed"]),
            **{f"assumed σ = {sd:.2f}": (sd,) * 3 for sd in (0.25, 0.50, 1.00)}}
    rows = []
    for panel, grid in (("BugsInPy", range(30, 161)), ("PROMISE", range(50, 618))):
        for name, sds in scen.items():
            for n in grid:
                ns = (617, 160, n) if panel == "BugsInPy" else (n, 160, 160)
                rows.append({"varied": panel, "n_varied": n, "n_promise": ns[0], "n_bigcodebench": ns[1],
                             "n_bugsinpy": ns[2], "sd_scenario": name,
                             "mde_pct_80": pct(mde(contrast_se(sds, ns), [[1.0]], [1], ALPHA_FWER / 3, 0.80))})
    return pd.DataFrame(rows)


def figures(item: pd.DataFrame, pv: pd.DataFrame, joint: pd.DataFrame, h1: pd.DataFrame) -> list[str]:
    A.plot_style()
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.lines import Line2D
    names = []
    grey = {0.10: "#c4c4c4", 0.25: "#9c9c9c", 0.50: "#6e6e6e", 1.00: "#3d3d3d"}       # assumed sigma, light to dark
    observed, projected = ("#f47230", (0, (4, 2))), ("#257de0", "-")
    eligible = STUDY1["eligible PROMISE in pilot (617/160/160)"]
    b = "bonferroni_.05/3"

    # S1 (supplementary diagnostic): normal Q-Q plots of the item-level contrasts
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.2))
    for ax, ds in zip(axes, A.DATASETS):
        v = np.sort(item.loc[item["dataset"] == ds, "d_item"].to_numpy())
        q = stats.norm.ppf((np.arange(1, v.size + 1) - 0.5) / v.size)
        ax.plot(q, v, "o", ms=3, c=A.INK, mfc="white", mew=.8)
        sd = v.std(ddof=1)
        ax.plot(q, v.mean() + sd * q, lw=.9, c="#257de0")
        ax.set_title(f"{A.DS_LABEL[ds]} (SD = {sd:.3f})")
        ax.set_xlabel("normal quantile")
        ax.grid(True)
    axes[0].set_ylabel("item-level log contrast (B − A)")
    fig.tight_layout()
    names += _save(fig, "figure_s1_item_contrasts", A.OUT / "supplementary")

    # S2: power curves; for H1 the pilot-observed and pilot-projected SDs next to assumed SDs
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.5), sharey=True)
    ratios = np.linspace(1.0, 1.25, 101)
    x = 100 * (ratios - 1)

    def h1_power(sds):
        se = contrast_se(sds, eligible)
        return [wald_power(math.log(r) ** 2 / se ** 2, 1, ALPHA_FWER / 3) for r in ratios]

    for ax, h in zip(axes, ("H1", "H2", "H3")):
        for sd, col in grey.items():
            if h == "H1":
                pw = h1_power((sd,) * 3)
            else:
                se = contrast_se((sd,) * 3, STUDY2)
                cov = se ** 2 * equicorrelation(DF[h], 0.5)
                pw = [wald_power(noncentrality(math.log(r) * np.ones(DF[h]), cov), DF[h], ALPHA_FWER / 3)
                      for r in ratios]
            ax.plot(x, pw, c=col, lw=1.1)
        if h == "H1":
            for (col, ls), key in ((projected, "sd_projected_4x4x5"), (observed, "sd_observed")):
                ax.plot(x, h1_power(tuple(pv[key])), c=col, ls=ls, lw=1.5)
        ax.axhline(0.8, c=A.MUTED, lw=.6)
        ax.set_title({"H1": "H1 (1 df, Study 1)", "H2": "H2 (2 df; ρ = .5, same direction)",
                      "H3": "H3 (3 df; ρ = .5, same direction)"}[h])
        ax.set_xlabel("relative energy difference (%)")
        ax.grid(True)
    axes[0].set_ylabel("power at α = .05/3")
    h = [Line2D([], [], c=c, lw=1.1, label=f"assumed σ = {sd:.2f}") for sd, c in grey.items()]
    h += [Line2D([], [], c=observed[0], ls=observed[1], lw=1.5, label="pilot observed SD (H1)"),
          Line2D([], [], c=projected[0], ls=projected[1], lw=1.5, label="pilot projected SD (H1)")]
    fig.legend(handles=h, loc="lower center", ncol=6, bbox_to_anchor=(.5, -.04), fontsize=6.5)
    fig.tight_layout(rect=(0, .08, 1, 1))
    names += _save(fig, "figure_s2_power_curves")

    # S3: MDE vs SD; lines at rho = .5 (same direction), bands over every correlation and pattern examined
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    jb = joint[joint["alpha"] == b]
    g = jb.groupby("sd_item_contrast")["mde_pct_80"]
    ax.fill_between(g.min().index, g.min(), g.max(), color="#6a4ce2", alpha=.15, lw=0)
    s = jb[(jb["hypothesis"] == "H2") & (jb["rho"] == 0.5) & (jb["pattern"] == "same")]
    ax.plot(s["sd_item_contrast"], s["mde_pct_80"], c="#6a4ce2", marker="o", ms=3, lw=1.1)
    hs = h1[(h1["alpha"] == b) & h1["sd_scenario"].str.startswith("common") &
            (h1["sample"] == "eligible PROMISE in pilot (617/160/160)")]
    ax.plot(hs["sd_promise"], hs["mde_pct_80"], c=A.INK, marker="s", ms=3, lw=1.2)
    ax.set_xscale("log")
    ax.set_xticks(SD_GRID, [f"{v:g}" for v in SD_GRID])
    ax.minorticks_off()
    ax.grid(True)
    ax.set_xlabel("item-level SD of the log contrast (assumed, common to the datasets)")
    ax.set_ylabel("MDE at 80% power, α = .05/3 (%)")
    from matplotlib.patches import Patch
    ax.legend(handles=[Line2D([], [], c=A.INK, marker="s", ms=3, label="H1 (617/160/160 items)"),
                       Line2D([], [], c="#6a4ce2", marker="o", ms=3,
                              label="H2 and H3, ρ = .5, same direction\n(equal under equicorrelation)"),
                       Patch(color="#6a4ce2", alpha=.15, label="H2 and H3: range over every ρ\nand effect pattern")],
              loc="upper left", fontsize=6)
    fig.tight_layout()
    names += _save(fig, "figure_s3_mde_vs_sd")

    # S4: power of H2 and H3 for a 10% difference, by SD and correlation, per effect pattern
    seq = LinearSegmentedColormap.from_list("seq", ["#f4f8fe", "#1757ac"])
    pats = list(PATTERNS["H2"])
    fig, axes = plt.subplots(2, len(pats), figsize=(7.16, 3.9), sharex=True, sharey=True)
    heat = jb[["hypothesis", "pattern", "pattern_vector", "sd_item_contrast", "rho", "min_eigenvalue", "power_at_10pct"]]
    for r, hyp in enumerate(("H2", "H3")):
        for c, pname in enumerate(pats):
            ax = axes[r, c]
            g = heat[(heat["hypothesis"] == hyp) & (heat["pattern"] == pname)]
            m = g.pivot(index="sd_item_contrast", columns="rho", values="power_at_10pct").reindex(SD_GRID)[list(RHO_GRID)]
            ax.imshow(m.to_numpy(), cmap=seq, vmin=0, vmax=1, aspect="auto")
            for i in range(m.shape[0]):
                for j in range(m.shape[1]):
                    v = m.iat[i, j]
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.5,
                            color="white" if v > .6 else A.INK)
            vec = g["pattern_vector"].iloc[0]
            ax.set_title(f"{hyp}, {pname} {vec}", fontsize=7)
            ax.set_xticks(range(len(RHO_GRID)), [f"{v:g}" for v in RHO_GRID])
            ax.set_yticks(range(len(SD_GRID)), [f"{v:g}" for v in SD_GRID])
            ax.tick_params(length=0)
            for sp in ax.spines.values():
                sp.set_visible(False)
            if r == 1:
                ax.set_xlabel("correlation ρ between contrasts")
            if c == 0:
                ax.set_ylabel("item-level SD")
    fig.suptitle("Power at α = .05/3 for a 10% energy difference (80 items per dataset)", y=1.0)
    fig.tight_layout()
    names += _save(fig, "figure_s4_power_heatmap")
    heat.to_csv(OUT / "figure_s4_power_heatmap.csv", index=False)

    # S5: H1 MDE when fewer BugsInPy or PROMISE items are eligible
    s5 = sample_size_mde(pv)
    style = {"pilot projected SD": projected, "pilot observed SD": observed, "assumed σ = 0.25": (grey[0.25], "-"),
             "assumed σ = 0.50": (grey[0.50], "-"), "assumed σ = 1.00": (grey[1.00], "-")}
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.6), sharey=True)
    for ax, (panel, mark) in zip(axes, (("BugsInPy", (96, 125, 160)), ("PROMISE", (617,)))):
        for name, (col, ls) in style.items():
            q = s5[(s5["varied"] == panel) & (s5["sd_scenario"] == name)]
            ax.plot(q["n_varied"], q["mde_pct_80"], c=col, ls=ls, lw=1.3 if name.startswith("pilot") else 1.1)
        for n in mark:
            ax.axvline(n, c=A.RULE, lw=.8, zorder=0)
            ax.text(n, 1.0, f"{n}", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=6.5,
                    color=A.MUTED)
        ax.set_xlabel(f"eligible {panel} items (others: " +
                      ("617 PROMISE, 160 BigCodeBench)" if panel == "BugsInPy" else "160 BigCodeBench, 160 BugsInPy)"))
        ax.grid(True, axis="y")
    axes[0].set_ylabel("MDE of H1 at 80% power, α = .05/3 (%)")
    fig.legend(handles=[Line2D([], [], c=c, ls=ls, lw=1.3, label=k) for k, (c, ls) in style.items()],
               loc="lower center", ncol=5, bbox_to_anchor=(.5, -.04))
    fig.tight_layout(rect=(0, .08, 1, .95))
    names += _save(fig, "figure_s5_sample_size_vs_mde")
    s5.to_csv(OUT / "figure_s5_sample_size_vs_mde.csv", index=False)
    return names


def _save(fig, name: str, out: Path | None = None) -> list[str]:
    out = out or OUT
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=300)
    import matplotlib.pyplot as plt
    plt.close(fig)
    return [str((out / f"{name}.pdf").relative_to(OUT.parent)), str((out / f"{name}.png").relative_to(OUT.parent))]


def latex_table(h1: pd.DataFrame, joint: pd.DataFrame, pv: pd.DataFrame) -> str:
    """Compact two-column LaTeX table: MDE (%) at 80% power, alpha = .05/3."""
    b = "bonferroni_.05/3"
    h1s = h1[(h1["alpha"] == b) & (h1["sample"] == "eligible PROMISE in pilot (617/160/160)")].set_index("sd_scenario")
    js = joint[(joint["alpha"] == b) & (joint["rho"] == 0.5)]
    lines = [r"\begin{table}[t]", r"\centering\footnotesize",
             r"\caption{Minimum detectable energy difference (\%) at 80\% power, $\alpha=.05/3$. $\sigma$: SD of the "
             r"item-level log contrast. H2, H3: correlation .5 between contrasts; same: all contrasts equal; opp.: "
             r"one of opposite sign.}",
             r"\label{tab:sensitivity}", r"\setlength{\tabcolsep}{3.5pt}",
             r"\begin{tabular}{lccccc}", r"\hline",
             r"$\sigma$ & H1 & H2 same & H2 opp. & H3 same & H3 opp. \\", r"\hline"]
    for sd in SD_GRID:
        def j(h, p):
            return js[(js["hypothesis"] == h) & (js["pattern"] == p) & (js["sd_item_contrast"] == sd)][
                "mde_pct_80"].iloc[0]
        lines.append(f"{sd:.2f} & {h1s.loc[f'common sigma = {sd:.2f}', 'mde_pct_80']:.1f} & {j('H2', 'same'):.1f} & "
                     f"{j('H2', 'opposing'):.1f} & {j('H3', 'same'):.1f} & {j('H3', 'opposing'):.1f} \\\\")
    proj = h1s.loc["pilot projected (16 combinations, 5 reps)", "mde_pct_80"]
    sds = ", ".join(f"{x:.2f}" for x in pv["sd_projected_4x4x5"])
    lines += [r"\hline", rf"\multicolumn{{6}}{{l}}{{Pilot-informed $\sigma$ ({sds}): H1 {proj:.1f}\%}} \\",
              r"\hline", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    cell, item, df = pilot_contrasts()
    pv = pilot_variance(cell, item, df, rng)
    item.to_csv(OUT / "pilot_item_level_contrasts.csv", index=False)
    pv.to_csv(OUT / "pilot_variance.csv", index=False)
    design_counts().to_csv(OUT / "design_call_counts.csv", index=False)
    h1 = h1_table(pv)
    h1.to_csv(OUT / "h1_sensitivity.csv", index=False)
    joint = joint_table()
    joint.to_csv(OUT / "joint_sensitivity.csv", index=False)
    individual_table(pv, cell).to_csv(OUT / "individual_contrasts.csv", index=False)
    holm_table(rng).to_csv(OUT / "holm_simulation.csv", index=False)
    verification_table(rng).to_csv(OUT / "wald_verification.csv", index=False)
    clus, clus_info = clustering_table(item, pv, rng)
    clus.to_csv(OUT / "bugsinpy_clustering.csv", index=False)
    h1_clustered(pv, clus).to_csv(OUT / "h1_clustered.csv", index=False)
    practical_table(df).to_csv(OUT / "practical_significance.csv", index=False)
    ratio_kinds(df).to_csv(OUT / "pilot_ratio_kinds.csv", index=False)
    (OUT / "table_sensitivity.tex").write_text(latex_table(h1, joint, pv))
    figs = figures(item, pv, joint, h1)
    summary = {"seed": SEED, "bootstrap_resamples": N_BOOT, "alphas": ALPHAS, "sd_grid": SD_GRID, "rho_grid": RHO_GRID,
               "pilot_calls": int(len(df)), "item_contrasts_match_package": True, "clustering": clus_info,
               "figures": figs}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print(pv[["dataset", "sd_observed", "sd_boot_ci_low", "sd_boot_ci_high", "sd_projected_4x4x5"]].round(4)
          .to_string(index=False))


if __name__ == "__main__":
    main()
