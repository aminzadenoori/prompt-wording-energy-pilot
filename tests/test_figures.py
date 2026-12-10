import numpy as np
import pandas as pd
import pytest

import analyze_results as A
import pilot_figures as P


def _labels(ticks, percent):
    A.plot_style()
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    ax.plot([min(ticks), max(ticks)], [0, 1])
    A.ratio_axis(ax, ticks, percent=percent)
    fig.canvas.draw()
    out = [t.get_text() for t in ax.get_xticklabels()]
    plt.close(fig)
    return out


def test_ratio_axis_labels_percent_change_and_multiples():
    assert _labels([.5, 1, 2], percent=True) == ["-50%", "0", "+100%"]
    assert _labels([1 / 16, 1 / 4, 1, 4, 16], percent=False) == ["1/16", "1/4", "1", "4", "16"]


def test_tradeoff_point_estimates_match_table4_and_lie_inside_their_intervals(monkeypatch):
    monkeypatch.setattr(A, "N_BOOT", 40)
    t = P.tradeoff_table()
    t4 = pd.read_csv(A.OUT / "table4_contrasts.csv")
    m = t.merge(t4, on=["dataset", "model_key", "pair"])
    assert len(m) == len(A.DATASETS) * len(A.MODELS) * 2
    assert np.allclose(m["energy_ratio"], m["ratio_exp_mean_d"])
    assert np.allclose(m["effectiveness_diff"], m["effectiveness_B_minus_A"])
    assert (m["energy_ratio_ci_low"] <= m["energy_ratio"]).all() and (m["energy_ratio"] <= m["energy_ratio_ci_high"]).all()
    assert (m["effectiveness_diff_ci_low"] <= m["effectiveness_diff_ci_high"]).all()


def test_output_validity_categories_cover_every_scored_call_once():
    o = P.outcomes()
    assert set(o["category"]) <= {"valid", "recoverable", "invalid"}
    assert (o[o["category"] == "recoverable"]["dataset"] == "promise").all()      # the relaxed rule is PROMISE-only
    assert (o.groupby(["dataset", "model_key", "formulation"]).size() == 30 * 2 * 2).all()   # items x pairs x reps


def test_reference_blocks_have_five_positions(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "OUTF", tmp_path)
    A.plot_style()
    import matplotlib.pyplot as plt
    P.b2(plt)
    d = pd.read_csv(tmp_path / "b2_reference_block_durations.csv")
    sizes = d.groupby(["model_key", "session_id", "boundary", "attempt"])["position"].apply(sorted)
    assert all(s == [1, 2, 3, 4, 5] for s in sizes)


def test_catalogue_refuses_a_missing_figure(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "DOC", tmp_path / "FIGURES.md")
    monkeypatch.setattr(P, "CATALOGUE", [("X", [("Z1", "results/analysis/figures/does_not_exist",
                                                  "results/analysis/item_contrasts.csv", "status", "caption")])])
    with pytest.raises(FileNotFoundError):
        P.write_catalogue()
    assert not (tmp_path / "FIGURES.md").exists()



def test_promise_f1_relaxed_rule_matches_the_registered_effectiveness():
    t = P.promise_f1_by_rule()
    assert len(t) == len(A.MODELS) * 2 * 2 * 2          # model x pair x wording x repetition
    _, agg = A.effectiveness()
    reg = agg[agg["dataset"] == "promise"].set_index(["model_key", "pair", "formulation"])["effectiveness"]
    mean = t.groupby(["model_key", "pair", "formulation"])[["macro_f1_relaxed", "macro_f1_strict"]].mean()
    assert np.allclose(mean["macro_f1_relaxed"], reg.loc[mean.index])
    same = t["n_label_with_extra_text"] == 0             # no answer needs the relaxed rule: both rules agree
    assert same.any() and np.allclose(t.loc[same, "macro_f1_strict"], t.loc[same, "macro_f1_relaxed"])
    assert (t.loc[~same, "macro_f1_strict"] != t.loc[~same, "macro_f1_relaxed"]).all()


def test_measurement_diagnostics_count_every_attempt_once():
    d = P.measurement_diagnostics()
    assert len(d) == len(A.DATASETS) * len(A.MODELS)
    assert (d["final_calls"] == 240).all()
    assert (d["attempts"] == d["final_calls"] + d["failed_attempts"]).all()
    assert (d["retried_calls"] <= d["failed_attempts"]).all()
    assert (d["calls_without_valid_energy"] == 0).all()
    assert (d["final_calls_without_periodic_sample"] <= d["final_calls"]).all()
    assert d["failed_attempts"].sum() == 15 and d["zero_gpu_attempts"].sum() >= d["failed_attempts"].sum()
