"""Checks of the statistical calculations in sensitivity_analysis.py."""
import math

import numpy as np
import pytest
from scipy import stats

import sensitivity_analysis as S


def test_wald_power_at_zero_effect_is_alpha():
    for q in (1, 2, 3):
        assert S.wald_power(0.0, q, 0.05 / 3) == pytest.approx(0.05 / 3)


def test_univariate_mde_matches_the_normal_formula():
    # one degree of freedom: delta / SE ~= z_{1-a/2} + z_{1-b}; the far tail adds < 1e-6 here
    lam = S.noncentrality_for_power(1, 0.05 / 3, 0.80)
    z = stats.norm.ppf(1 - 0.05 / 6) + stats.norm.ppf(0.80)
    assert math.sqrt(lam) == pytest.approx(z, abs=1e-4)


def test_noncentrality_for_power_inverts_wald_power():
    for q in (1, 2, 3):
        for target in (0.8, 0.9):
            lam = S.noncentrality_for_power(q, 0.05 / 3, target)
            assert S.wald_power(lam, q, 0.05 / 3) == pytest.approx(target, abs=1e-8)


def test_noncentral_chi2_power_agrees_with_monte_carlo():
    rng = np.random.default_rng(1)
    cov = 0.02 ** 2 * S.equicorrelation(3, 0.5)
    theta = np.array([0.03, 0.03, 0.03])
    lam = S.noncentrality(theta, cov)
    est = rng.multivariate_normal(theta, cov, size=200_000)
    wald = np.einsum('ij,jk,ik->i', est, np.linalg.inv(cov), est)
    observed = np.mean(wald > stats.chi2.ppf(1 - 0.05 / 3, 3))
    assert observed == pytest.approx(S.wald_power(lam, 3, 0.05 / 3), abs=0.005)


def test_equicorrelation_must_be_positive_definite():
    assert np.allclose(S.equicorrelation(2, 0.5), [[1, 0.5], [0.5, 1]])
    with pytest.raises(ValueError):
        S.equicorrelation(3, -0.5)          # eigenvalue 1 + 2 * (-0.5) = 0


def test_correlation_helps_opposing_effects_and_hurts_same_direction_effects():
    se = 0.02
    def lam(pattern, rho):
        return S.noncentrality(0.05 * np.array(pattern), se ** 2 * S.equicorrelation(2, rho))
    assert lam([1, 1], 0.5) < lam([1, 1], 0.0)
    assert lam([1, -1], 0.5) > lam([1, -1], 0.0)
    # closed forms for q = 2: same direction 2d^2/(se^2(1+rho)); opposing 2d^2/(se^2(1-rho))
    assert lam([1, 1], 0.5) == pytest.approx(2 * 0.05 ** 2 / (se ** 2 * 1.5))
    assert lam([1, -1], 0.5) == pytest.approx(2 * 0.05 ** 2 / (se ** 2 * 0.5))


def test_mde_reaches_the_target_power():
    se, cov = 0.015, S.equicorrelation(3, 0.25)
    for pattern in ([1, 0, 0], [1, 1, 1], [1, 1, -1]):
        delta = S.mde(se, cov, pattern, 0.05 / 3, 0.9)
        lam = S.noncentrality(delta * np.array(pattern, float), se ** 2 * cov)
        assert S.wald_power(lam, 3, 0.05 / 3) == pytest.approx(0.9, abs=1e-8)


def test_standard_error_gives_each_dataset_equal_weight():
    # Delta = mean over 3 datasets of item means: Var = (1/9) sum sigma_d^2 / n_d
    se = S.contrast_se([0.2, 0.1, 0.3], [600, 160, 160])
    assert se == pytest.approx(math.sqrt((0.04 / 600 + 0.01 / 160 + 0.09 / 160) / 9))


def test_variance_components_reproduce_the_variance_of_item_means():
    rng = np.random.default_rng(3)
    items, models, pairs = 200, 4, 2
    y = (rng.normal(0, 0.2, (items, 1, 1)) + rng.normal(0, 0.3, (items, models, 1))
         + rng.normal(0, 0.1, (items, 1, pairs)) + rng.normal(0, 0.4, (items, models, pairs))
         + rng.normal(0, 1, (1, models, pairs)))                        # fixed model x pair effects
    comp = S.variance_components(y)
    implied = comp['item'] + comp['item_model'] / models + comp['item_pair'] / pairs + comp['residual'] / (models * pairs)
    assert implied == pytest.approx(y.mean(axis=(1, 2)).var(ddof=1))
    assert comp['item'] == pytest.approx(0.04, abs=0.02)
    assert comp['item_model'] == pytest.approx(0.09, abs=0.03)
    assert comp['residual'] == pytest.approx(0.16, abs=0.03)


def test_projection_to_more_pairs_and_repetitions_only_shrinks_what_averaging_can_shrink():
    comp = {'item': 0.01, 'item_model': 0.04, 'item_pair': 0.02, 'residual': 0.05}
    same = S.projected_variance(comp, rep_noise=0.02, models=4, pairs=2, reps_pilot=2, reps=2)
    assert same == pytest.approx(0.01 + 0.04 / 4 + 0.02 / 2 + 0.05 / 8)
    more = S.projected_variance(comp, rep_noise=0.02, models=4, pairs=4, reps_pilot=2, reps=5)
    assert more == pytest.approx(0.01 + 0.04 / 4 + 0.02 / 4 + (0.05 - 0.01 + 0.004) / 16)
    assert more >= comp['item'] + comp['item_model'] / 4      # the item and item-by-model parts stay


def test_design_effect_with_unequal_clusters():
    assert S.design_effect([10, 10], 0.0) == 1.0
    # m_eff = sum m^2 / sum m = (100 + 900) / 40 = 25
    assert S.design_effect([10, 30], 0.1) == pytest.approx(1 + 24 * 0.1)


def test_one_way_icc_recovers_a_known_value():
    rng = np.random.default_rng(5)
    groups = np.repeat(np.arange(300), 10)
    values = rng.normal(0, math.sqrt(0.2), 300)[groups] + rng.normal(0, math.sqrt(0.8), groups.size)
    assert S.icc_oneway(values, groups) == pytest.approx(0.2, abs=0.04)


def test_holm_power_lies_between_bonferroni_and_unadjusted_power():
    lam = [S.noncentrality_for_power(1, 0.05 / 3, 0.8), 0.0, 0.0]
    holm = S.holm_power(lam, [1, 2, 3], 0.05, 200_000, np.random.default_rng(7))[0]
    assert S.wald_power(lam[0], 1, 0.05 / 3) - 0.005 <= holm <= S.wald_power(lam[0], 1, 0.05) + 0.005


def test_relative_difference_and_log_ratio_round_trip():
    assert S.pct(math.log(1.10)) == pytest.approx(10.0)
    assert S.pct(-math.log(1.10)) == pytest.approx(-100 / 11)


def test_sample_size_mde_includes_the_pilot_observed_sd_scenario():
    import pandas as pd
    pv = pd.DataFrame({"dataset": ["promise", "bigcodebench", "bugsinpy"], "sd_observed": [0.17, 0.11, 0.28],
                       "sd_projected_4x4x5": [0.13, 0.10, 0.28]})
    t = S.sample_size_mde(pv)
    assert {"pilot observed SD", "pilot projected SD"} <= set(t["sd_scenario"])
    w = t.pivot_table(index=["varied", "n_varied"], columns="sd_scenario", values="mde_pct_80")
    assert (w["pilot observed SD"] >= w["pilot projected SD"] - 1e-12).all()
    b = w.loc["BugsInPy", "pilot observed SD"]
    assert b.is_monotonic_decreasing and b.index.min() == 30 and b.index.max() == 160
