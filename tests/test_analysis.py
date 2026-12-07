import math

import numpy as np
import pandas as pd
import pytest

import analyze_results as AR
import run_experiment as RE


def test_kwh_to_joule_conversion_consistent():
    assert AR.kwh_to_j(1) == 3_600_000
    assert RE.KWH_TO_J == AR.KWH_TO_J
    assert AR.kwh_to_j(2.5e-5) == pytest.approx(90.0)


def test_d_value():
    # d = mean(log E_B) - mean(log E_A); ratio exp(d) is the geometric-mean ratio
    assert AR.d_value([100, 100], [110, 110]) == pytest.approx(math.log(1.1))
    assert AR.d_value([100, 400], [200, 200]) == pytest.approx(math.log(200) - math.log(200))
    assert math.exp(AR.d_value([1, 4], [2, 8])) == pytest.approx(2.0)


def test_cv():
    assert AR.cv([10, 10]) == 0
    assert AR.cv([10]) != AR.cv([10])           # NaN when undefined
    assert AR.cv([9, 11]) == pytest.approx(100 * np.std([9, 11], ddof=1) / 10)
    assert AR.cv([10, 0, float("nan"), 12]) == pytest.approx(AR.cv([10, 12]))


def test_fit_adjusted_rules():
    rng = np.random.default_rng(0)
    din = rng.integers(-5, 5, 20).astype(float)
    dout = rng.normal(0, 30, 20)
    d = 0.05 + 0.01 * din + 0.002 * dout
    a, why, coef = AR.fit_adjusted(d, din, dout)
    assert why == "ok" and a == pytest.approx(0.05) and coef["b_delta_input"] == pytest.approx(0.01)
    a, why, _ = AR.fit_adjusted(d, np.zeros(20), dout)          # identically zero predictor -> omitted
    assert why == "ok" and "b_delta_input" not in _
    a, why, _ = AR.fit_adjusted(d, np.full(20, 3.0), dout)      # constant non-zero -> non-estimable
    assert a is None and "constant non-zero" in why
    a, why, _ = AR.fit_adjusted(d[:3], din[:3], dout[:3])       # too little data
    assert a is None and "insufficient" in why
    a, why, _ = AR.fit_adjusted(d, din, 2 * din)                # collinear -> rank deficient
    assert a is None and "rank deficient" in why


def test_macro_f1_counts_invalid_as_failure():
    gold = ["F", "F", "NF", "NF"]
    assert AR.macro_f1(["F", "F", "NF", "NF"], gold) == 1.0
    worse = AR.macro_f1(["F", "INVALID", "NF", "NF"], gold)
    assert 0 < worse < 1


def test_paired_items_requires_both_reps_both_formulations(monkeypatch):
    monkeypatch.setattr(AR, "item_strata", lambda: {})
    rows = []
    for item, eB2 in (("i1", 220.0), ("i2", float("nan"))):
        for f, base in (("A", 100.0), ("B", 200.0)):
            for rep in (1, 2):
                e = eB2 if (f == "B" and rep == 2) else base * rep
                rows.append({"dataset": "bigcodebench", "model_key": "m", "pair": "P1", "item_id": item,
                             "formulation": f, "repetition": rep, "status": "ok", "technical_failure_reason": "",
                             "total_energy_j": e, "input_tokens": 50 if f == "A" else 53, "output_tokens": 10})
    df = pd.DataFrame(rows)
    df["valid_reading"] = df["total_energy_j"].apply(AR.valid_energy)
    it = AR.paired_items(df).set_index("item_id")
    assert it.loc["i1", "complete"]
    assert it.loc["i1", "d"] == pytest.approx(np.mean(np.log([200, 220])) - np.mean(np.log([100, 200])))
    assert it.loc["i1", "delta_input"] == 3
    assert not it.loc["i2", "complete"] and "B r2" in it.loc["i2", "exclusion_reason"]
