import numpy as np

import exploratory_analysis as X


def test_holm_matches_hand_computation():
    # p = [0.01, 0.04, 0.03] -> sorted 0.01*3=0.03, 0.03*2=0.06, 0.04*1=0.04 -> monotone 0.06
    assert np.allclose(X.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_holm_caps_at_one():
    assert X.holm([0.6, 0.7]) == [1.0, 1.0]


def test_cliffs_delta_extremes_and_ties():
    assert X.cliffs_delta([3, 4], [1, 2]) == 1.0
    assert X.cliffs_delta([1, 2], [3, 4]) == -1.0
    assert X.cliffs_delta([1, 2], [1, 2]) == 0.0
