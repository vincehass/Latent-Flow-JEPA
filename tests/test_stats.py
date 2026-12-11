import numpy as np
import pytest

from latentflow.stats.aggregate import (holm, iqm, paired_difference_ci, ratio_ci,
                                        stratified_bootstrap_ci, welch_t)


def test_iqm_drops_outer_quartiles():
    x = np.array([0, 1, 2, 3, 4, 5, 6, 100.0])
    assert iqm(x) == pytest.approx(np.mean([2, 3, 4, 5]))


def test_bootstrap_ci_contains_point_and_is_deterministic():
    x = np.linspace(0.5, 0.9, 10)
    p1 = stratified_bootstrap_ci(x, n_boot=2000, seed=1)
    p2 = stratified_bootstrap_ci(x, n_boot=2000, seed=1)
    assert p1 == p2
    assert p1[1] <= p1[0] <= p1[2]


def test_stratified_resamples_within_tasks():
    # constant within each task -> every bootstrap sample has the same pooled IQM
    point, lo, hi = stratified_bootstrap_ci({"a": [1.0] * 10, "b": [2.0] * 10}, n_boot=500)
    assert lo == pytest.approx(point) and hi == pytest.approx(point)


def test_paired_difference_requires_same_seeds():
    with pytest.raises(ValueError):
        paired_difference_ci([1, 2, 3], [1, 2])


def test_ratio_ci():
    point, lo, hi = ratio_ci([2.0] * 10, [1.0] * 10, n_boot=200)
    assert point == pytest.approx(2.0) and lo == pytest.approx(2.0) and hi == pytest.approx(2.0)


def test_holm_matches_hand_computation():
    adj, rej = holm([0.01, 0.04, 0.03])
    assert adj.tolist() == pytest.approx([0.03, 0.06, 0.06])
    assert rej.tolist() == [True, False, False]


def test_welch_symmetric():
    t1, p1 = welch_t([1, 2, 3, 4], [2, 3, 4, 6])
    t2, p2 = welch_t([2, 3, 4, 6], [1, 2, 3, 4])
    assert t1 == pytest.approx(-t2) and p1 == pytest.approx(p2)
