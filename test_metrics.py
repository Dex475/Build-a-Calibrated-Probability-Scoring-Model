import numpy as np
import pytest

from calibration.metrics import (bayes_threshold, expected_calibration_error, expected_cost,
                                 reliability_curve)


def test_perfectly_calibrated_scores_have_near_zero_ece():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 200_000)
    y = rng.uniform(0, 1, p.size) < p          # outcomes drawn with exactly probability p
    assert expected_calibration_error(y, p) < 0.01


def test_overconfident_constant_prediction():
    y = np.array([1, 0] * 50)                    # 50% positives
    assert expected_calibration_error(y, np.full(100, 0.9)) == pytest.approx(0.4)


def test_probability_of_exactly_one_is_binned():
    mean_pred, observed, counts = reliability_curve([1, 1, 0], [1.0, 1.0, 0.0], n_bins=10)
    assert counts.sum() == 3 and mean_pred[-1] == 1.0 and observed[-1] == 1.0


@pytest.mark.parametrize("strategy", ["uniform", "quantile"])
def test_bin_counts_cover_every_sample(strategy):
    p = np.random.default_rng(1).uniform(size=1000)
    _, _, counts = reliability_curve(np.zeros(1000), p, 10, strategy)
    assert counts.sum() == 1000


def test_invalid_strategy_raises():
    with pytest.raises(ValueError):
        reliability_curve([0, 1], [0.2, 0.8], strategy="nope")


def test_bayes_threshold_and_cost():
    assert bayes_threshold(1, 5) == pytest.approx(1 / 6)
    # one FP (cost 1) and one FN (cost 5) out of 4 cases
    assert expected_cost([1, 1, 0, 0], [0.9, 0.1, 0.9, 0.1], 0.5, 1, 5) == pytest.approx(6 / 4)
