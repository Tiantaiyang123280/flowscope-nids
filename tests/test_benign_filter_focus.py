import numpy as np
from flowscope.benign_filter_focus import select_features, fitted_statistics


def test_ranked_decorrelation_filters_then_backfills_without_duplicates():
    scores = np.array([5., 4., 3., 2., 1.])
    variance = np.ones(5)
    variance[4] = 0
    correlation = np.eye(5)
    correlation[0, 1] = correlation[1, 0] = .95
    np.testing.assert_array_equal(select_features(scores, variance, correlation, 2, False), [0, 1])
    np.testing.assert_array_equal(select_features(scores, variance, correlation, 2, True), [0, 2])
    np.testing.assert_array_equal(select_features(scores, variance, correlation, 4, True), [0, 2, 3, 1])


def test_benign_anchor_matches_hand_computed_class_means_with_constant_feature():
    x = np.column_stack([np.arange(10, dtype=float), np.ones(10)])
    score, variance, correlation = fitted_statistics(x, np.arange(10))
    np.testing.assert_allclose(score, [45., 0.])
    assert variance[1] == 0 and np.isfinite(correlation).all()
