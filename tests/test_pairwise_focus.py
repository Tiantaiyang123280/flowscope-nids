import numpy as np
from scipy.special import softmax
from flowscope.pairwise_focus import couple, redistribute


def test_consistent_pair_odds_recover_class_distribution_and_preserve_other_mass():
    probabilities = np.array([[.1, .3, .6], [.5, .4, .1]])
    pairs = [(0, 1), (0, 2), (1, 2)]
    binary = [probabilities[:, [i, j]] / probabilities[:, [i, j]].sum(axis=1, keepdims=True) for i, j in pairs]
    counts = [np.array([10, 10])] * 3
    recovered = couple(binary, pairs, counts, counts, 0, 3)
    np.testing.assert_allclose(recovered, probabilities)
    base = np.array([[.2, .1, .3, .4], [.1, .2, .4, .3]])
    output = redistribute(base, recovered, [1, 2, 3], .5)
    np.testing.assert_array_equal(output[:, 0], base[:, 0])
    np.testing.assert_allclose(output.sum(axis=1), 1)
