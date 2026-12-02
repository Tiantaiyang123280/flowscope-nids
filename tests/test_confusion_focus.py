import joblib
import numpy as np
import pandas as pd
import pytest

from flowscope.confusion_focus import BootstrapExpert, bootstrap_indices, combine, targets_for_counts
from sklearn.preprocessing import FunctionTransformer
from sklearn.tree import DecisionTreeClassifier


def test_per_class_bootstrap_and_partial_balance():
    y = np.repeat(np.arange(3), [9, 36, 81])
    np.testing.assert_array_equal(targets_for_counts([9, 36, 81], .5), [9, 18, 27])
    targets = targets_for_counts([9, 36, 81], 1)
    indices = bootstrap_indices(y, targets, 42)
    np.testing.assert_array_equal(np.bincount(y[indices]), [9, 9, 9])
    np.testing.assert_array_equal(indices, bootstrap_indices(y, targets, 42))
    with pytest.raises(ValueError):
        targets_for_counts([0, 3], 1)


def test_conditional_prior_correction_preserves_other_classes_and_mass():
    p = np.array([[.1, .2, .3, .4], [.3, .1, .2, .4]])
    q = np.array([[.25, .75], [.6, .4]])
    actual = combine(p, q, [1, 3], np.array([.8, .2]), np.array([.5, .5]), 1, .5)
    np.testing.assert_array_equal(actual[:, [0, 2]], p[:, [0, 2]])
    np.testing.assert_allclose(actual[:, [1, 3]].sum(axis=1), p[:, [1, 3]].sum(axis=1))
    np.testing.assert_allclose(actual.sum(axis=1), 1)
    corrected = q * [1.6, .4]
    corrected /= corrected.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(actual[:, [1, 3]], .5 * p[:, [1, 3]] + .5 * p[:, [1, 3]].sum(axis=1, keepdims=True) * corrected)
