import numpy as np
from flowscope.normal_modes_focus import mode_weights, subclass_targets, collapse_normal


def test_normal_mode_weighting_preserves_each_original_class_mass_and_upsamples_rare_normal_modes():
    y = np.r_[np.zeros(20, dtype=int), np.repeat(np.arange(1, 10), 3)]
    modes = np.r_[np.zeros(16, dtype=int), np.ones(4, dtype=int), np.full(27, -1)]
    count = np.bincount(y, minlength=10)
    base = (len(y) / (10 * count)) ** .5
    base = base[y] / base[y].mean()
    actual = mode_weights(y, modes, components=2)
    for c in range(10):
        np.testing.assert_allclose(actual[y == c].sum(), base[y == c].sum(), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(actual[16:20] / actual[:4], 2.)
    np.testing.assert_array_equal(actual[y != 0], base[y != 0])


def test_subclass_probability_mapping_keeps_attack_order_and_normal_total():
    y = np.array([0, 1, 9, 0])
    modes = np.array([1, -1, -1, 0])
    np.testing.assert_array_equal(subclass_targets(y, modes, components=2), [1, 2, 10, 0])
    q = np.arange(1, 45, dtype=float).reshape(4, 11)
    q /= q.sum(axis=1, keepdims=True)
    p = collapse_normal(q, components=2)
    np.testing.assert_allclose(p[:, 0], q[:, :2].sum(axis=1))
    np.testing.assert_array_equal(p[:, 1:], q[:, 2:])
    np.testing.assert_allclose(p.sum(axis=1), 1)
    np.testing.assert_array_equal(collapse_normal(q[::-1], components=2), p[::-1])


def test_normal_modes_wrapper_runs_real_preprocessing_and_rejects_missing_fields():
    import pandas as pd
    import pytest
    from sklearn.dummy import DummyClassifier
    from flowscope.modeling import make_preprocessor
    from flowscope.normal_modes_focus import NormalModesBundle
    frame = pd.DataFrame({'dur': np.arange(17, dtype=float), 'proto': ['tcp'] * 17})
    prep = make_preprocessor(frame)
    estimator = DummyClassifier(strategy='prior').fit(prep.fit_transform(frame), np.arange(17))
    model = NormalModesBundle(estimator, prep, ['dur', 'proto'], 'subclass', engineered=False)
    actual = model.predict_proba(frame)
    np.testing.assert_allclose(actual[:, 0], 8 / 17)
    np.testing.assert_allclose(actual[:, 1:], 1 / 17)
    np.testing.assert_array_equal(model.predict_proba(frame.iloc[::-1]), actual[::-1])
    with pytest.raises(ValueError, match='缺少模型要求的特征列'):
        model.predict_proba(frame.drop(columns='dur'))
