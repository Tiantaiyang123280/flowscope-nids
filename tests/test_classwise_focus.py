import numpy as np
from flowscope.classwise_focus import fuse


def test_class_weights_mix_columns_then_normalize_and_do_not_depend_on_other_queries():
    p = [np.array([[.8, .2], [.3, .7]]), np.array([[.4, .6], [.2, .8]])]
    w = np.array([[1., .25], [0., .75]])
    q = fuse(p, w)
    expected = np.array([[.8, .5], [.3, .775]])
    expected /= expected.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(q, expected)
    np.testing.assert_array_equal(q[:1], fuse([x[:1] for x in p], w))
