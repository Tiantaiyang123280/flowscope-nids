import numpy as np
from flowscope.nf_cic2018_graph_moments import graph_profiles, representation


def test_directed_mean_standard_deviation_degree_and_replication_invariance():
    src = np.array([0, 0, 1])
    dst = np.array([1, 1, 0])
    x = np.array([[1, 2], [3, 4], [5, 6]], dtype=np.float32)
    actual = graph_profiles(src, dst, x, 2)
    np.testing.assert_allclose(actual[0, :8], [2, 3, 5, 6, 1, 1, 0, 0])
    np.testing.assert_allclose(actual[1, :8], [5, 6, 2, 3, 0, 0, 1, 1])
    np.testing.assert_allclose(actual[:, 8:], np.log1p(1000000 * np.array([[2, 1], [1, 2]]) / 3), rtol=1e-6)
    doubled = graph_profiles(np.tile(src, 2), np.tile(dst, 2), np.tile(x, (2, 1)), 2)
    np.testing.assert_array_equal(doubled, actual)
    assert representation(actual, src, dst, x, 'mean_flow').shape == (3, 10)
    assert representation(actual, src, dst, x, 'moments_degree_flow').shape == (3, 22)
