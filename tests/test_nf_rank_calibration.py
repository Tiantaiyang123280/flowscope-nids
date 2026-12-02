import numpy as np
import pytest
from flowscope.nf_cic2018_rank_calibration import empirical_percentile


def test_whole_graph_percentile_ties_order_replication_and_monotone_rescaling():
    scores = np.array([.2, .2, .9, .1], dtype=np.float32)
    expected = np.array([.75, .75, 1., .25], dtype=np.float32)
    np.testing.assert_array_equal(empirical_percentile(scores), expected)
    np.testing.assert_array_equal(empirical_percentile(scores[::-1]), expected[::-1])
    np.testing.assert_array_equal(empirical_percentile(np.tile(scores, 3)), np.tile(expected, 3))
    np.testing.assert_array_equal(empirical_percentile(scores*3+7), expected)
    # Calibrating independent sub-batches does change the context, which is forbidden.
    assert not np.array_equal(empirical_percentile(scores[:2]), expected[:2])
    with pytest.raises(ValueError):
        empirical_percentile([])
    with pytest.raises(ValueError):
        empirical_percentile([np.nan])
