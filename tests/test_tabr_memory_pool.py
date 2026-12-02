import numpy as np
import pandas as pd
import pytest
from flowscope.tabr_memory_focus import memory_positions
from flowscope.retrieval import excluded_candidate_positions


def test_memory_keeps_label_conflicts_and_stable_first_representatives():
    frame = pd.DataFrame({'id': [11, 12, 13, 14, 15, 16], 'dur': [1, 1, 1, 2, np.nan, np.nan],
                          'proto': ['tcp', 'tcp', 'tcp', 'udp', 'tcp', 'tcp'],
                          'attack_cat': ['Normal', 'Normal', 'Analysis', 'DoS', 'Normal', 'Normal']})
    original = frame.copy(deep=True)
    np.testing.assert_array_equal(memory_positions(frame, ['dur', 'proto'], 'full'), [0, 1, 2, 3, 4, 5])
    np.testing.assert_array_equal(memory_positions(frame, ['dur', 'proto'], 'feature_label_unique'), [0, 2, 3, 4])
    pd.testing.assert_frame_equal(frame, original)
    with pytest.raises(ValueError): memory_positions(frame, ['dur', 'proto'], 'unknown')


def test_self_exclusion_covers_full_and_nonconsecutive_memory_pools():
    for pool in [np.arange(7), np.array([0, 2, 4, 6])]:
        query = np.array([2, 3, 6])
        kept = pool[excluded_candidate_positions(pool, query)]
        assert set(kept).isdisjoint(query)
        np.testing.assert_array_equal(kept, [i for i in pool if i not in set(query)])
