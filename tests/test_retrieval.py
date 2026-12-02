import numpy as np
from flowscope.retrieval import excluded_candidate_positions


def test_training_batch_is_removed_from_fixed_retrieval_pool():
    pool=np.array([3,9,11,17]);batch=np.array([1,3,17,21])
    retained=pool[excluded_candidate_positions(pool,batch)]
    np.testing.assert_array_equal(retained,[9,11])
    assert not set(retained)&set(batch)
