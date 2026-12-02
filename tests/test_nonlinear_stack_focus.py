import numpy as np
from flowscope.nonlinear_stack_focus import meta_features


def test_oof_meta_representations_preserve_raw_order_and_have_finite_scores():
    raw=np.arange(8,dtype=float).reshape(2,4);p=np.zeros((2,3,10));p[:,:,0]=1
    both=meta_features('raw_scores',raw,p)
    np.testing.assert_array_equal(both[:,:4],raw)
    assert both.shape==(2,34) and np.isfinite(both).all()
    np.testing.assert_array_equal(meta_features('raw',raw,None),raw)
    assert meta_features('scores',None,p).shape==(2,30)
