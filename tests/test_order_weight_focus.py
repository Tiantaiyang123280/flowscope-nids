import numpy as np
from flowscope.order_weight_focus import position_weights


def test_rank_weighting_preserves_each_class_mass_and_input_permutation():
    y=np.repeat(np.arange(10),np.arange(2,12));ids=np.arange(len(y))+1
    uniform=position_weights(ids,y,False);recent=position_weights(ids,y,True)
    for c in range(10):
        mask=y==c
        np.testing.assert_allclose(recent[mask].sum(),uniform[mask].sum(),atol=1e-12)
        np.testing.assert_allclose(recent[mask][-1]/recent[mask][0],4,atol=1e-12)
    permutation=np.random.default_rng(12).permutation(len(y))
    np.testing.assert_allclose(position_weights(ids[permutation],y[permutation],True),recent[permutation])
