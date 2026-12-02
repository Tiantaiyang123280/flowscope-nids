import numpy as np
from flowscope.duplicate_weighting import duplicate_weights


def test_density_weighting_preserves_class_mass_and_reduces_duplicate_influence():
    y=np.array([0,0,0,1,1]);groups=np.array([10,10,11,12,13])
    control=duplicate_weights(y,groups,.5,0)
    weighted=duplicate_weights(y,groups,.5,1)
    for c in [0,1]:np.testing.assert_allclose(weighted[y==c].sum(),control[y==c].sum())
    assert weighted[0]==weighted[1] and weighted[0]<weighted[2]
    np.testing.assert_allclose(weighted.mean(),1.)
