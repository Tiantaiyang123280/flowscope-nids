import numpy as np
from flowscope.conditional_svc_focus import conditional_distribution


def test_star_odds_coupling_and_prior_correction_are_query_independent():
    probabilities=[np.array([[.2,.8],[.6,.4]]),np.array([[.1,.9],[.4,.6]])]
    counts=[np.array([10,80]),np.array([10,90])]
    q=conditional_distribution(probabilities,counts,0)
    expected=np.array([[.25,1/9,1],[1.5,2/3,1]])
    expected/=expected.sum(axis=1,keepdims=True)
    np.testing.assert_allclose(q,expected)
    np.testing.assert_array_equal(q[:1],conditional_distribution([p[:1] for p in probabilities],counts,0))
    corrected=conditional_distribution(probabilities,counts,.5)
    assert np.all(corrected[:,:2].sum(axis=1)>q[:,:2].sum(axis=1))
