import numpy as np
from flowscope.prior_robust import stress_scores,PRIORS

def test_perfect_predictions_remain_perfect_under_predeclared_prior_changes():
    y=np.tile(np.arange(10),3)
    scores=stress_scores(y,y)
    assert [r['synthetic_normal_prior'] for r in scores]==PRIORS
    assert all(abs(r['macro_f1']-1)<1e-12 for r in scores)
