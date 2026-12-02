import numpy as np
from flowscope.weak_thresholds import coordinate_fit
from flowscope.ensembles import macro_fast


def test_coordinate_breakpoints_preserve_ties_and_keep_unselected_biases_zero():
    p = np.array([[.65, .25, .1], [.65, .25, .1], [.5, .4, .1], [.4, .5, .1], [.1, .1, .8]])
    y = np.array([0, 1, 1, 1, 2])
    bias, details = coordinate_fit(y, p, [1], 0, rounds=2)
    pred = (np.log(p) + bias).argmax(axis=1)
    assert pred[0] == pred[1]
    assert bias[0] == bias[2] == 0
    assert abs(bias[1]) <= 2
    assert macro_fast(y, pred) >= macro_fast(y, p.argmax(axis=1))
    assert details['final_training_oof_macro_f1'] >= details['initial_training_oof_macro_f1']
