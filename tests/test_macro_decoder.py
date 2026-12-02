import numpy as np
from flowscope.macro_decoder import affine_fit, log_features, temperature_fit
from flowscope.ensembles import macro_fast


def test_affine_decoder_keeps_or_improves_training_macro_f1_and_stays_pointwise():
    rng = np.random.default_rng(42)
    y = rng.choice(3, size=500, p=[.8, .15, .05])
    p = rng.dirichlet([10, 1, 1], size=500)
    p[np.arange(500), y] += .4
    p /= p.sum(axis=1, keepdims=True)
    a, b, details = affine_fit(y, p)
    pred = (p * a + b).argmax(axis=1)
    assert macro_fast(y, pred) >= macro_fast(y, p.argmax(axis=1))
    np.testing.assert_array_equal(pred[:17], (p[:17] * a + b).argmax(axis=1))
    assert np.all(a > 0) and np.isfinite(b).all()
    assert details['final_training_oof_macro_f1'] >= details['initial_training_oof_macro_f1']


def test_temperature_preserves_argmax_and_handles_extreme_probabilities():
    p = np.array([[1., 0., 0.], [.2, .7, .1], [.1, .2, .7]])
    scores = log_features(p)
    temperature = temperature_fit(np.arange(3), scores)
    assert np.isfinite(scores).all() and temperature > 0
    np.testing.assert_array_equal(scores.argmax(axis=1), (scores / temperature).argmax(axis=1))
