import numpy as np
from flowscope.weak_loss_focus import loss_and_gradient


def test_soft_f1_gradient_matches_central_finite_differences():
    rng = np.random.default_rng(42)
    raw = rng.normal(size=(8, 3))
    y = np.array([0, 1, 2, 0, 1, 2, 0, 1])
    weights = np.array([1, 2, .5, 1, 2, .5, 1, 2])
    for strength in [0., 1.]:
        loss, grad, curvature = loss_and_gradient(raw, y, weights, [1, 2], strength)
        assert np.isfinite(loss) and (curvature > 0).all()
        numerical = np.zeros_like(raw)
        epsilon = 1e-5
        for i in range(len(raw)):
            for j in range(3):
                high = raw.copy(); high[i, j] += epsilon
                low = raw.copy(); low[i, j] -= epsilon
                numerical[i, j] = (loss_and_gradient(high, y, weights, [1, 2], strength)[0]
                    - loss_and_gradient(low, y, weights, [1, 2], strength)[0]) / (2 * epsilon)
        np.testing.assert_allclose(grad / len(raw), numerical, atol=1e-9, rtol=1e-7)
