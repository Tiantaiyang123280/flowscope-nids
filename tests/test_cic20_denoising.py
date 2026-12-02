import joblib
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from flowscope.nf_cic2018_denoising import NormalDenoisingModel, network, reconstruction_errors
from flowscope.denoising_stable import StableNormalDenoisingModel


def test_reconstruction_score_math_and_saved_bundle(tmp_path):
    model = network(2, 16)
    state = {k: np.zeros_like(v.detach().numpy()) for k, v in model.state_dict().items()}
    scaler = StandardScaler().fit(np.array([[-1., 0.], [1., 2.]], dtype=np.float32))
    bundle = NormalDenoisingModel(state, 16, None, scaler, np.array([1., 2.], dtype=np.float32), ['a', 'b'], 'raw')
    x = np.array([[0., 1.], [1., 3.], [-4., -5.]], dtype=np.float32)
    expected = np.mean(scaler.transform(x)**2/np.array([1., 2.]), axis=1)
    np.testing.assert_allclose(bundle.scores(x), expected, rtol=0, atol=1e-7)
    assert hasattr(bundle, '_cached_model')
    destination = tmp_path/'normal-reconstruction.joblib'
    joblib.dump(bundle, destination)
    restored = joblib.load(destination)
    assert '_cached_model' not in restored.__dict__
    np.testing.assert_array_equal(restored.scores(x), bundle.scores(x))


def test_reconstruction_query_order_and_padded_last_batch():
    torch.set_num_threads(4)
    torch.manual_seed(42)
    model = network(3, 16)
    x = np.random.default_rng(2026).normal(size=(2051, 3)).astype(np.float32)
    errors = reconstruction_errors(model, x)
    reverse = reconstruction_errors(model, x[::-1].copy())[::-1]
    np.testing.assert_allclose(errors, reverse, atol=1e-6, rtol=1e-6)
    np.testing.assert_array_equal(errors[:3], reconstruction_errors(model, x[:3]))


def test_canonical_reconstruction_layout_preserves_frozen_scores():
    torch.manual_seed(2026)
    model = network(49, 16)
    x = np.random.default_rng(42).normal(size=(2301, 49)).astype(np.float32)
    scaler = StandardScaler().fit(x)
    bundle = StableNormalDenoisingModel({k:v.detach().numpy().copy() for k,v in model.state_dict().items()},
        16, None, scaler, np.ones(49, dtype=np.float32), list(map(str, range(49))), 'raw')
    np.testing.assert_array_equal(bundle.scores(np.ascontiguousarray(x)), bundle.scores(np.asfortranarray(x)))
