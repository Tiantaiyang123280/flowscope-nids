import numpy as np
import pandas as pd
import pytest
from flowscope.nf_cic2018_probe_gating import probe_mask, blend


def test_short_and_remote_service_boundaries():
    frame = pd.DataFrame({
        'PROTOCOL': [6, 6, 17, 6, 6, 6, 6, 6],
        'L4_DST_PORT': [135, 443, 135, 3389, 139, 445, 135, 135],
        'IN_PKTS': [1, 2, 1, 1, 3, 0, 1, 1],
        'OUT_PKTS': [1, 2, 1, 0, 1, 1, 3, 1],
        'FLOW_DURATION_MILLISECONDS': [1, 10, 1, 10.001, 0, 0, 0, -1],
    })
    np.testing.assert_array_equal(probe_mask(frame, 'short'), [1, 1, 1, 0, 0, 0, 0, 0])
    np.testing.assert_array_equal(probe_mask(frame, 'admin'), [1, 0, 0, 1, 1, 1, 1, 1])
    np.testing.assert_array_equal(probe_mask(frame, 'short_and_admin'), [1, 0, 0, 0, 0, 0, 0, 0])
    np.testing.assert_array_equal(probe_mask(frame, 'short_or_admin'), [1, 1, 1, 1, 1, 1, 1, 1])
    np.testing.assert_array_equal(probe_mask(frame, 'none'), np.zeros(8, dtype=bool))
    with pytest.raises(ValueError):
        probe_mask(frame, 'unknown')


def test_fusion_preserves_every_off_gate_score():
    base = np.array([.1, .5, .9, np.nextafter(np.float32(.5), np.float32(1))], dtype=np.float32)
    aux = np.array([.9, .1, .4, .25], dtype=np.float32)
    mask = np.array([True, False, True, False])
    out = blend(base, aux, mask, .2)
    np.testing.assert_array_equal(out[~mask], base[~mask])
    np.testing.assert_allclose(out[mask], [.26, .8], rtol=0, atol=1e-7)
    assert out.dtype == np.float32
    np.testing.assert_array_equal(blend(base, aux, mask, 0), base)
