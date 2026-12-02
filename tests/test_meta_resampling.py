import numpy as np
import pytest
from flowscope.meta_resampling import target_counts,resample_training


def test_latent_resampling_preserves_originals_and_uses_only_requested_classes():
    rng=np.random.default_rng(2026)
    y=np.repeat(np.arange(10),[100,20,18,40,60,35,80,30,12,8])
    x=rng.normal(size=(len(y),30)).astype(np.float32)
    original=x.copy();labels=y.copy()
    assert target_counts(y)=={1:50,2:50,3:50,5:50}
    for method in ['none','random','borderline']:
        a,b,metadata=resample_training(x,y,method)
        np.testing.assert_array_equal(a[:len(y)],x);np.testing.assert_array_equal(b[:len(y)],y)
        assert metadata['original_rows']==len(y)
        if method!='none':assert np.bincount(b,minlength=10).tolist()==[100,50,50,50,60,50,80,30,12,8]
        assert all(0<=j<len(y) for rows in metadata['danger_training_indices'].values() for j in rows)
    np.testing.assert_array_equal(x,original);np.testing.assert_array_equal(y,labels)


def test_unknown_sampler_rejected():
    with pytest.raises(ValueError):resample_training(np.ones((20,30)),np.arange(20)%2,'unknown')
