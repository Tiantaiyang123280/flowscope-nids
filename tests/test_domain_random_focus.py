import numpy as np
import pandas as pd
from flowscope.domain_random_focus import augment


def test_time_scaling_preserves_payload_rates_and_ttl_hops():
    n=8;frame=pd.DataFrame({'sttl':[31,254,62,63,127,0,np.nan,252],'dttl':[29,252,60,61,125,0,np.nan,250],'id':np.arange(n),
        **{c:np.full(n,2.) for c in ['dur','tcprtt','synack','ackdat','sinpkt','dinpkt','sjit','djit','rate','sload','dload','sbytes']}})
    frame['attack_cat']='Normal';out,scale=augment(frame,True,42)
    np.testing.assert_array_equal(out.id,frame.id);np.testing.assert_array_equal(out.attack_cat,frame.attack_cat);np.testing.assert_array_equal(out.sbytes,frame.sbytes)
    np.testing.assert_allclose(out.rate*out.dur,frame.rate*frame.dur)
    np.testing.assert_allclose(out.synack/out.tcprtt,frame.synack/frame.tcprtt)
    for c in ['sttl','dttl']:
        for before,after in zip(frame[c],out[c]):
            if np.isfinite(before) and before>0:
                candidates=np.array([32,64,128,255]);a=candidates[candidates>=before][0]-before;b=candidates[candidates>=after][0]-after
                assert a==b and 1<=after<=255
    assert np.isfinite(scale).all() and (scale>=1/128).all() and (scale<=128).all()
