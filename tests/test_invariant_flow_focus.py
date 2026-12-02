import numpy as np
import pandas as pd
from flowscope.invariant_flow_focus import invariant_features


def test_ttl_initial_value_equivalence_and_invalid_values():
    raw=['sttl','dttl','ct_state_ttl','sbytes','dbytes','spkts','dpkts','sloss','dloss','synack','tcprtt','swin','dwin','sjit','djit','sinpkt','dinpkt','smean','dmean','sload','dload','ct_dst_src_ltm','ct_src_ltm','ct_dst_ltm','ackdat','stcpb','dtcpb']
    frame=pd.DataFrame({c:np.ones(5) for c in raw});frame['sttl']=[31,254,62,0,np.nan];frame['dttl']=[29,252,60,0,256]
    actual=invariant_features(frame,raw,'hops')
    np.testing.assert_equal(actual.fe_source_hops.to_numpy(),[1,1,2,np.nan,np.nan])
    np.testing.assert_equal(actual.fe_destination_hops.to_numpy(),[3,3,4,np.nan,np.nan])
    np.testing.assert_equal(actual.fe_source_ttl_observed.to_numpy(),[1,1,1,0,0])
    assert not {'sttl','dttl','ct_state_ttl','fe_ttl_gap'}.intersection(actual.columns)
    relative=invariant_features(frame,raw,'hops_relative')
    assert not {'tcprtt','synack','ackdat'}.intersection(relative.columns) and 'fe_synack_fraction' in relative
    pd.testing.assert_frame_equal(invariant_features(frame.iloc[::-1],raw,'hops'),actual.iloc[::-1])
