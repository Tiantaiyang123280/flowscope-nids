import numpy as np
import pandas as pd
from flowscope.tcp_precision import build_precision_features


def test_unsigned_sequence_components_survive_float32_without_low_bit_loss():
    raw=['stcpb','dtcpb','sbytes','dbytes','spkts','dpkts','sloss','dloss','sttl','dttl','synack','tcprtt','swin','dwin','sjit','djit','sinpkt','dinpkt','smean','dmean','sload','dload','ct_dst_src_ltm','ct_src_ltm','ct_dst_ltm']
    frame=pd.DataFrame({c:[0.,0.,0.] for c in raw})
    frame.stcpb=[4294967295.,2147483649.,65537.];frame.dtcpb=[0.,2147483650.,65536.]
    result=build_precision_features(frame,raw).astype(np.float32)
    reconstructed=result.fe_tcp_stcpb_high16.to_numpy(dtype=np.float64)*65536+result.fe_tcp_stcpb_low16.to_numpy(dtype=np.float64)
    np.testing.assert_array_equal(reconstructed,frame.stcpb)
    np.testing.assert_array_equal(result.fe_tcp_low16_delta,[65535,65535,1])
    np.testing.assert_array_equal(result.fe_tcp_stcpb_low8,[255,1,1])
