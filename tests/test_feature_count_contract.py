import pandas as pd
from flowscope.modeling import ModelBundle,VotingBundle,input_feature_counts
from flowscope.data import CATEGORICAL


def test_ensemble_describes_preencoding_engineered_input_columns():
    raw=['dur','sbytes','dbytes','spkts','dpkts','sloss','dloss','sttl','dttl','synack','tcprtt','swin','dwin','sjit','djit','sinpkt','dinpkt','smean','dmean','sload','dload','ct_dst_src_ltm','ct_src_ltm','ct_dst_ltm']+CATEGORICAL
    frame=pd.DataFrame({c:['tcp' if c in CATEGORICAL else 1] for c in raw})
    a=ModelBundle(None,None,raw);b=ModelBundle(None,None,raw,engineered=True)
    ensemble=VotingBundle([a,b],raw)
    assert input_feature_counts(ensemble)==[a.build_frame(frame).shape[1],b.build_frame(frame).shape[1]]
    assert max(input_feature_counts(ensemble))==len(raw)+13
