import numpy as np
import pandas as pd
from flowscope.nf_cic2018_dns_density import FrequencyLevel,pack,NormalResponseDensity,matrices,blend


def sample():
    return pd.DataFrame({'PROTOCOL':[17,17,17,6],'L4_DST_PORT':[53,53,53,443],
                         'L7_PROTO':[5.,5.,5.,91.172],'MIN_TTL':[0,0,0,128],'MAX_TTL':[0,0,0,128],
                         'IN_BYTES':[70,70,80,400],'OUT_BYTES':[125,125,140,1000],
                         'IN_PKTS':[1,1,1,2],'OUT_PKTS':[1,1,1,3],'FLOW_DURATION_MILLISECONDS':[1,1,2,100],
                         'IPV4_SRC_ADDR':['a','a','b','a']})


def test_counts_and_unseen_surprisal_match_hand_computation():
    f=sample();c,j=matrices(f,1);level=FrequencyLevel.fit(c,j)
    scores,counts=level.score(c,j)
    # DNS context has3observations and2distinct content patterns: denominator6.
    assert abs(scores[0]-(-np.log(3/6)/np.log(6)))<1e-7
    assert abs(scores[2]-(-np.log(2/6)/np.log(6)))<1e-7
    np.testing.assert_array_equal(counts,[3,3,3,1])
    unseen=f.iloc[:1].copy();unseen.OUT_BYTES=999
    u,v=matrices(unseen,1);assert level.score(u,v)[0][0]==1


def test_packed_keys_preserve_fractional_codes_and_signed_zero_is_canonical():
    f=pd.concat([sample().iloc[3:4]]*2,ignore_index=True);f.loc[1,'L7_PROTO']=91.173
    c,j=matrices(f,1);assert pack(c)[0]!=pack(c)[1]
    f=sample().iloc[:2].copy();f.loc[f.index[0],'MIN_TTL']=-0.
    c,j=matrices(f,1);assert pack(c)[0]==pack(c)[1]


def test_sparse_or_unknown_source_falls_back_and_dns_gate_preserves_other_rows():
    f=sample();c,j=matrices(f,1);base=FrequencyLevel.fit(c,j)
    c,j=matrices(f,1,{'a':1,'b':2});specific=FrequencyLevel.fit(c,j)
    model=NormalResponseDensity(base,specific,{'a':1,'b':2},1,'source')
    expected=base.score(*matrices(f,1))[0]
    np.testing.assert_array_equal(model.anomaly_score(f),expected)
    renamed=f.copy();renamed.IPV4_SRC_ADDR='new-host'
    np.testing.assert_array_equal(model.anomaly_score(renamed),expected)
    raw=np.array([.1,.2,.3,.4],dtype=np.float32)
    result=blend(raw,expected,np.array([True,True,True,False]),'dns_percentile',.5)
    assert result[-1]==raw[-1]
    np.testing.assert_array_equal(blend(raw,expected,np.zeros(4,dtype=bool),'dns_percentile',.5),raw)
