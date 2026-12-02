import numpy as np
from flowscope.metrics import paired_feature_group_bootstrap


def test_identical_predictions_have_exact_zero_paired_group_interval():
    y=np.array([0,1,0,1,0,1]);p=np.array([0,0,0,1,1,1])
    result=paired_feature_group_bootstrap(y,p,p,[1,1,2,2,3,3],['Normal','Attack'],repeats=40)
    assert result['groups']==3
    assert result['ci95']==[0,0]
    assert result['delta_mean']==0
