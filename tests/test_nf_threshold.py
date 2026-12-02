import numpy as np
import torch
from sklearn.metrics import f1_score
from flowscope.nf_extension import threshold_500


def test_threshold_matches_released_brute_force_with_tied_scores():
    y=np.array([0,0,0,1,1,1]);scores=np.array([.1,.1,.4,.3,.9,.9],dtype=np.float32)
    thresholds=torch.linspace(float(scores.min()),float(scores.max()),500).numpy()
    values=[f1_score(y,scores>t,average='macro',zero_division=0) for t in thresholds]
    expected=int(np.argmax(values));threshold,score=threshold_500(y,scores)
    assert threshold==float(thresholds[expected])
    assert abs(score-values[expected])<1e-12
