import numpy as np
import pandas as pd
from flowscope.modeling import VotingBundle,AdjustedBundle


class ConstantModel:
    def __init__(self,probabilities):self.probabilities=np.asarray(probabilities)
    def predict_proba(self,frame):return np.tile(self.probabilities,(len(frame),1))


def test_voting_weights_and_decision_scores_remain_normalized():
    frame=pd.DataFrame({'dur':[1.,2.]})
    voting=VotingBundle([ConstantModel([.9,.1]),ConstantModel([.1,.9])],['dur'],weights=[3,1])
    assert np.allclose(voting.predict_proba(frame),[[.7,.3],[.7,.3]])
    adjusted=AdjustedBundle(voting,np.array([0.,2.]),['dur'])
    p=adjusted.predict_proba(frame)
    assert np.allclose(p.sum(axis=1),1) and np.all(p.argmax(axis=1)==1)
