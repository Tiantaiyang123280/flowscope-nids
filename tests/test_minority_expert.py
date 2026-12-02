import numpy as np
from flowscope.modeling import MinorityExpertBundle

class Base:
    def predict_proba(self,frame):return np.tile([.2,.3,.1,.4],(len(frame),1))
    def transform(self,frame):return frame
class Expert:
    def predict_proba(self,frame):return np.tile([.75,.25],(len(frame),1))

def test_conditional_expert_preserves_other_classes_and_subgroup_mass():
    model=MinorityExpertBundle(Base(),Expert(),[1,3],1,[])
    p=model.predict_proba([0,1])
    np.testing.assert_allclose(p[:,[0,2]],[[.2,.1],[.2,.1]])
    np.testing.assert_allclose(p[:,[1,3]],[[.525,.175],[.525,.175]])
    np.testing.assert_allclose(p.sum(axis=1),1)
