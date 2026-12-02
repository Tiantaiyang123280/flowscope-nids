import joblib
import numpy as np
from flowscope.modeling import HierarchicalBundle


class Base:
    def transform(self,frame):return frame
    def predict_proba(self,frame):return np.tile([.2,.5,.3],(len(frame),1))


class Gate:
    def predict_proba(self,frame):return np.tile([.4,.6],(len(frame),1))


class Attack:
    def predict_proba(self,frame):return np.tile([.25,.75],(len(frame),1))


def test_hierarchy_keeps_class_order_and_probability_mass_after_reload(tmp_path):
    model=HierarchicalBundle(Base(),Gate(),Attack(),.5,[],classes=['Analysis','Normal','DoS'])
    expected=np.tile([.175,.45,.375],(2,1))
    np.testing.assert_allclose(model.predict_proba([1,2]),expected)
    file=tmp_path/'hierarchy.joblib';joblib.dump(model,file)
    actual=joblib.load(file).predict_proba([1,2])
    np.testing.assert_allclose(actual,expected)
    np.testing.assert_allclose(actual.sum(axis=1),1.)
