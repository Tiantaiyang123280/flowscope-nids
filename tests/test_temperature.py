import numpy as np
from flowscope.modeling import TemperatureBundle

class Base:
    def predict_proba(self,frame):return np.array([[.6,.3,.1],[.15,.2,.65]])

def test_temperature_preserves_class_decisions_and_normalization():
    base=Base();model=TemperatureBundle(base,2,[])
    p=model.predict_proba([0,1])
    np.testing.assert_array_equal(p.argmax(axis=1),base.predict_proba(None).argmax(axis=1))
    np.testing.assert_allclose(p.sum(axis=1),1)
    assert (p.max(axis=1)<base.predict_proba(None).max(axis=1)).all()
