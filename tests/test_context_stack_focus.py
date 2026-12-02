import numpy as np
from flowscope.context_stack_focus import ServiceMeta,log_bank


class Global:
    def predict_proba(self,x):return np.tile([.1]*10,(len(x),1))
class Local:
    classes_=np.array([1,3])
    def predict_proba(self,x):return np.tile([.75,.25],(len(x),1))


def test_service_shrinkage_fills_missing_classes_and_unknown_services_use_global():
    meta=ServiceMeta(Global(),{'http':Local()},{'http':.5})
    p=np.full((2,3,10),.1);q=meta.predict(p,np.array(['http','new-service']))
    np.testing.assert_allclose(q[1],[.1]*10)
    assert abs(q[0,1]-.425)<1e-12 and abs(q[0,3]-.175)<1e-12
    np.testing.assert_allclose(q.sum(axis=1),1)
    assert log_bank(p).shape==(2,30)
