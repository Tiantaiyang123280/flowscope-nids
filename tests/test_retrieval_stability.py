import numpy as np
import pandas as pd
from flowscope.retrieval_stable import StableTabRBundle


class PointwiseBase:
    raw_features=['value'];classes=['Normal','Attack'];engineered=False
    def predict_proba(self,frame):
        p=.1+frame.value.to_numpy()/2000+len(frame)*1e-8
        return np.column_stack([p,1-p])


def test_fixed_query_shapes_preserve_order_and_duplicate_indices():
    frame=pd.DataFrame({'value':np.arange(513)},index=np.zeros(513))
    model=StableTabRBundle(PointwiseBase());batch=model.predict_proba(frame)
    np.testing.assert_allclose(batch[:,0],.1+np.arange(513)/2000+512e-8)
    np.testing.assert_allclose(model.predict_proba(frame.iloc[[512]])[0],batch[512])
