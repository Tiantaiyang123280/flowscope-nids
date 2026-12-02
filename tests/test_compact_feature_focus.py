import numpy as np
import pandas as pd
import pytest
from flowscope.compact_feature_focus import representation


def test_public_service_indicator_and_nonfinite_input():
    frame=pd.DataFrame({'sbytes':[10,np.inf,30],'smean':[2,3,4],'dbytes':[0,5,8],'service':['-','http',None]})
    actual=representation(frame,['sbytes','smean','dbytes','service'])
    np.testing.assert_equal(actual,np.array([[10,2,0,1],[np.nan,3,5,0],[30,4,8,np.nan]]))
    np.testing.assert_equal(representation(frame.iloc[::-1],list(frame)),actual[::-1])
    with pytest.raises(ValueError,match='sttl'):representation(frame,['sttl'])
