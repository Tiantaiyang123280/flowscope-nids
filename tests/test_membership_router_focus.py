import numpy as np
import pandas as pd
import pytest
from flowscope.membership_router_focus import FeatureMembership


def test_membership_ignores_labels_ids_and_preserves_exact_numeric_values():
    frame=pd.DataFrame({'sbytes':[1,2,1],'service':['a','b','a'],'attack_cat':['Normal','Backdoor','Analysis'],'id':[1,2,3]})
    index=FeatureMembership.fit(frame,['sbytes','service']);assert list(index.feature_rows)==['sbytes','service'] and not hasattr(index,'labels')
    query=pd.DataFrame({'sbytes':[1.,2.,1.00001,1.],'service':['a','b','a','new'],'id':[999]*4})
    np.testing.assert_array_equal(index.query(query),[True,True,False,False]);np.testing.assert_array_equal(index.query(query.iloc[::-1]),[False,False,True,True])
    with pytest.raises(ValueError):index.query(query.drop(columns='service'))
