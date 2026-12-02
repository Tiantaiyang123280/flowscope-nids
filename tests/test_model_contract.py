import numpy as np
import pandas as pd
import pytest
from flowscope.modeling import features,make_preprocessor,ModelBundle


def test_schema_rejects_missing_feature_and_ignores_labels():
    raw=['dur','proto','service','state','sbytes']
    frame=pd.DataFrame({'dur':[1.0],'proto':['tcp'],'service':['http'],'state':['FIN'],'sbytes':[10],'label':[1],'attack_cat':['DoS']})
    transformed=features(frame,raw)
    assert list(transformed)==raw
    with pytest.raises(ValueError,match='sbytes'):features(frame.drop(columns='sbytes'),raw)


def test_preprocessing_uses_train_median_and_handles_unknown_category():
    train=pd.DataFrame({'dur':[1.,3.,np.nan],'proto':['tcp','udp','tcp']})
    prep=make_preprocessor(train)
    prep.fit(train)
    validation=pd.DataFrame({'dur':[np.nan,1e12],'proto':['unseen','tcp']})
    values=prep.transform(validation)
    assert values[0,0]==2.0 and values[0,1]==-1
    assert prep.named_transformers_['num'].named_steps['impute'].statistics_[0]==2.0
