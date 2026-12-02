import joblib
import numpy as np
import pandas as pd
import torch
from flowscope.neural import TabMBundle,fit_preprocessor
from flowscope.vendor.tabm import TabM

def test_tabm_unknown_categories_missing_numbers_and_saved_model(tmp_path):
    raw=['a','b','c','proto','service','state']
    fit=pd.DataFrame({'a':[0,1,2,3],'b':[1,2,4,8],'c':[5,5,5,5],
                      'proto':['tcp']*4,'service':['http']*4,'state':['FIN']*4})
    prep=fit_preprocessor(fit,raw)
    model=TabM.make(n_num_features=3,cat_cardinalities=[2,2,2],d_out=10,num_embeddings=None,arch_type='tabm-mini',n_blocks=2,d_block=16,dropout=.1,k=4,activation='ReLU',start_scaling_init='random-signs')
    bundle=TabMBundle(model,prep,raw)
    unseen=fit.head(2).copy();unseen.loc[0,'proto']='unseen';unseen.loc[1,'a']=np.nan
    before=bundle.predict_proba(unseen)
    file=tmp_path/'tabm.joblib';joblib.dump(bundle,file);after=joblib.load(file).predict_proba(unseen)
    assert before.shape==(2,10) and np.isfinite(before).all()
    np.testing.assert_allclose(before.sum(axis=1),1,atol=1e-6)
    np.testing.assert_allclose(before,after,rtol=1e-6,atol=1e-7)
