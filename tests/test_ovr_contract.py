import numpy as np
import pandas as pd
from flowscope.ovr import OvRBundle


class ConstantBinary:
    def __init__(self,p):self.p=p
    def predict_proba(self,x):return np.tile([1-self.p,self.p],(len(x),1))


class Base:
    def transform(self,frame):return frame[['x']].to_numpy()
    def predict_proba(self,frame):return np.tile([.2,.3,.5],(len(frame),1))


def test_binary_prior_correction_recovers_probability_contract():
    # q=w*p/(1-p+w*p); undoing the declared weights recovers p.
    p=np.array([.2,.3,.5]);weights=np.array([4,1,2]);q=weights*p/(1-p+weights*p)
    model=OvRBundle(Base(),[ConstantBinary(x) for x in q],weights,1,0,['x'],classes=['a','b','c'])
    result=model.predict_proba(pd.DataFrame({'x':[1,2],'unrelated_label':['a','b']}))
    np.testing.assert_allclose(result,np.tile(p,(2,1)),atol=1e-12)
    np.testing.assert_allclose(result.sum(axis=1),1)


def test_cli_uses_importable_class_and_package_loads_in_fresh_process(monkeypatch,tmp_path):
    import runpy,subprocess,sys,warnings,joblib
    import flowscope.ovr as module
    from sklearn.dummy import DummyClassifier
    from flowscope.modeling import ModelBundle,make_preprocessor
    frame=pd.DataFrame({'x':[0.,1.,2.,3.,4.,5.]});y=np.array([0,1,2,0,1,2])
    prep=make_preprocessor(frame);x=prep.fit_transform(frame)
    base=ModelBundle(DummyClassifier(strategy='prior').fit(x,y),prep,['x'],classes=['a','b','c'])
    models=[DummyClassifier(strategy='prior').fit(x,y==c) for c in range(3)]
    package=tmp_path/'ovr.joblib'
    def canonical(source):
        assert source=='test-only'
        joblib.dump(module.OvRBundle(base,models,np.ones(3),0,.5,['x'],classes=['a','b','c']),package)
    monkeypatch.setattr(module,'develop',canonical)
    monkeypatch.setattr(sys,'argv',['ovr','--source-id','test-only'])
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message=".*flowscope.ovr.*found in sys.modules.*",category=RuntimeWarning)
        runpy.run_module('flowscope.ovr',run_name='__main__')
    code="import joblib,sys,pandas as pd; m=joblib.load(sys.argv[1]); assert type(m).__module__=='flowscope.ovr'; p=m.predict_proba(pd.DataFrame({'x':[1.,2.]})); assert p.shape==(2,3); assert abs(p.sum()-2)<1e-9"
    subprocess.run([sys.executable,'-c',code,str(package)],check=True,capture_output=True,text=True)
