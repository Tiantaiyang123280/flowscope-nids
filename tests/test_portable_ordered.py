import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from flowscope.data import CLASSES
from flowscope.io import sha256
from flowscope.modeling import ModelBundle
from flowscope.sequence_context import CausalSequenceBundle,sequence_features
from flowscope.portable_ordered import inline_model


def test_portable_context_embeds_dependencies_and_preserves_causal_predictions(tmp_path,monkeypatch):
    frame=pd.DataFrame({'x':np.linspace(-2,2,80)})
    y=np.repeat(np.arange(10),8);paths=[];models=[]
    for seed in range(3):
        prep=SimpleImputer().fit(frame)
        x=prep.transform(frame).astype(np.float32)
        estimator=LogisticRegression(C=1+seed,max_iter=300).fit(x,y)
        bundle=ModelBundle(estimator,prep,['x'])
        path=tmp_path/f'source{seed}.joblib';joblib.dump(bundle,path);paths.append(str(path));models.append(bundle)
    p=np.stack([m.predict_proba(frame) for m in models],axis=1)
    x=sequence_features(np.log(np.clip(p,1e-8,1)).reshape(80,30).astype(np.float32),True)
    scaler=StandardScaler().fit(x);classifier=LogisticRegression(max_iter=300).fit(scaler.transform(x),y)
    original=CausalSequenceBundle(classifier,scaler,paths,[sha256(p) for p in paths],['x'],True,paths[0],sha256(paths[0]),.5)
    expected=original.predict_proba(frame);dependencies={};portable=inline_model(original,dependencies)
    assert len(dependencies)==3 and portable.metadata['context_window']==16 and portable.classes==CLASSES
    target=tmp_path/'inline.joblib';joblib.dump(portable,target);restored=joblib.load(target)
    def forbid(*a,**kw):raise AssertionError('Portable prediction cannot load an external model file.')
    monkeypatch.setattr(joblib,'load',forbid)
    np.testing.assert_allclose(restored.predict_proba(frame),expected,rtol=1e-10,atol=1e-12)
    np.testing.assert_allclose(restored.predict_proba(frame.iloc[:25]),expected[:25],rtol=1e-10,atol=1e-12)
    assert not np.allclose(restored.predict_proba(frame.iloc[::-1]),expected[::-1])
