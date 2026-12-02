import numpy as np
import pandas as pd
import pytest
from flowscope import explanations, service
from flowscope.data import CLASSES
from flowscope.io import write_json,sha256


class FlowModel:
    raw_features=['dur']
    def predict_proba(self,frame):
        out=np.zeros((len(frame),len(CLASSES)));out[np.arange(len(frame)),np.where(frame.dur.to_numpy()>50,3,0)]=1
        return out


def fixture_input(monkeypatch,tmp_path):
    monkeypatch.setattr(service,'ARTIFACTS',tmp_path/'artifacts');folder=tmp_path/'artifacts/predictions';folder.mkdir(parents=True)
    source=tmp_path/'upload.parquet';pd.DataFrame({'id':[777,777],'dur':[1.,99.],'attack_cat':['Normal','DoS']}).to_parquet(source,index=False)
    p=FlowModel().predict_proba(pd.read_parquet(source))
    prediction=pd.DataFrame({'row_index':[0,1],'source_id':[777,777],'truth':[0,3],'prediction':[0,3],'confidence':[1.,1.]})
    for i,c in enumerate(CLASSES):prediction['p_'+c]=p[:,i]
    output=folder/'prediction-job.parquet';prediction.to_parquet(output,index=False)
    result={'id':'job','dataset_id':'uploaded','run_id':'model','rows':2,'path':str(output),'input_sha256':sha256(source)}
    write_json(folder/'prediction-job.json',result)
    monkeypatch.setattr(service.storage,'dataset',lambda id:{'path':str(source)})
    monkeypatch.setattr(service,'run',lambda id:{'status':'complete','model':'custom','model_path':str(source),'evaluation':'validation'})
    monkeypatch.setattr(service,'model',lambda *args:FlowModel())
    background = pd.DataFrame({'dur': [2., 90.], 'attack_cat': ['Normal', 'DoS']})
    monkeypatch.setattr(explanations, 'load_development', lambda _: (background, None, None))
    return source,result


def test_upload_explanation_uses_position_even_with_duplicate_ids(monkeypatch,tmp_path):
    fixture_input(monkeypatch,tmp_path)
    result=service.explain_prediction('job',2)
    assert result['source_id']==777 and result['row_number']==2
    assert result['features']['dur']==99 and result['predicted_class']=='DoS'
    with pytest.raises(ValueError,match='行号'):service.explain_prediction('job',3)


def test_changed_input_is_rejected_and_export_preserves_alignment(monkeypatch,tmp_path):
    source,result=fixture_input(monkeypatch,tmp_path)
    frame=pd.concat(list(service.prediction_export_batches(result)),ignore_index=True)
    assert frame.dur.tolist()==[1.,99.] and frame.row_index.tolist()==[0,1]
    assert frame.id.tolist()==[777,777] and frame.prediction.tolist()==[0,3]
    pd.DataFrame({'id':[777,777],'dur':[5.,6.]}).to_parquet(source,index=False)
    with pytest.raises(ValueError,match='已经更改'):service.explain_prediction('job',2)
