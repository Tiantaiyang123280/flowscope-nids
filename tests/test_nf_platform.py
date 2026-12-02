import numpy as np,pandas as pd,pytest
from fastapi import HTTPException
from flowscope import nf_platform as nf
from flowscope.io import sha256
from flowscope.nf_density import fit_density


def test_extension_prediction_rows_keep_original_source_positions(monkeypatch,tmp_path):
    monkeypatch.setattr(nf,'BENCH',tmp_path)
    file=tmp_path/'predictions.parquet'
    pd.DataFrame({'source_row':[9,2,17],'truth':[0,1,0],'prediction':[0,1,1],'anomaly_score':[.1,.9,.7]}).to_parquet(file,index=False)
    expected_checksum=sha256(file)
    monkeypatch.setattr(nf,'records',lambda:[{'id':'valid','prediction_path':str(file),'prediction_sha256':expected_checksum}])
    result=nf.prediction_rows('valid',1,1)
    assert result['total']==3 and result['rows'][0]['source_row']==2
    with pytest.raises(HTTPException):nf.prediction_rows('valid',0,201)
    with pytest.raises(HTTPException):nf.prediction_file('../valid')
    file.write_bytes(b'changed')
    with pytest.raises(HTTPException) as exc:nf.prediction_file('valid')
    assert exc.value.status_code==409


def test_normal_density_ignores_labels_and_has_pointwise_batch_invariance():
    train=pd.DataFrame({'IPV4_SRC_ADDR':['a','a','b'],'IPV4_DST_ADDR':['b','b','a'],'MIN_TTL':[31,31,63],'MAX_TTL':[32,32,64],'Label':[0,0,0]})
    model=fit_density(train,.5,'surprisal')
    query=train.copy();query.loc[0,'IPV4_SRC_ADDR']='new';before=model.anomaly_score(query)
    query.Label=1;query['Attack']='unavailable-at-inference'
    np.testing.assert_array_equal(model.anomaly_score(query),before)
    np.testing.assert_array_equal(np.r_[model.anomaly_score(query.iloc[:1]),model.anomaly_score(query.iloc[1:])],before)
