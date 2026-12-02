import pandas as pd
import pytest
from flowscope import service

def test_comparison_aligns_source_ids_before_counting_disagreements(monkeypatch,tmp_path):
    a=tmp_path/'a.parquet';b=tmp_path/'b.parquet'
    pd.DataFrame({'source_id':[1,2,3],'truth':[0,1,1],'prediction':[0,0,1],'confidence':[.9,.6,.7]}).to_parquet(a)
    pd.DataFrame({'source_id':[3,2,1],'truth':[1,1,0],'prediction':[0,1,0],'confidence':[.8,.8,.95]}).to_parquet(b)
    records={'a':{'status':'complete','evaluation':'validation','prediction_path':str(a)},'b':{'status':'complete','evaluation':'validation','prediction_path':str(b)}}
    monkeypatch.setattr(service,'run',lambda id:records[id])
    r=service.compare_runs('a','b',limit=1)
    assert r['shared_rows']==3 and r['total_disagreements']==2
    assert r['samples'][0]['source_id']==2
    assert r['agreement_rate']==pytest.approx(1/3)
    assert r['first_correct_on_disagreements']==1 and r['second_correct_on_disagreements']==1

def test_comparison_rejects_different_evaluation_roles_before_loading_predictions(monkeypatch):
    monkeypatch.setattr(service,'run',lambda id:{'status':'complete','evaluation':id})
    def forbidden(*args,**kwargs):raise AssertionError('Incompatible records must not be loaded')
    monkeypatch.setattr(pd,'read_parquet',forbidden)
    with pytest.raises(ValueError,match='同一评估集合'):service.compare_runs('validation','official_test')
