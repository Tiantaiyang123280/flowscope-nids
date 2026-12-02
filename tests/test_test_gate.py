import pandas as pd
import pytest
from flowscope import experiments
from flowscope.io import write_json


def test_changed_frozen_config_is_rejected_before_loading_test(monkeypatch,tmp_path):
    monkeypatch.setattr(experiments,'ARTIFACTS',tmp_path/'artifacts')
    monkeypatch.setattr(experiments,'load_development',lambda *args:(pd.DataFrame(),pd.DataFrame(),{}))
    def forbidden(*args,**kwargs):raise AssertionError('Official test must not be read')
    monkeypatch.setattr(pd,'read_parquet',forbidden)
    manifest=tmp_path/'freeze.json'
    write_json(manifest,{'frozen_at':'2026-11-01','allowed_run_ids':['gate-test'],'configs':{'gate-test':{'name':'xgboost','seed':42,'engineered':False,'params':{},'selected':None,'weight_power':0.0}}})
    with pytest.raises(ValueError,match='configuration'):
        experiments.train('lightgbm',run_id='gate-test',evaluation='official_test',frozen=manifest)
