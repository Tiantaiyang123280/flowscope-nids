import json
import pytest
from flowscope import storage
from flowscope.io import write_json

@pytest.fixture
def database(monkeypatch,tmp_path):
    monkeypatch.setattr(storage,'RUNTIME',tmp_path)
    monkeypatch.setattr(storage,'ARTIFACTS',tmp_path/'artifacts')
    storage.initialize()
    return tmp_path

def test_startup_preserves_a_job_owned_by_another_live_server(database,monkeypatch):
    storage.create_job('live','predict',{})
    monkeypatch.setattr(storage,'_process_alive',lambda *args,**kwargs:True)
    storage.recover_jobs()
    assert storage.job('live')['status']=='queued'

def test_dead_owner_marks_prediction_job_failed_and_retains_input(database,monkeypatch):
    storage.create_job('dead','predict',{'dataset_id':'retained-input'})
    monkeypatch.setattr(storage,'_process_alive',lambda *args,**kwargs:False)
    storage.recover_jobs()
    r=storage.job('dead')
    assert r['status']=='failed'
    assert r['payload']['dataset_id']=='retained-input'

def test_completed_cli_training_is_reconciled_after_server_loss(database,monkeypatch):
    storage.create_job('training','train',{})
    write_json(storage.ARTIFACTS/'runs/training/run.json',{'id':'training','status':'complete'})
    monkeypatch.setattr(storage,'_process_alive',lambda *args,**kwargs:False)
    storage.recover_jobs()
    assert storage.job('training')['status']=='complete'
    assert storage.job('training')['result']['run_id']=='training'

def test_job_detail_remains_accessible_beyond_first_list_page(database):
    storage.create_job('old','predict',{});storage.create_job('new','predict',{})
    assert len(storage.jobs(limit=1))==1
    assert storage.job('old')['id']=='old'
