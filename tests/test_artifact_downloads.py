import pytest
from fastapi import HTTPException
from flowscope import api
from flowscope.io import write_json,sha256


def test_model_download_rejects_external_path_and_bad_checksum(monkeypatch,tmp_path):
    monkeypatch.setattr(api,'ARTIFACTS',tmp_path/'artifacts')
    external=tmp_path/'outside.joblib';external.write_bytes(b'not a model')
    record={'status':'complete','model_path':str(external)}
    monkeypatch.setattr(api.service,'run',lambda id:record)
    with pytest.raises(HTTPException) as error:api.download_model('x')
    assert error.value.status_code==404
    folder=tmp_path/'artifacts/models';folder.mkdir(parents=True)
    internal=folder/'x.joblib';internal.write_bytes(b'not a model')
    record.update(model_path=str(internal),model_sha256='incorrect')
    with pytest.raises(HTTPException) as error:api.download_model('x')
    assert error.value.status_code==409
    record.pop('model_sha256')
    assert api.download_model('x').filename=='x.joblib'


def test_failed_run_prediction_export_reports_missing_artifact(monkeypatch):
    monkeypatch.setattr(api.service,'run',lambda id:{'status':'failed'})
    with pytest.raises(HTTPException) as error:api.export_run('failed',format='predictions')
    assert error.value.status_code==404


def test_deliverable_gate_rejects_changed_files_after_visual_review(monkeypatch,tmp_path):
    monkeypatch.setattr(api,'ROOT',tmp_path)
    folder=tmp_path/'output/report';folder.mkdir(parents=True)
    pdf=folder/'项目报告_阶段稿.pdf';pdf.write_bytes(b'reviewed document fixture')
    write_json(folder/'report_manifest.json',{'visual_qa_passed':True,'pdf_sha256':sha256(pdf)})
    assert [id for id,name,path in api.verified_deliverables()]==['report-pdf']
    pdf.write_bytes(b'changed after review')
    assert not api.verified_deliverables()
