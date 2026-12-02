from pathlib import Path
from fastapi.testclient import TestClient
from flowscope import api
from flowscope.io import write_json,sha256


def setup_package(tmp_path,monkeypatch):
    root=tmp_path;research=root/'research';artifacts=root/'artifacts';adapter=root/'flowscope/portable_ordered.py'
    adapter.parent.mkdir();adapter.write_text('#adapter1',encoding='utf-8')
    archive=artifacts/'deployments/complete/safe/safe-complete.zip';archive.parent.mkdir(parents=True);archive.write_bytes(b'valid-package')
    record={'id':'safe','status':'complete','model_sha256':'original-model'}
    proof={'passed':True,'adapter_sha256':sha256(adapter),'checks':[{'run_id':'safe','archive':str(archive),'archive_sha256':sha256(archive),'contract':{'original_model_sha256':'original-model'}}]}
    write_json(research/'portable_ordered_validation.json',proof)
    monkeypatch.setattr(api,'ROOT',root);monkeypatch.setattr(api,'RESEARCH',research);monkeypatch.setattr(api,'ARTIFACTS',artifacts)
    monkeypatch.setattr(api.service,'run',lambda identity:record if identity=='safe' else None)
    return archive,adapter,proof,research


def test_package_download_serves_verified_bytes_and_rejects_tampering(tmp_path,monkeypatch):
    archive,adapter,proof,research=setup_package(tmp_path,monkeypatch);client=TestClient(api.app)
    response=client.get('/api/runs/safe/package');assert response.status_code==200 and response.content==b'valid-package'
    archive.write_bytes(b'changed');assert client.get('/api/runs/safe/package').status_code==409
    assert client.get('/api/runs/unknown/package').status_code==404


def test_package_download_rejects_outside_path_and_stale_adapter(tmp_path,monkeypatch):
    archive,adapter,proof,research=setup_package(tmp_path,monkeypatch);client=TestClient(api.app)
    outside=tmp_path/'outside.zip';outside.write_bytes(b'outside')
    proof['checks'][0].update(archive=str(outside),archive_sha256=sha256(outside));write_json(research/'portable_ordered_validation.json',proof)
    assert client.get('/api/runs/safe/package').status_code==404
    adapter.write_text('#adapter2',encoding='utf-8');assert client.get('/api/runs/safe/package').status_code==409
