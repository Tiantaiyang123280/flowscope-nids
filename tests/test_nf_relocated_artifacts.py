"""Legacy Windows paths must resolve to copied project artifacts, with scope checks."""
from pathlib import Path
import pytest
from flowscope import paths,nf_detection,nf_graph_detection
from flowscope.io import sha256


@pytest.mark.parametrize('module',[nf_detection,nf_graph_detection])
def test_nf_frozen_model_contract_rebases_legacy_windows_path(module,tmp_path,monkeypatch):
    bench=tmp_path/'artifacts/benchmarks/nf-unsw-v3-graphids-v1';bench.mkdir(parents=True);model=bench/'model.joblib';model.write_bytes(b'checksum-only-model-fixture')
    monkeypatch.setattr(paths,'ROOT',tmp_path);monkeypatch.setattr(module,'BENCH',bench)
    record={'id':'frozen-test','model_path':r'Z:\export\artifacts\benchmarks\nf-unsw-v3-graphids-v1\model.joblib','model_sha256':sha256(model)}
    monkeypatch.setattr(module,'detectors',lambda:[record])
    actual=module.detector('frozen-test');assert Path(actual['model_path'])==model
    assert record['model_path'].startswith('Z:')
