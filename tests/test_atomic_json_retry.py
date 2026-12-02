import errno
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
import pytest
from flowscope.io import write_json,read_json


def test_transient_destination_lock_retries_atomic_replace(tmp_path,monkeypatch):
    path=tmp_path/'进度.json';path.write_text('{"old":true}',encoding='utf-8')
    replace=Path.replace;attempts=[]
    def locked_then_available(self,target):
        attempts.append(self)
        if len(attempts)<3:
            assert read_json(target)=={'old':True}
            raise PermissionError('temporary Windows reader lock')
        return replace(self,target)
    monkeypatch.setattr(Path,'replace',locked_then_available)
    monkeypatch.setattr('flowscope.io.time.sleep',lambda delay:None)
    write_json(path,{'阶段':'完整','value':1.25})
    assert len(attempts)==3 and read_json(path)=={'阶段':'完整','value':1.25}
    assert not list(tmp_path.glob('*.tmp'))


def test_nontransient_failure_is_not_hidden_and_leaves_reviewable_temp(tmp_path,monkeypatch):
    path=tmp_path/'progress.json'
    def failed(self,target):raise OSError(errno.EINVAL,'not a transient lock')
    monkeypatch.setattr(Path,'replace',failed)
    with pytest.raises(OSError):write_json(path,{'complete':False})
    assert not path.exists()
    assert len(list(tmp_path.glob('progress.json.*.tmp')))==1


@pytest.mark.skipif(os.name!='nt',reason='Windows destination-handle semantics')
def test_real_windows_reader_lock_recovers_without_exposing_partial_json(tmp_path,monkeypatch):
    path=tmp_path/'live-progress.json';write_json(path,{'stage':'previous'})
    blocked=Event();replace=Path.replace
    def observe_real_lock(self,target):
        try:return replace(self,target)
        except PermissionError:
            blocked.set()
            raise
    monkeypatch.setattr(Path,'replace',observe_real_lock)
    reader=path.open('rb')
    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            future=executor.submit(write_json,path,{'stage':'complete','rows':402311})
            try:
                assert blocked.wait(3),'The live reader did not produce the expected real Windows sharing lock'
                assert read_json(path)=={'stage':'previous'}
            finally:reader.close()
            future.result(timeout=5)
    finally:reader.close()
    assert read_json(path)=={'stage':'complete','rows':402311}
    assert not list(tmp_path.glob('*.tmp'))
