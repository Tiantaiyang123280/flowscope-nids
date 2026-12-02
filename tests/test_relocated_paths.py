from flowscope import paths

def test_windows_saved_model_path_rebases_to_current_workspace(monkeypatch,tmp_path):
    monkeypatch.setattr(paths,'ROOT',tmp_path)
    expected=tmp_path/'artifacts/models/example.joblib'
    expected.parent.mkdir(parents=True);expected.write_bytes(b'model')
    assert paths.resolve_record_path('Z:\\previous-host\\project\\artifacts\\models\\example.joblib')==expected

def test_rebasing_does_not_construct_a_path_outside_workspace(monkeypatch,tmp_path):
    monkeypatch.setattr(paths,'ROOT',tmp_path)
    original='Z:\\previous-host\\artifacts\\..\\..\\outside.joblib'
    assert str(paths.resolve_record_path(original))==original
