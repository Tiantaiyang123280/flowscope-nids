import json
from flowscope import storage


def test_single_class_optional_metrics_and_legacy_jobs_are_strict_json(monkeypatch, tmp_path):
    monkeypatch.setattr(storage, 'RUNTIME', tmp_path)
    storage.initialize()
    storage.create_job('metric-fixture', 'predict', {})
    storage.update_job('metric-fixture', 'complete', {'roc_auc': float('nan'), 'recall': None, 'rows': 3})
    value = storage.job('metric-fixture')
    assert value['result'] == {'roc_auc': None, 'recall': None, 'rows': 3}
    json.dumps(value, allow_nan=False)
    with storage.connection() as db:
        db.execute('UPDATE jobs SET result=? WHERE id=?', ('{"roc_auc":NaN,"rows":3}', 'metric-fixture'))
    old = storage.job('metric-fixture')
    assert old['result']['roc_auc'] is None and old['result']['rows'] == 3
    json.dumps(storage.jobs(), allow_nan=False)
