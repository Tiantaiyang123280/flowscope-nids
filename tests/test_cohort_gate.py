import pandas as pd
import pytest
from flowscope import cohort


def test_unlisted_derived_component_rejected_before_test_data(monkeypatch):
    freeze={'schema_version':2,'frozen_at':'2026-11-01','configs':{},
            'derived_specs':[{'member_run_ids':['not-frozen'],'bias':[0]*10}]}
    monkeypatch.setattr(cohort,'read_json',lambda *args:freeze)
    def forbidden(*args,**kwargs):raise AssertionError('Test must remain sealed')
    monkeypatch.setattr(pd,'read_parquet',forbidden)
    with pytest.raises(ValueError,match='component'):
        cohort.official('not-used.json')
