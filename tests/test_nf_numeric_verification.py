from types import SimpleNamespace
import numpy as np,pandas as pd
from flowscope import nf_cic2018_transfer as transfer


def test_numeric_reload_sample_fetches_missing_fields_in_source_position_order(monkeypatch,tmp_path):
    source=pd.DataFrame({'source_row':np.arange(5),'x':[4.,8.,12.,16.,20.],'y':[1.,2.,3.,4.,5.]})
    source.to_parquet(tmp_path/'raw_rows.parquet',index=False)
    monkeypatch.setattr(transfer,'PROCESSED',tmp_path)
    projection=pd.DataFrame({'source_row':[3,1],'Label':[0,1]})
    sample=transfer.verification_sample(SimpleNamespace(numeric_features=['x','y']),projection)
    assert sample.x.tolist()==[16.,8.] and sample.y.tolist()==[4.,2.]
    assert 'Label' not in sample.columns
