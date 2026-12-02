import json
import numpy as np
import pytest
from flowscope.io import write_json
from flowscope.metrics import evaluate


def test_estimator_nan_parameter_produces_standard_json(tmp_path):
    path=tmp_path/'run.json'
    write_json(path,{'params':{'missing':float('nan')},'metric':np.float64(.6),'nested':[np.inf]})
    content=path.read_text(encoding='utf-8')
    assert 'NaN' not in content and 'Infinity' not in content
    assert json.loads(content)=={'params':{'missing':None},'metric':.6,'nested':[None]}


def test_nonfinite_predictions_are_rejected():
    with pytest.raises(ValueError,match='finite'):
        evaluate([0],[[float('nan'),.5]],['Normal','Attack'])


def test_macro_f1_and_fpr_use_fixed_class_universe():
    r=evaluate([0,0,1,1],[[.9,.1],[.2,.8],[.1,.9],[.7,.3]],['Normal','Attack'])
    assert r['macro_f1']==.5 and r['false_positive_rate']==.5
