import numpy as np
import pandas as pd
import pytest
from flowscope.explanations import raw_explanation_encoding


def test_raw_permutation_encoding_preserves_unknown_categories_and_missing_numbers():
    background=pd.DataFrame({'dur':[1.,2.],'proto':['tcp',None]})
    query=pd.DataFrame({'dur':['invalid'],'proto':['never_seen_in_training']})
    x,bg,decode=raw_explanation_encoding(background,query,['dur','proto'])
    actual=decode(np.concatenate([bg,x]))
    assert actual.proto.tolist()==['tcp','__MISSING__','never_seen_in_training']
    assert np.isnan(actual.dur.iloc[-1])
    assert actual.columns.tolist()==['dur','proto']
    invalid=x.copy();invalid[0,1]=.5
    with pytest.raises(ValueError):decode(invalid)
