import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from flowscope.nf_graph import graph_context


def test_incoming_mean_representation_ignores_node_names_labels_and_record_ids():
    frame=pd.DataFrame({'IPV4_SRC_ADDR':['a','c','b'],'IPV4_DST_ADDR':['b','b','c'],'x':[2.,4.,6.],'Label':[0,1,0],'source_row':[4,5,6]})
    scaler=MinMaxScaler().fit(frame[['x']].to_numpy())
    representation,inverse,_,_=graph_context(frame,['x'],scaler)
    expected=representation[inverse]
    np.testing.assert_allclose(expected[0],[0.,.25])
    renamed=frame.copy();mapping={'a':'z','b':'y','c':'x'}
    for name in ['IPV4_SRC_ADDR','IPV4_DST_ADDR']:renamed[name]=renamed[name].map(mapping)
    renamed.Label=1-renamed.Label;renamed.source_row+=1000
    altered,positions,_,_=graph_context(renamed,['x'],scaler)
    np.testing.assert_allclose(altered[positions],expected)
