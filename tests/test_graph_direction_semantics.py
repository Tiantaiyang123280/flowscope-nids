"""Independent hand-calculated graph direction examples."""
import numpy as np,pandas as pd
from flowscope.nf_direction_challenge import contexts
from flowscope.nf_cic2018_graph_challenge import add_context,edge_representation


class IdentityScaler:
    def transform(self,x):return x


def test_nf_direction_means_match_hand_calculated_three_edge_graph():
    frame=pd.DataFrame({'IPV4_SRC_ADDR':['a','a','b'],'IPV4_DST_ADDR':['b','c','c'],'x':[2.,4.,6.]})
    profiles,pairs,inverse,frequency,features=contexts(frame,['x'],IdentityScaler(),'both')
    np.testing.assert_array_equal(profiles,[[0,3],[2,6],[5,0]])
    np.testing.assert_array_equal(features,[[0,3,2,6],[0,3,5,0],[2,6,5,0]])
    np.testing.assert_array_equal(inverse,[0,1,2]);np.testing.assert_array_equal(frequency,[1,1,1])


def test_chunked_cic_sparse_graph_reduction_matches_hand_calculated_directions():
    sums=np.zeros((3,2));src=np.array([0,0,1]);dst=np.array([1,2,2]);x=np.array([[2.],[4.],[6.]])
    add_context(sums,src[:2],dst[:2],x[:2]);add_context(sums,src[2:],dst[2:],x[2:])
    np.testing.assert_array_equal(sums,[[6,0],[6,2],[0,10]])
    profiles=sums/np.array([[2,1],[1,1],[1,2]])
    np.testing.assert_array_equal(edge_representation(profiles,src,dst,x,'incoming'),[[0,2],[0,5],[2,5]])
