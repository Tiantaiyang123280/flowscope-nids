import numpy as np
import pandas as pd
from scipy.special import expit
from flowscope.fixed_context_adapter import fixed_context_model


class CausalToy:
    raw_features=['x'];classes=['Normal','Attack'];metadata={'requires_ordered_batch':True,'context_window':2}
    def predict_proba(self,frame):
        x=frame.x.to_numpy(float);past1=np.r_[0,x[:-1]];past2=np.r_[0,0,x[:-2]][:len(x)];p=expit(x+2*past1-past2);return np.column_stack([1-p,p])


def test_full_history_is_fixed_for_all_perturbations_and_input_order():
    past=pd.DataFrame({'x':[50.,1.,2.]});current=pd.DataFrame({'x':np.linspace(-4,4,523)});wrapper=fixed_context_model(CausalToy(),past);actual=wrapper.predict_proba(current);p=expit(current.x.to_numpy()+3.);np.testing.assert_allclose(actual,np.column_stack([1-p,p]),rtol=0,atol=1e-15)
    np.testing.assert_allclose(wrapper.predict_proba(current.iloc[::-1]),actual[::-1],rtol=0,atol=1e-15)


def test_short_and_empty_prefixes_do_not_gain_fictitious_history():
    current=pd.DataFrame({'x':[-2.,0.,3.]})
    for history,shift in [([],0.),([2.],4.)]:
        wrapper=fixed_context_model(CausalToy(),pd.DataFrame({'x':history}));actual=wrapper.predict_proba(current);p=expit(current.x.to_numpy()+shift);np.testing.assert_allclose(actual[:,1],p,rtol=0,atol=1e-15)
    assert fixed_context_model(CausalToy(),pd.DataFrame({'x':[]})).predict_proba(current.iloc[:0]).shape==(0,2)
