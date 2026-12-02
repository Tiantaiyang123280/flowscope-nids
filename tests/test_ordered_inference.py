import numpy as np
import pandas as pd
from flowscope.ordered_inference import predict_batches,FixedCausalContext
from flowscope.sequence_context import CausalSequenceBundle


class ToySource:
    def predict_proba(self,frame):
        z=frame.x.to_numpy()[:,None]*np.linspace(-.5,.5,10)[None,:]
        z-=z.max(1,keepdims=True);p=np.exp(z);return p/p.sum(1,keepdims=True)


class IdentityScaler:
    def transform(self,x):return x


class ToyMeta:
    def predict_proba(self,x):
        logits=x[:,:10]+.7*x[:,30:40];logits-=logits.max(1,keepdims=True)
        p=np.exp(logits);return p/p.sum(1,keepdims=True)


def bundle():
    model=CausalSequenceBundle(ToyMeta(),IdentityScaler(),[],[],['x'],True,'unused','unused',.5,
        metadata={'requires_ordered_batch':True,'context_window':16})
    model._cached_sources=[ToySource(),ToySource(),ToySource()];model._cached_reference=ToySource()
    return model


def test_chunk_boundaries_preserve_full_sequence():
    frame=pd.DataFrame({'x':np.sin(np.arange(43)/3)})
    expected=bundle().predict_proba(frame)
    for size in [1,7,20]:
        actual=np.vstack([p for _,p in predict_batches(bundle(),(frame.iloc[i:i+size] for i in range(0,len(frame),size)))])
        np.testing.assert_allclose(actual,expected,atol=1e-7,rtol=1e-6)


def test_conditional_explanation_holds_previous_records_fixed():
    frame=pd.DataFrame({'x':np.sin(np.arange(43)/3)});model=bundle();full=model.predict_proba(frame)
    for position in [0,1,15,16,25,42]:
        preceding=frame.iloc[max(0,position-16):position]
        conditional=FixedCausalContext(model,preceding)
        np.testing.assert_allclose(conditional.predict_proba(frame.iloc[position:position+1])[0],full[position],atol=1e-7,rtol=1e-6)
        queries=pd.DataFrame({'x':[-2.,-.3,.1,1.,3.]})
        actual=conditional.predict_proba(queries)
        expected=np.vstack([model.predict_proba(pd.concat([preceding,queries.iloc[i:i+1]],ignore_index=True))[-1] for i in range(len(queries))])
        np.testing.assert_allclose(actual,expected,atol=1e-7,rtol=1e-6)
