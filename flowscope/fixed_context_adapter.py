"""Explain new finite-history models with the preceding real flows held fixed."""
import numpy as np
import pandas as pd
from .ordered_inference import context_window,FixedCausalContext as OptimizedFixedContext


class GenericFixedContext:
    def __init__(self,bundle,preceding):
        self.window=context_window(bundle)
        if not self.window:raise ValueError('模型没有定义顺序上下文')
        self.bundle=bundle;self.raw_features=bundle.raw_features;self.classes=bundle.classes
        self.preceding=preceding.tail(self.window)[self.raw_features].copy()
        self.metadata={'fixed_context_rows':len(self.preceding),'explanation_context':'preceding actual flows fixed for each perturbed current flow'}

    def predict_proba(self,frame):
        current=frame[self.raw_features]
        if not len(current):return np.empty((0,len(self.classes)))
        count=len(self.preceding)
        # At the file start, each query must retain the genuine shorter prefix.
        if count<self.window:
            return np.concatenate([self.bundle.predict_proba(pd.concat([self.preceding,current.iloc[[i]]],ignore_index=True))[-1:] for i in range(len(current))])
        output=[];block=count+1
        for start in range(0,len(current),256):
            part=current.iloc[start:start+256];joined=pd.concat([self.preceding,part],ignore_index=True)
            indices=np.tile(np.arange(block),len(part));ends=np.arange(len(part))*block+count;indices[ends]=count+np.arange(len(part))
            repeated=joined.iloc[indices].reset_index(drop=True)
            output.append(np.asarray(self.bundle.predict_proba(repeated),dtype=float)[ends])
        return np.concatenate(output)


def fixed_context_model(bundle,preceding):
    try:return OptimizedFixedContext(bundle,preceding)
    except ValueError as exc:
        if str(exc)!='该顺序模型尚不支持固定上下文解释':raise
        return GenericFixedContext(bundle,preceding)
