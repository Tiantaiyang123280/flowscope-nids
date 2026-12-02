"""Fixed-shape CPU query batches for the pinned, pointwise TabR inference path."""
from dataclasses import dataclass,field
import numpy as np
import pandas as pd


@dataclass
class StableTabRBundle:
    base:object
    metadata:dict=field(default_factory=dict)

    @property
    def raw_features(self):return self.base.raw_features

    @property
    def classes(self):return self.base.classes

    @property
    def engineered(self):return self.base.engineered

    def predict_proba(self,frame):
        parts=[]
        for start in range(0,len(frame),512):
            chunk=frame.iloc[start:start+512];n=len(chunk)
            if n<512:chunk=pd.concat([chunk,chunk.iloc[[-1]].loc[chunk.index[-1:].repeat(512-n)]],ignore_index=True)
            parts.append(self.base.predict_proba(chunk)[:n])
        return np.concatenate(parts)
