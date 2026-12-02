"""Pointwise TCP sequence decomposition before downstream float32 conversion."""
from dataclasses import dataclass,field
import numpy as np
import pandas as pd
from .data import CLASSES
from .modeling import features


def build_precision_features(frame,raw_features):
    out=features(frame,raw_features,True)
    parts={}
    for name in ['stcpb','dtcpb']:
        value=out[name].to_numpy(dtype=np.float64)
        valid=np.isfinite(value)&(value>=0)&(value<2**32)&(value==np.floor(value))
        value=np.where(valid,value,np.nan);parts[name]=value
        out['fe_tcp_'+name+'_high16']=np.floor(value/65536)
        out['fe_tcp_'+name+'_low16']=value%65536
        out['fe_tcp_'+name+'_low8']=value%256
    out['fe_tcp_low16_delta']=(parts['stcpb']-parts['dtcpb'])%65536
    out['fe_tcp_low16_match']=np.where(np.isfinite(parts['stcpb'])&np.isfinite(parts['dtcpb']),
        (parts['stcpb']%65536==parts['dtcpb']%65536).astype(float),np.nan)
    return out


@dataclass
class PrecisionBaseBundle:
    base:object
    raw_features:list
    classes:list=field(default_factory=lambda:CLASSES.copy())
    engineered:bool=True
    metadata:dict=field(default_factory=dict)

    def transform(self,frame):return self.base.transform(build_precision_features(frame,self.raw_features))
    def predict_proba(self,frame):return np.asarray(self.base.estimator.predict_proba(self.transform(frame)),dtype=float)
    def feature_names(self):return self.base.feature_names()
