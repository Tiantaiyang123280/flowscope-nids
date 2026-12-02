"""Pure causal sequence features from fixed source probabilities, never labels."""
from dataclasses import dataclass,field
import joblib
import numpy as np
from .data import CLASSES
from .io import sha256
from .paths import resolve_record_path

WINDOW=16


def sequence_features(log_probability,context):
    own=np.ascontiguousarray(log_probability,dtype=np.float32)
    if not context:return own
    if not len(own):return np.empty((0,60),dtype=np.float32)
    probability=np.exp(own.astype(float))
    probability=probability.reshape(len(own),3,10)
    probability/=probability.sum(axis=2,keepdims=True)
    probability=probability.reshape(len(own),30)
    cumulative=np.vstack([np.zeros((1,30)),np.cumsum(probability,axis=0)])
    end=np.arange(len(own));start=np.maximum(0,end-WINDOW);denominator=end-start
    previous=np.full_like(probability,.1)
    nonempty=denominator>0
    previous[nonempty]=(cumulative[end[nonempty]]-cumulative[start[nonempty]])/denominator[nonempty,None]
    return np.ascontiguousarray(np.column_stack([own,np.log(np.clip(previous,1e-8,1))]),dtype=np.float32)


def training_features(log_probability,source_ids,fold_assignment,context):
    if not context:return sequence_features(log_probability,False)
    result=np.empty((len(log_probability),60),dtype=np.float32)
    assert len(np.unique(source_ids))==len(source_ids) and set(np.unique(fold_assignment))=={0,1,2}
    for fold in range(3):
        held=np.flatnonzero(fold_assignment==fold)
        ordered=held[np.argsort(np.asarray(source_ids)[held],kind='stable')]
        result[ordered]=sequence_features(log_probability[ordered],True)
    return result


@dataclass
class CausalSequenceBundle:
    classifier:object
    standardizer:object
    source_paths:list
    source_sha256:list
    raw_features:list
    context:bool
    reference_path:str
    reference_sha256:str
    meta_weight:float
    classes:list=field(default_factory=lambda:CLASSES.copy())
    metadata:dict=field(default_factory=dict)

    def __getstate__(self):return {k:v for k,v in self.__dict__.items() if not k.startswith('_cached')}

    def predict_proba(self,frame):
        if not hasattr(self,'_cached_sources'):
            for path,digest in zip(self.source_paths,self.source_sha256):assert sha256(resolve_record_path(path))==digest
            self._cached_sources=[joblib.load(resolve_record_path(p)) for p in self.source_paths]
            assert sha256(resolve_record_path(self.reference_path))==self.reference_sha256
            self._cached_reference=joblib.load(resolve_record_path(self.reference_path))
        if not len(frame):return np.empty((0,10))
        p=np.stack([source.predict_proba(frame) for source in self._cached_sources],axis=1)
        log_probability=np.log(np.clip(p,1e-8,1)).reshape(len(frame),30).astype(np.float32)
        x=sequence_features(log_probability,self.context)
        meta=self.classifier.predict_proba(self.standardizer.transform(x))
        if self.meta_weight==1:return meta
        return (1-self.meta_weight)*self._cached_reference.predict_proba(frame)+self.meta_weight*meta
