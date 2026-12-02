"""Pointwise student inference: no sequence teacher or neighboring records needed."""
from dataclasses import dataclass,field
import joblib
import numpy as np
import torch
from .data import CLASSES
from .io import sha256
from .paths import resolve_record_path


def network():
    return torch.nn.Sequential(torch.nn.Linear(30,128),torch.nn.ReLU(),torch.nn.Dropout(.1),
        torch.nn.Linear(128,64),torch.nn.ReLU(),torch.nn.Dropout(.1),torch.nn.Linear(64,10))


def predict(model,features):
    model.eval();x=np.ascontiguousarray(features,dtype=np.float32)
    if not len(x):return np.empty((0,10))
    result=[]
    with torch.inference_mode():
        for start in range(0,len(x),512):
            count=min(512,len(x)-start);padded=np.zeros((512,30),dtype=np.float32);padded[:count]=x[start:start+count]
            result.append(model(torch.from_numpy(padded)).softmax(-1).numpy()[:count].copy())
    return np.concatenate(result).astype(float)


@dataclass
class PointwiseDistilledBundle:
    state:dict
    standardizer:object
    source_paths:list
    source_sha256:list
    raw_features:list
    reference_path:str
    reference_sha256:str
    student_weight:float
    classes:list=field(default_factory=lambda:CLASSES.copy())
    metadata:dict=field(default_factory=dict)

    def __getstate__(self):return {k:v for k,v in self.__dict__.items() if not k.startswith('_cached')}

    def predict_proba(self,frame):
        torch.set_num_threads(4)
        if not hasattr(self,'_cached_network'):
            self._cached_network=network()
            self._cached_network.load_state_dict({k:torch.from_numpy(v.copy()) for k,v in self.state.items()})
            for path,digest in zip(self.source_paths,self.source_sha256):assert sha256(resolve_record_path(path))==digest
            self._cached_sources=[joblib.load(resolve_record_path(p)) for p in self.source_paths]
            assert sha256(resolve_record_path(self.reference_path))==self.reference_sha256
            self._cached_reference=joblib.load(resolve_record_path(self.reference_path))
        if not len(frame):return np.empty((0,10))
        p=np.stack([source.predict_proba(frame) for source in self._cached_sources],axis=1)
        logp=np.log(np.clip(p,1e-8,1)).reshape(len(frame),30).astype(np.float32)
        student=predict(self._cached_network,self.standardizer.transform(logp))
        if self.student_weight==1:return student
        return (1-self.student_weight)*self._cached_reference.predict_proba(frame)+self.student_weight*student
