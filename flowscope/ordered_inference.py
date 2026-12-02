"""Preserve finite causal context across file chunks and sample explanations."""
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import joblib
from .io import sha256
from .paths import resolve_record_path


def context_window(bundle):
    metadata=getattr(bundle,'metadata',{}) or {}
    if not metadata.get('requires_ordered_batch'):return 0
    window=metadata.get('context_window')
    if not isinstance(window,int) or not 1<=window<=4096:
        raise ValueError('顺序模型缺少有效的上下文窗口定义')
    return window


def predict_batches(bundle,frames):
    window=context_window(bundle);past=None
    for frame in frames:
        if not len(frame):continue
        prefix=0 if past is None else len(past)
        combined=frame if not prefix else pd.concat([past,frame],ignore_index=True)
        probability=np.asarray(bundle.predict_proba(combined),dtype=float)[prefix:]
        if probability.shape!=(len(frame),len(bundle.classes)) or not np.isfinite(probability).all():
            raise ValueError('模型输出与当前流量批次不一致')
        if window:past=combined.tail(window).copy()
        yield frame,probability


def input_window(path,row_position,window):
    if row_position<0:raise ValueError('记录位置必须非负')
    offset=0;past=None
    for batch in pq.ParquetFile(path).iter_batches(batch_size=10000):
        frame=batch.to_pandas();prefix=0 if past is None else len(past)
        combined=frame if not prefix else pd.concat([past,frame],ignore_index=True)
        if row_position<offset+len(frame):
            local=prefix+row_position-offset
            return combined.iloc[max(0,local-window):local+1].copy()
        if window:past=combined.tail(window).copy()
        offset+=len(frame)
    raise ValueError('原检测输入缺少该行')


class FixedCausalContext:
    """Explain current-row fields while holding its preceding flows fixed."""
    def __init__(self,bundle,preceding):
        from .sequence_context import CausalSequenceBundle
        from .sequence_confirmation import CausalSeedMeanBundle
        self._members=None
        if isinstance(bundle,CausalSeedMeanBundle) and context_window(bundle):
            self.raw_features=bundle.raw_features;self.classes=bundle.classes
            self.preceding=preceding.tail(context_window(bundle))[self.raw_features].copy()
            members=[]
            for path,digest in zip(bundle.member_paths,bundle.member_sha256):
                assert sha256(resolve_record_path(path))==digest
                members.append(FixedCausalContext(joblib.load(resolve_record_path(path)),self.preceding))
            self._members=members;self.metadata={'fixed_context_rows':len(self.preceding)}
            return
        if not isinstance(bundle,CausalSequenceBundle) or not bundle.context:
            raise ValueError('该顺序模型尚不支持固定上下文解释')
        self.original=bundle;self.raw_features=bundle.raw_features;self.classes=bundle.classes
        self.preceding=preceding.tail(context_window(bundle))[self.raw_features].copy()
        self.metadata={'fixed_context_rows':len(self.preceding)}
        self._context_log=None

    def predict_proba(self,frame):
        if not len(frame):return np.empty((0,len(self.classes)))
        if self._members is not None:return np.mean([member.predict_proba(frame) for member in self._members],axis=0)
        bundle=self.original;raw=frame[self.raw_features]
        if not hasattr(bundle,'_cached_sources'):bundle.predict_proba(raw.iloc[:1])
        if self._context_log is None:
            if len(self.preceding):
                p=np.stack([source.predict_proba(self.preceding) for source in bundle._cached_sources],axis=1)
                logp=np.log(np.clip(p,1e-8,1)).astype(np.float32)
                previous=np.exp(logp.astype(float));previous/=previous.sum(2,keepdims=True)
                mean=previous.mean(0).reshape(30)
            else:mean=np.full(30,.1)
            self._context_log=np.log(np.clip(mean,1e-8,1)).astype(np.float32)
        p=np.stack([source.predict_proba(raw) for source in bundle._cached_sources],axis=1)
        own=np.log(np.clip(p,1e-8,1)).reshape(len(raw),30).astype(np.float32)
        features=np.column_stack([own,np.broadcast_to(self._context_log,(len(raw),30))]).astype(np.float32)
        meta=bundle.classifier.predict_proba(bundle.standardizer.transform(features))
        if bundle.meta_weight==1:return meta
        return (1-bundle.meta_weight)*bundle._cached_reference.predict_proba(raw)+bundle.meta_weight*meta
