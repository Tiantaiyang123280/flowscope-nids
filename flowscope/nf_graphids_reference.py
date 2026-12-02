"""CPU checkpoint replay with explicit DGL operator portability limitations."""
from pathlib import Path
from datetime import datetime,timezone
import argparse, io, pickle, time, ast
import numpy as np,pandas as pd,torch
from sklearn.preprocessing import MinMaxScaler
from .vendor.graphids_transformer import TransformerAutoencoder
from .nf_extension import PROCESSED,BENCHMARK,NAME,IPS,numeric_frame,binary_metrics,threshold_500
from .paths import RESEARCH
from .io import read_json,write_json,sha256


class RestrictedScaler(pickle.Unpickler):
    def find_class(self,module,name):
        allowed={('sklearn.preprocessing._data','MinMaxScaler'):MinMaxScaler,
                 ('numpy.core.multiarray','_reconstruct'):np._core.multiarray._reconstruct,
                 ('numpy._core.multiarray','_reconstruct'):np._core.multiarray._reconstruct,
                 ('numpy','ndarray'):np.ndarray,('numpy','dtype'):np.dtype}
        if (module,name) not in allowed:raise ValueError(f'Unexpected serialized scaler global: {module}.{name}')
        return allowed[(module,name)]


def load_reference():
    root=RESEARCH/'sources/graphids_weights'
    scaler=RestrictedScaler(io.BytesIO((root/'scaler_NF-UNSW-NB15-v3.pkl').read_bytes())).load()
    checkpoint=torch.load(root/'GraphIDS_NF-UNSW-NB15-v3.ckpt',map_location='cpu',weights_only=True)
    state=checkpoint['model_state_dict']
    transformer=TransformerAutoencoder(96,48,4,1,0.,512,'None',.15)
    transformer.load_state_dict({k[len('transformer.'):]:v for k,v in state.items() if k.startswith('transformer.')},strict=True)
    transformer.eval()
    return scaler,checkpoint,transformer


def score_reference(frame,scaler,checkpoint,transformer,seed=42):
    """One-hop full-neighbor mean + released Transformer, fresh sampler epoch0."""
    frame=frame.sort_values('FLOW_START_MILLISECONDS');n=len(frame)
    hosts,codes=np.unique(np.concatenate([frame[c].astype(str).to_numpy() for c in IPS]),return_inverse=True)
    src,dst=codes[:n],codes[n:]
    x=np.clip(scaler.transform(frame[list(scaler.feature_names_in_)].replace([np.inf,-np.inf],np.nan).fillna(0)),-10,10).astype(np.float32)
    # Algebra matches copy_e/mean, but CPU accumulation order is not claimed bitwise-equivalent to native DGL/CUDA.
    total=torch.zeros((len(hosts),49),dtype=torch.float32)
    total.index_add_(0,torch.from_numpy(dst),torch.from_numpy(x))
    count=torch.bincount(torch.from_numpy(dst),minlength=len(hosts)).clamp_min(1).float().reshape(-1,1)
    h=total/count;s=checkpoint['model_state_dict']
    h=torch.relu(torch.nn.functional.linear(h,s['encoder.layers.0.fc_neigh.weight'],s['encoder.layers.0.fc_neigh.bias']))
    edge=torch.nn.functional.linear(torch.cat([h[src],h[dst]],dim=1),s['encoder.layers.0.fc_edge.weight'],s['encoder.layers.0.fc_edge.bias'])
    generator=torch.Generator().manual_seed(seed);permutation=torch.randperm(n,generator=generator)
    ordered=edge[permutation];errors=[]
    with torch.inference_mode():
        for offset in range(0,n,16384):
            part=ordered[offset:offset+16384];windows=(len(part)+511)//512
            batch=torch.zeros((windows,512,96));mask=torch.zeros_like(batch,dtype=torch.bool)
            batch.reshape(-1,96)[:len(part)]=part;mask.reshape(-1,96)[:len(part)]=True
            out=transformer(batch,mask);err=((out-batch)**2).mean(-1).reshape(-1)[:len(part)]
            errors.append(err.cpu().numpy())
    score=np.concatenate(errors);source=frame.source_row.to_numpy()[permutation.numpy()]
    return source,frame.Label.to_numpy()[permutation.numpy()],score


def validate():
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    root=RESEARCH/'sources/graphids_weights';scaler,checkpoint,transformer=load_reference()
    names=['nf_graphids_reference.py','vendor/graphids_transformer.py']
    plan={'benchmark':NAME,'evaluation':'validation','partition_seed':42,'sampler_seed':42,'sampler_epoch':0,
          'checkpoint_sha256':sha256(root/'GraphIDS_NF-UNSW-NB15-v3.ckpt'),'scaler_sha256':sha256(root/'scaler_NF-UNSW-NB15-v3.pkl'),
          'source_sha256':{n:sha256(Path(__file__).parent/n) for n in names},
          'original_checkpoint_threshold':float(checkpoint['threshold']),
          'qualification':'Portable CPU algebraic replay, not a native DGL/CUDA reproduction. Published checkpoint seed is not explicitly released; seed42 agrees with all released scaler extrema.',
          'selection':'No fitted parameters changed. Original checkpoint threshold is primary; validation-optimal threshold reported only as diagnostic.',
          'test_performance_evaluated':False,'sota_claim_allowed':False,'declared_at':datetime.now(timezone.utc).isoformat()}
    path=RESEARCH/'graphids_portable_plan.json'
    if path.exists():
        old=read_json(path)
        if any(old.get(k)!=v for k,v in plan.items() if k!='declared_at'):raise ValueError('Portable replay plan changed')
    else:write_json(path,plan)
    original=ast.parse((RESEARCH/'sources/graphids_pinned/models/GraphIDS.py').read_text(encoding='utf-8'))
    vendor=ast.parse((Path(__file__).parent/'vendor/graphids_transformer.py').read_text(encoding='utf-8'))
    original_classes={n.name:ast.dump(n,include_attributes=False) for n in original.body if isinstance(n,ast.ClassDef)}
    for n in vendor.body:
        if isinstance(n,ast.ClassDef):assert ast.dump(n,include_attributes=False)==original_classes[n.name]
    start=time.perf_counter();frame=pd.read_parquet(PROCESSED/'raw_rows.parquet');ix=np.load(PROCESSED/'split-42.npz')
    source,labels,scores=score_reference(frame.iloc[ix['validation']],scaler,checkpoint,transformer,42)
    metrics=binary_metrics(labels,scores,float(checkpoint['threshold']));optimal,_=threshold_500(labels,scores)
    dest=BENCHMARK/'reference_portable';dest.mkdir(exist_ok=True,parents=True);prediction=dest/'validation42.parquet'
    pd.DataFrame({'source_row':source,'truth':labels,'anomaly_score':scores,'prediction':(scores>float(checkpoint['threshold'])).astype(np.int8)}).to_parquet(prediction,index=False)
    r={'status':'complete','plan_sha256':sha256(path),'metrics_original_threshold':metrics,'diagnostic_validation_threshold':optimal,
       'diagnostic_validation_metrics':binary_metrics(labels,scores,optimal),'prediction_path':str(prediction),'prediction_sha256':sha256(prediction),
       'elapsed_seconds':time.perf_counter()-start,'transformer_AST_classes_unchanged':True,'native_DGL_executed':False,
       'qualification':plan['qualification'],'test_performance_evaluated':False,'sota_claim_allowed':False,'finished_at':datetime.now(timezone.utc).isoformat()}
    write_json(RESEARCH/'graphids_portable_validation.json',r);return r


if __name__=='__main__':
    from flowscope.nf_graphids_reference import validate
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['validate']);parser.parse_args()
    result=validate();print(result)
