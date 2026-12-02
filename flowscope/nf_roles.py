"""Normal graph role prototypes and learned compatibility, without host names."""
from dataclasses import dataclass,field
from datetime import datetime,timezone
from pathlib import Path
import joblib,numpy as np,pandas as pd
from scipy.spatial.distance import cdist
from .nf_extension import PROCESSED,BENCHMARK,NAME,numeric_frame,threshold_500,binary_metrics,IPS
from .nf_graph import graph_context
from .paths import RESEARCH
from .io import read_json,write_json,sha256
from sklearn.preprocessing import MinMaxScaler


@dataclass
class RoleBundle:
    numeric_features:list
    scaler:object
    prototypes:np.ndarray
    allowed:np.ndarray
    center:np.ndarray
    scale:np.ndarray
    metric:str
    threshold:float=0.
    metadata:dict=field(default_factory=dict)
    requires_whole_graph:bool=True

    def anomaly_score(self,frame):
        x,inverse,_,_=graph_context(frame,self.numeric_features,self.scaler);d=len(self.numeric_features)
        src=(x[:,:d]-self.center)/self.scale;dst=(x[:,d:]-self.center)/self.scale;proto=(self.prototypes-self.center)/self.scale
        if self.metric=='cosine':
            normalize=lambda a:a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-12)
            a=cdist(normalize(src),normalize(proto),'sqeuclidean');b=cdist(normalize(dst),normalize(proto),'sqeuclidean')
        else:a=cdist(src,proto,'sqeuclidean');b=cdist(dst,proto,'sqeuclidean')
        i,j=a.argmin(1),b.argmin(1)
        # Conservative union when identical training profiles correspond to several hosts.
        return (~self.allowed[i,j]).astype(np.float32)[inverse]


def fit_roles(fit,numeric,standardized=False,metric='euclidean'):
    scaler=MinMaxScaler().fit(numeric_frame(fit,numeric));x,_,_,_=graph_context(fit,numeric,scaler);d=len(numeric)
    nodes,code=np.unique(np.concatenate([x[:,:d],x[:,d:]]),axis=0,return_inverse=True)
    src,dst=code[:len(x)],code[len(x):];allowed=np.zeros((len(nodes),len(nodes)),dtype=bool);allowed[src,dst]=True
    center=nodes.mean(0) if standardized else np.zeros(d);scale=nodes.std(0) if standardized else np.ones(d);scale[scale<1e-8]=1
    return RoleBundle(numeric,scaler,nodes,allowed,center,scale,metric)


def develop():
    plan={'benchmark':NAME,'seed':42,'recipes':[[s,m] for s in [False,True] for m in ['euclidean','cosine']],
          'training':'Normal training incoming-mean numeric node profiles collapsed on exact profile equality. Store normal profile-pair compatibility; no IP names retained.',
          'inference':'Independently map source/destination incoming-mean profiles to nearest normal numeric role; anomaly iff learned role pair absent. Identical training profiles use conservative adjacency union.',
          'selection':'Validation Macro-F1 then AP; threshold500float32 validation values as published protocol',
          'limitations':'Roles can act as fingerprints of the small synthetic network. Renaming invariance is not proof of cross-network generalization.',
          'source_sha256':sha256(Path(__file__)),'declared_at':datetime.now(timezone.utc).isoformat(),'test_performance_evaluated':False,'sota_claim_allowed':False}
    path=RESEARCH/'nf_roles_plan.json'
    if not path.exists():write_json(path,plan)
    else:
        old=read_json(path)
        if any(old.get(k)!=v for k,v in plan.items() if k!='declared_at'):raise ValueError('Role study plan changed')
    manifest=read_json(PROCESSED/'manifest.json');frame=pd.read_parquet(PROCESSED/'raw_rows.parquet');ix=np.load(PROCESSED/'split-42.npz');fit=frame.iloc[ix['train_benign']];v=frame.iloc[ix['validation']];rows=[]
    for standardized,metric in plan['recipes']:
        id=f'graph_roles_{metric}_standard{int(standardized)}-42';dest=BENCHMARK/'runs'/id;dest.mkdir(exist_ok=True,parents=True)
        model=fit_roles(fit,manifest['edge_numeric_features'],standardized,metric);score=model.anomaly_score(v);model.threshold,_=threshold_500(v.Label,score);metrics=binary_metrics(v.Label,score,model.threshold)
        renamed=v.copy();hosts=np.unique(np.concatenate([renamed[c].astype(str).to_numpy() for c in IPS]));mapping={h:f'renamed_{len(hosts)-i}' for i,h in enumerate(hosts)}
        for c in IPS:renamed[c]=renamed[c].astype(str).map(mapping)
        np.testing.assert_array_equal(model.anomaly_score(renamed),score)
        model.metadata={'protocol':NAME,'seed':42,'plan_sha256':sha256(path),'limitations':plan['limitations']}
        weights=dest/'model.joblib';joblib.dump(model,weights,compress=3);np.testing.assert_array_equal(joblib.load(weights).anomaly_score(v),score)
        prediction=dest/'validation_predictions.parquet';pd.DataFrame({'source_row':v.source_row.to_numpy(),'truth':v.Label.to_numpy(),'anomaly_score':score,'prediction':(score>model.threshold).astype(np.int8)}).to_parquet(prediction,index=False)
        r={'id':id,'status':'complete','benchmark':NAME,'evaluation':'validation','seed':42,'standardized':standardized,'metric':metric,'metrics':metrics,'threshold':model.threshold,
           'model_path':str(weights),'model_sha256':sha256(weights),'prediction_path':str(prediction),'prediction_sha256':sha256(prediction),'plan_sha256':sha256(path),
           'normal_numeric_roles':len(model.prototypes),'normal_role_compatibilities':int(model.allowed.sum()),'independent_host_renaming_unchanged':True,
           'test_performance_evaluated':False,'sota_claim_allowed':False,'finished_at':datetime.now(timezone.utc).isoformat()}
        write_json(dest/'run.json',r);rows.append(r);print(id,metrics['macro_f1'],metrics['confusion_matrix'],flush=True)
    ranking=sorted(rows,key=lambda r:(r['metrics']['macro_f1'],r['metrics']['pr_auc_average_precision']),reverse=True)
    result={'selected_run_id':ranking[0]['id'],'runs':rows,'test_performance_evaluated':False,'sota_claim_allowed':False};write_json(RESEARCH/'nf_roles_development.json',result);return result


if __name__=='__main__':
    from flowscope.nf_roles import develop
    result=develop();print('Selected',result['selected_run_id'])
