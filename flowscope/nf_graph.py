"""Identity-invariant one-hop graph anomaly baselines on the pinned NF protocol."""
from dataclasses import dataclass,field
from datetime import datetime,timezone
from pathlib import Path
import time,traceback
import joblib,numpy as np,pandas as pd,faiss
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import IsolationForest
from threadpoolctl import threadpool_limits
from .nf_extension import PROCESSED,BENCHMARK,NAME,IPS,numeric_frame,threshold_500,binary_metrics
from .paths import RESEARCH
from .io import read_json,write_json,sha256


def graph_context(frame,numeric,scaler):
    """Concatenate source/destination incoming-edge means, without retaining IDs."""
    n=len(frame);addresses=np.concatenate([frame[IPS[0]].astype(str).to_numpy(),frame[IPS[1]].astype(str).to_numpy()])
    nodes,codes=np.unique(addresses,return_inverse=True);src=codes[:n];dst=codes[n:]
    x=np.clip(scaler.transform(numeric_frame(frame,numeric)),-10,10).astype(np.float32)
    count=np.bincount(dst,minlength=len(nodes));means=np.zeros((len(nodes),len(numeric)),dtype=np.float64)
    for col in range(len(numeric)):
        total=np.bincount(dst,weights=x[:,col],minlength=len(nodes));means[:,col]=np.divide(total,count,out=np.zeros(len(nodes)),where=count>0)
    pairs,inverse,frequency=np.unique(np.column_stack([src,dst]),axis=0,return_inverse=True,return_counts=True)
    representation=np.column_stack([means[pairs[:,0]],means[pairs[:,1]]]).astype(np.float32)
    return representation,inverse,frequency,{'nodes':len(nodes),'directed_pairs':len(pairs),'edges':n}


@dataclass
class GraphSupportBundle:
    method:str
    numeric_features:list
    scaler:object
    prototypes:np.ndarray
    center:np.ndarray
    scale:np.ndarray
    precision:object=None
    estimator:object=None
    threshold:float=0.
    metadata:dict=field(default_factory=dict)
    requires_whole_graph:bool=True

    def anomaly_score(self,frame):
        representation,inverse,_,_=graph_context(frame,self.numeric_features,self.scaler)
        z=((representation-self.center)/self.scale).astype(np.float32)
        if self.method.startswith('prototype'):
            faiss.omp_set_num_threads(4);index=faiss.IndexFlatL2(z.shape[1]);index.add(np.ascontiguousarray(self.prototypes))
            distances=index.search(np.ascontiguousarray(z),1)[0][:,0];score=np.log1p(np.maximum(distances,0))
        elif self.method=='mahalanobis':
            score=np.log1p(np.maximum(np.einsum('ij,jk,ik->i',z.astype(float),self.precision,z.astype(float)),0))
        elif self.method=='isolation_forest':score=-self.estimator.score_samples(z)
        else:raise ValueError('Unknown graph support method')
        return np.asarray(score,dtype=np.float32)[inverse]


def develop():
    manifest=read_json(PROCESSED/'manifest.json')
    if not manifest:raise ValueError('Prepare the separate NF protocol first')
    plan={'protocol':NAME,'seed':42,'methods':['prototype_raw','prototype_standardized','mahalanobis','isolation_forest'],
          'representation':'For each graph separately, incoming mean of49 normalized edge attributes per node; concatenate source/destination node vectors. Labels and timestamps do not enter aggregation.',
          'identity_permission':'No learned IP-ID lookup. Training package retains numeric prototypes/normal statistics only; independent evaluation-graph node renaming must preserve all scores.',
          'context_permission':'Whole unlabeled validation/test graph context is available, matching the released full-neighbor evaluation operator; this is not pointwise CSV inference.',
          'normalization':'MinMax fitted on benign-training raw49; clip evaluation to[-10,10]. Standardization and covariance fitted using benign-training pair frequencies only.',
          'ridge_covariance':.001,'isolation_forest':{'n_estimators':256,'max_samples':4096,'n_jobs':4,'random_state':42},'normal_prototype_resample_rows':32768,
          'scores':'log1p nearest squared distance or log1p regularized Mahalanobis distance; IsolationForest negative score_samples',
          'threshold':'Released500float32 validation min/max grid, first maximum binary Macro-F1','selection':'Validation average precision, Macro-F1 tie break',
          'data_manifest_sha256':sha256(PROCESSED/'manifest.json'),'code_sha256':sha256(Path(__file__)),'nf_helper_sha256':sha256(Path(__file__).with_name('nf_extension.py')),
          'test_performance_evaluated':False,'published_sota_claim_allowed':False,'declared_at':datetime.now(timezone.utc).isoformat()}
    file=RESEARCH/'nf_graph_plan.json'
    if not file.exists():write_json(file,plan)
    else:
        old=read_json(file)
        if any(old.get(k)!=v for k,v in plan.items() if k!='declared_at'):raise ValueError('NF graph plan changed')
    frame=pd.read_parquet(PROCESSED/'raw_rows.parquet');ix=np.load(PROCESSED/'split-42.npz');fit=frame.iloc[ix['train_benign']];validation=frame.iloc[ix['validation']]
    scaler=MinMaxScaler().fit(numeric_frame(fit,manifest['edge_numeric_features']))
    representation,inverse,frequency,fit_info=graph_context(fit,manifest['edge_numeric_features'],scaler)
    center=np.average(representation,axis=0,weights=frequency);variance=np.average(np.square(representation-center),axis=0,weights=frequency)
    scale=np.sqrt(variance);scale[scale<1e-8]=1.
    rows=[]
    for method in plan['methods']:
        id='graph_'+method+'-42';dest=BENCHMARK/'runs'/id;dest.mkdir(parents=True,exist_ok=True);record_file=dest/'run.json';old=read_json(record_file)
        if old and old.get('status')=='complete' and old.get('plan_sha256')==sha256(file):rows.append(old);continue
        r={'id':id,'model':method,'seed':42,'evaluation':'validation','status':'running','benchmark':NAME,'task':'identity_invariant_graph_anomaly_detection',
           'started_at':datetime.now(timezone.utc).isoformat(),'plan_sha256':sha256(file),'train_rows':len(fit),'evaluation_rows':len(validation),'test_performance_evaluated':False,
           'requires_whole_graph':True,'feature_count':98,'raw_edge_feature_count':49,'fit_graph':fit_info}
        write_json(record_file,r);write_json(RESEARCH/'nf_graph_progress.json',{'status':'fitting','method':method,'completed':len(rows),'total':4,'test_performance_evaluated':False});start=time.perf_counter()
        try:
            mu=np.zeros_like(center) if method=='prototype_raw' else center.copy();sd=np.ones_like(scale) if method=='prototype_raw' else scale.copy()
            z=((representation-mu)/sd).astype(np.float32);precision=None;estimator=None
            if method=='mahalanobis':
                covariance=(z.astype(float).T*frequency)@z.astype(float)/frequency.sum()
                ridge=plan['ridge_covariance']*max(float(np.trace(covariance)/len(center)),1e-12)
                precision=np.linalg.inv(covariance+ridge*np.eye(len(center)))
            if method=='isolation_forest':
                rng=np.random.default_rng(42);sample=rng.choice(len(z),size=plan['normal_prototype_resample_rows'],p=frequency/frequency.sum())
                estimator=IsolationForest(**plan['isolation_forest'])
                with threadpool_limits(limits=4):estimator.fit(z[sample])
            model=GraphSupportBundle(method,manifest['edge_numeric_features'],scaler,z.copy(),mu,sd,precision,estimator)
            score=model.anomaly_score(validation);threshold,_=threshold_500(validation.Label.to_numpy(),score);model.threshold=threshold
            metrics=binary_metrics(validation.Label.to_numpy(),score,threshold)
            # Full independent renaming of validation hosts, without updating training package.
            renamed=validation.copy();values=np.unique(np.concatenate([renamed[c].astype(str).to_numpy() for c in IPS]));rng=np.random.default_rng(2026);permutation=rng.permutation(len(values))
            mapping={v:'renamed_node_'+str(permutation[i]) for i,v in enumerate(values)}
            for c in IPS:renamed[c]=renamed[c].astype(str).map(mapping)
            renamed_score=model.anomaly_score(renamed);np.testing.assert_allclose(score,renamed_score,rtol=2e-5,atol=1e-7)
            np.testing.assert_array_equal(score>threshold,renamed_score>threshold)
            model.metadata={'protocol':NAME,'seed':42,'plan_sha256':sha256(file),'scope':'Training numeric statistics only; no persistent node identities; full graph needed at inference'}
            weights=dest/'model.joblib';joblib.dump(model,weights,compress=3)
            # A subset is a different graph; reload on the entire validation graph.
            reloaded=joblib.load(weights).anomaly_score(validation);np.testing.assert_allclose(reloaded,score,rtol=2e-5,atol=1e-7)
            prediction=dest/'validation_predictions.parquet';pd.DataFrame({'source_row':validation.source_row.to_numpy(),'truth':validation.Label.to_numpy(),'anomaly_score':score,'prediction':(score>threshold).astype(np.int8)}).to_parquet(prediction,index=False)
            r.update(status='complete',finished_at=datetime.now(timezone.utc).isoformat(),metrics=metrics,threshold=threshold,elapsed_seconds=time.perf_counter()-start,
                     model_path=str(weights),model_sha256=sha256(weights),prediction_path=str(prediction),prediction_sha256=sha256(prediction),
                     independent_host_renaming_max_difference=float(np.max(abs(score-renamed_score))),host_renaming_predictions_unchanged=True,
                     full_graph_reload_max_difference=float(np.max(abs(score-reloaded))),reproduction='python -m flowscope.nf_graph')
            write_json(record_file,r);rows.append(r);print({'method':method,'validation_macro_f1':metrics['macro_f1'],'validation_ap':metrics['pr_auc_average_precision'],'independent_rename_difference':r['independent_host_renaming_max_difference']},flush=True)
        except Exception as exc:
            r.update(status='failed',error=str(exc),traceback=traceback.format_exc());write_json(record_file,r);raise
    ranking=sorted(rows,key=lambda r:(r['metrics']['pr_auc_average_precision'],r['metrics']['macro_f1']),reverse=True)
    result={'benchmark':NAME,'development_seed':42,'ranking':[{'run_id':r['id'],'macro_f1':r['metrics']['macro_f1'],'average_precision':r['metrics']['pr_auc_average_precision']} for r in ranking],
            'selected_development_run_id':ranking[0]['id'],'plan_sha256':sha256(file),'test_performance_evaluated':False,'sota_claim_allowed':False}
    write_json(RESEARCH/'nf_graph_development.json',result);write_json(RESEARCH/'nf_graph_progress.json',{'status':'complete',**result});return result


if __name__=='__main__':
    from flowscope.nf_graph import develop
    print(develop())
