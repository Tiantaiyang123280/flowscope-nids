"""Learn graph-role compatibility from normal topology and synthetic non-edges."""
from dataclasses import dataclass,field
from datetime import datetime,timezone
from pathlib import Path
import time,traceback
import joblib,numpy as np,pandas as pd
from sklearn.preprocessing import MinMaxScaler,StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier,HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
from .nf_extension import PROCESSED,BENCHMARK,NAME,IPS,numeric_frame,threshold_500,binary_metrics
from .nf_graph import graph_context
from .paths import RESEARCH
from .io import read_json,write_json,sha256


def synthetic_training_graph(frame,numeric,scaler,folds=8,seed=42):
    n=len(frame);nodes,codes=np.unique(np.concatenate([frame[c].astype(str).to_numpy() for c in IPS]),return_inverse=True)
    src=codes[:n];dst=codes[n:];pairs,frequency=np.unique(np.column_stack([src,dst]),axis=0,return_counts=True)
    possible=np.stack(np.meshgrid(np.arange(len(nodes)),np.arange(len(nodes)),indexing='ij'),axis=-1).reshape(-1,2)
    known=set(map(tuple,pairs.tolist()));negative=np.asarray([p for p in possible if tuple(p) not in known])
    x=np.clip(scaler.transform(numeric_frame(frame,numeric)),-10,10).astype(np.float32)
    rng=np.random.default_rng(seed);partition=rng.permutation(np.arange(n)%folds)
    means=[]
    for fold in [-1]+list(range(folds)):
        mask=np.ones(n,dtype=bool) if fold<0 else partition==fold
        incoming=dst[mask];count=np.bincount(incoming,minlength=len(nodes));h=np.zeros((len(nodes),len(numeric)))
        for col in range(len(numeric)):
            total=np.bincount(incoming,weights=x[mask,col],minlength=len(nodes));h[:,col]=np.divide(total,count,out=np.zeros(len(nodes)),where=count>0)
        positive=np.column_stack([h[pairs[:,0]],h[pairs[:,1]]]).astype(np.float32)
        corrupted=np.column_stack([h[negative[:,0]],h[negative[:,1]]]).astype(np.float32)
        # Different node names with identical numeric profiles must not create contradictory targets.
        as_bytes=lambda a:np.ascontiguousarray(a).view(np.dtype((np.void,a.shape[1]*a.dtype.itemsize))).ravel()
        keep=~np.isin(as_bytes(corrupted),as_bytes(positive));corrupted=corrupted[keep]
        if not len(corrupted):raise ValueError('No distinguishable synthetic non-edges')
        weight0=np.sqrt(frequency.astype(float));weight0/=weight0.sum()
        weight1=np.full(len(corrupted),1/len(corrupted))
        means.append((np.concatenate([positive,corrupted]),np.r_[np.zeros(len(positive),dtype=int),np.ones(len(corrupted),dtype=int)],np.r_[weight0,weight1]))
    return means,{'nodes':len(nodes),'observed_pairs':len(pairs),'all_possible_pairs':len(possible),'normal_edges':n}


@dataclass
class LinkGraphBundle:
    estimator:object
    numeric_features:list
    scaler:object
    threshold:float=0.
    metadata:dict=field(default_factory=dict)
    requires_whole_graph:bool=True

    def anomaly_score(self,frame):
        x,inverse,_,_=graph_context(frame,self.numeric_features,self.scaler)
        return np.asarray(self.estimator.predict_proba(x)[:,1],dtype=np.float32)[inverse]


def develop():
    manifest=read_json(PROCESSED/'manifest.json');plan={'protocol':NAME,'seed':42,'models':['extra_trees','hist_gradient_boosting','logistic'],
        'augmentation_folds':[0,8],'representation':'Same 98-dimensional incoming-mean source/destination graph features as nf_graph',
        'synthetic_targets':'Observed benign-training directed pairs target0; absent pairs of benign-training nodes target1. No actual attack training records or labels used.',
        'augmentation':'Full benign-training graph plus8 balanced random partitions, each approximating one-eighth of normal training traffic; no validation features used',
        'weights':'Within each graph replica, normal pair weights proportional to sqrt(normal flow frequency), synthetic-negative weights uniform; two target masses equal',
        'params':{'extra_trees':{'n_estimators':512,'max_features':.7,'min_samples_leaf':1,'n_jobs':4,'random_state':42},
                  'hist_gradient_boosting':{'max_iter':300,'max_leaf_nodes':15,'min_samples_leaf':20,'learning_rate':.05,'l2_regularization':1.,'early_stopping':False,'random_state':42},
                  'logistic':{'C':1.,'max_iter':1500,'random_state':42}},
        'threshold':'Released500float32 validation min/max grid; score>threshold; maximize binary Macro-F1',
        'selection':'Validation average precision, Macro-F1 tie break','score_semantics':'Probability of a synthetic non-edge under the auxiliary training task; not a calibrated attack probability',
        'identity_permission':'Training package stores numeric classifier/scaler only, no host-ID or pair-ID lookup; independent evaluation-node renaming must preserve predictions',
        'data_manifest_sha256':sha256(PROCESSED/'manifest.json'),'source_sha256':{n:sha256(Path(__file__).with_name(n)) for n in ['nf_link.py','nf_graph.py','nf_extension.py']},
        'test_performance_evaluated':False,'sota_claim_allowed':False,'declared_at':datetime.now(timezone.utc).isoformat()}
    file=RESEARCH/'nf_link_plan.json'
    if not file.exists():write_json(file,plan)
    else:
        old=read_json(file)
        if any(old.get(k)!=v for k,v in plan.items() if k!='declared_at'):raise ValueError('Graph link plan changed')
    frame=pd.read_parquet(PROCESSED/'raw_rows.parquet');ix=np.load(PROCESSED/'split-42.npz');fit=frame.iloc[ix['train_benign']];validation=frame.iloc[ix['validation']]
    scaler=MinMaxScaler().fit(numeric_frame(fit,manifest['edge_numeric_features']))
    replicas,fit_info=synthetic_training_graph(fit,manifest['edge_numeric_features'],scaler)
    rows=[]
    for folds in plan['augmentation_folds']:
        selected=replicas[:1] if folds==0 else replicas;x=np.concatenate([p[0] for p in selected]);y=np.concatenate([p[1] for p in selected]);weights=np.concatenate([p[2] for p in selected]);weights/=weights.mean()
        for family in plan['models']:
            id=f'graph_link_{family}_aug{folds}-42';dest=BENCHMARK/'runs'/id;dest.mkdir(parents=True,exist_ok=True);record_file=dest/'run.json';old=read_json(record_file)
            if old and old.get('status')=='complete' and old.get('plan_sha256')==sha256(file):rows.append(old);continue
            r={'id':id,'model':family,'augmentation_folds':folds,'seed':42,'evaluation':'validation','status':'running','benchmark':NAME,
               'task':'self_supervised_identity_invariant_graph_link_anomaly_detection','started_at':datetime.now(timezone.utc).isoformat(),'plan_sha256':sha256(file),
               'normal_training_edges':len(fit),'auxiliary_training_examples':len(x),'evaluation_rows':len(validation),'fit_graph':fit_info,'requires_whole_graph':True,'test_performance_evaluated':False}
            write_json(record_file,r);write_json(RESEARCH/'nf_link_progress.json',{'status':'fitting','model':family,'augmentation_folds':folds,'completed':len(rows),'total':6,'test_performance_evaluated':False});start=time.perf_counter()
            try:
                if family=='extra_trees':estimator=ExtraTreesClassifier(**plan['params'][family]);kwargs={'sample_weight':weights}
                elif family=='hist_gradient_boosting':estimator=HistGradientBoostingClassifier(**plan['params'][family]);kwargs={'sample_weight':weights}
                else:estimator=Pipeline([('scale',StandardScaler()),('classifier',LogisticRegression(**plan['params'][family]))]);kwargs={'classifier__sample_weight':weights}
                with threadpool_limits(limits=4):estimator.fit(x,y,**kwargs)
                fit_seconds=time.perf_counter()-start;model=LinkGraphBundle(estimator,manifest['edge_numeric_features'],scaler)
                score=model.anomaly_score(validation);threshold,_=threshold_500(validation.Label.to_numpy(),score);model.threshold=threshold;metrics=binary_metrics(validation.Label.to_numpy(),score,threshold)
                renamed=validation.copy();hosts=np.unique(np.concatenate([renamed[c].astype(str).to_numpy() for c in IPS]));mapping={v:'independent_host_'+str(len(hosts)-i) for i,v in enumerate(hosts)}
                for c in IPS:renamed[c]=renamed[c].astype(str).map(mapping)
                renamed_score=model.anomaly_score(renamed);np.testing.assert_allclose(renamed_score,score,rtol=2e-5,atol=1e-7);np.testing.assert_array_equal(renamed_score>threshold,score>threshold)
                model.metadata={'protocol':NAME,'plan_sha256':sha256(file),'seed':42,'family':family,'augmentation_folds':folds,'score_semantics':plan['score_semantics'],'training_scope':'Normal training graph and its synthetic non-edges only; no persistent host IDs'}
                path=dest/'model.joblib';joblib.dump(model,path,compress=3);reload=joblib.load(path).anomaly_score(validation);np.testing.assert_allclose(reload,score,rtol=2e-5,atol=1e-7)
                prediction=dest/'validation_predictions.parquet';pd.DataFrame({'source_row':validation.source_row.to_numpy(),'truth':validation.Label.to_numpy(),'anomaly_score':score,'prediction':(score>threshold).astype(np.int8)}).to_parquet(prediction,index=False)
                r.update(status='complete',finished_at=datetime.now(timezone.utc).isoformat(),metrics=metrics,threshold=threshold,train_seconds=fit_seconds,
                         train_seconds_scope='Auxiliary classifier fit only; common graph feature/replica construction not isolated per recipe',elapsed_seconds=time.perf_counter()-start,
                         model_path=str(path),model_sha256=sha256(path),prediction_path=str(prediction),prediction_sha256=sha256(prediction),
                         independent_host_renaming_max_difference=float(np.max(abs(score-renamed_score))),host_renaming_predictions_unchanged=True,
                         full_graph_reload_max_difference=float(np.max(abs(score-reload))),reproduction='python -m flowscope.nf_link')
                write_json(record_file,r);rows.append(r);print({'model':family,'folds':folds,'validation_macro_f1':metrics['macro_f1'],'validation_ap':metrics['pr_auc_average_precision']},flush=True)
            except Exception as exc:
                r.update(status='failed',error=str(exc),traceback=traceback.format_exc());write_json(record_file,r);raise
    ranking=sorted(rows,key=lambda r:(r['metrics']['pr_auc_average_precision'],r['metrics']['macro_f1']),reverse=True)
    result={'benchmark':NAME,'development_seed':42,'ranking':[{'run_id':r['id'],'macro_f1':r['metrics']['macro_f1'],'average_precision':r['metrics']['pr_auc_average_precision']} for r in ranking],
            'selected_development_run_id':ranking[0]['id'],'plan_sha256':sha256(file),'test_performance_evaluated':False,'sota_claim_allowed':False}
    write_json(RESEARCH/'nf_link_development.json',result);write_json(RESEARCH/'nf_link_progress.json',{'status':'complete',**result});return result


if __name__=='__main__':
    from flowscope.nf_link import develop
    print(develop())
