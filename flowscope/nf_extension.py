"""Separate NF-v3 benign-training anomaly protocol; never mixes UNSW ten-class runs."""
from dataclasses import dataclass,field
from datetime import datetime,timezone
from pathlib import Path
import argparse,time,traceback
import joblib,numpy as np,pandas as pd,torch,psutil
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import IsolationForest
from sklearn.metrics import confusion_matrix,precision_recall_fscore_support,average_precision_score,roc_auc_score
from threadpoolctl import threadpool_limits
from .paths import DATA,ARTIFACTS,RESEARCH
from .io import read_json,write_json,sha256

NAME='nf-unsw-v3-graphids-v1'
PROCESSED=DATA/'processed'/NAME
BENCHMARK=ARTIFACTS/'benchmarks'/NAME
IPS=['IPV4_SRC_ADDR','IPV4_DST_ADDR']
TIMES=['FLOW_START_MILLISECONDS','FLOW_END_MILLISECONDS']


def prepare():
    PROCESSED.mkdir(parents=True,exist_ok=True)
    raw=DATA/'raw/nf-unsw-nb15-v3';source=read_json(raw/'manifest.json');file=PROCESSED/'raw_rows.parquet'
    if not file.exists():
        if sha256(raw/'NF-UNSW-NB15-v3.csv')!=source['csv_sha256']:raise ValueError('NF-v3 raw source changed')
        frame=pd.read_csv(raw/'NF-UNSW-NB15-v3.csv')
        frame.insert(0,'source_row',np.arange(len(frame),dtype=np.int64))
        for col in IPS:frame[col]=frame[col].fillna('0').astype(str).astype('category')
        frame.Attack=frame.Attack.astype('category');frame.to_parquet(file,index=False)
    labels=pd.read_parquet(file,columns=['Label','Attack']);index=np.arange(len(labels));splits={}
    for seed in [24,42,2025,2026]:
        path=PROCESSED/f'split-{seed}.npz'
        if not path.exists():
            train,hold=train_test_split(index,test_size=.2,random_state=seed,stratify=labels.Attack)
            validation,test=train_test_split(hold,test_size=.5,random_state=seed,stratify=labels.Attack.iloc[hold])
            benign=train[labels.Label.to_numpy()[train]==0]
            np.savez_compressed(path,train_before_filter=train,train_benign=benign,validation=validation,test=test)
        ix=np.load(path)
        for a,b in [('train_before_filter','validation'),('train_before_filter','test'),('validation','test')]:
            if np.intersect1d(ix[a],ix[b]).size:raise ValueError('NF split leakage')
        if len(ix['train_before_filter'])+len(ix['validation'])+len(ix['test'])!=len(labels):raise ValueError('NF partition rows missing')
        if seed==42:
            # Re-run the exact DataFrame operation used by the pinned loader and compare row positions.
            a,b=train_test_split(labels,test_size=.2,random_state=seed,stratify=labels.Attack)
            c,d=train_test_split(b,test_size=.5,random_state=seed,stratify=b.Attack)
            np.testing.assert_array_equal(a.index,ix['train_before_filter']);np.testing.assert_array_equal(c.index,ix['validation']);np.testing.assert_array_equal(d.index,ix['test'])
        splits[str(seed)]={'sha256':sha256(path),'rows':{k:len(ix[k]) for k in ix.files},'all_indices_disjoint':True,'train_contains_only_benign':bool((labels.Label.iloc[ix['train_benign']]==0).all())}
    numeric=[c for c in source['columns'] if c not in IPS+TIMES+['Attack','Label']]
    if len(numeric)!=49:raise ValueError('GraphIDS edge attribute schema differs')
    manifest={'dataset':'NF-UNSW-NB15-v3','protocol':NAME,'task':'Binary anomaly detection, benign-only training and labeled validation threshold',
              'raw_csv_sha256':source['csv_sha256'],'prepared_sha256':sha256(file),'rows':len(labels),'splits':splits,'edge_numeric_features':numeric,
              'topology_fields':IPS,'excluded_predictors':TIMES+['source_row','Attack','Label'],
              'preprocessing':'Invalid/Inf numeric to0; benign-training MinMaxScaler, evaluation clipping[-10,10]',
              'row_order':'Original CSV positions saved. Pointwise scores are order-independent; source graph loader sorts by FLOW_START_MILLISECONDS and then uses its own seeded item shuffling.',
              'reference_loader':'research/sources/graphids_pinned/utils/dataloaders.py','reference_loader_sha256':sha256(RESEARCH/'sources/graphids_pinned/utils/dataloaders.py'),
              'dataframe_split_equivalence_checked_seed':42,'test_performance_evaluated':False,'prepared_at':datetime.now(timezone.utc).isoformat()}
    write_json(PROCESSED/'manifest.json',manifest);write_json(RESEARCH/'nf_protocol_preparation.json',manifest);return manifest


def numeric_frame(frame,names):return frame[names].replace([np.inf,-np.inf],np.nan).fillna(0).to_numpy(dtype=np.float64)


def threshold_500(labels,scores):
    scores=np.asarray(scores,dtype=np.float32);labels=np.asarray(labels,dtype=np.int64)
    candidates=torch.linspace(float(scores.min()),float(scores.max()),500).numpy()
    order=np.argsort(scores,kind='stable');prefix=np.r_[0,np.cumsum(labels[order])]
    cut=np.searchsorted(scores[order],candidates,side='right');fn=prefix[cut];tp=labels.sum()-fn;fp=len(labels)-cut-tp;tn=cut-fn
    denom1=2*tp+fp+fn;denom0=2*tn+fp+fn
    value=.5*(np.divide(2*tp,denom1,out=np.zeros(500),where=denom1>0)+np.divide(2*tn,denom0,out=np.zeros(500),where=denom0>0))
    best=int(np.argmax(value));return float(candidates[best]),float(value[best])


def binary_metrics(labels,scores,threshold):
    y=np.asarray(labels,dtype=int);scores=np.asarray(scores,dtype=np.float32);prediction=(scores>threshold).astype(int)
    p,r,f,s=precision_recall_fscore_support(y,prediction,labels=[0,1],zero_division=0)
    return {'macro_f1':float(f.mean()),'accuracy':float((prediction==y).mean()),'pr_auc_average_precision':float(average_precision_score(y,scores)),
            'roc_auc':float(roc_auc_score(y,scores)),'false_positive_rate':float(prediction[y==0].mean()),'attack_recall':float(prediction[y==1].mean()),
            'confusion_matrix':confusion_matrix(y,prediction,labels=[0,1]).tolist(),'per_class':[{'class':name,'precision':float(p[i]),'recall':float(r[i]),'f1':float(f[i]),'support':int(s[i])} for i,name in enumerate(['Benign','Attack'])]}


@dataclass
class NFSupportBundle:
    method:str
    numeric_features:list
    scaler:object
    known_endpoints:set
    pair_counts:dict
    training_rows:int
    estimator:object=None
    threshold:float=0.
    metadata:dict=field(default_factory=dict)

    def anomaly_score(self,frame):
        src=frame[IPS[0]].astype(str);dst=frame[IPS[1]].astype(str)
        unknown=(~src.isin(self.known_endpoints)|~dst.isin(self.known_endpoints)).to_numpy(dtype=np.float32)
        if self.method=='endpoint_novelty':return unknown
        pair=src.str.cat(dst,sep='>');frequency=pair.map(self.pair_counts).fillna(0).to_numpy(dtype=float)
        if self.method=='pair_novelty':return (frequency==0).astype(np.float32)
        if self.method=='pair_surprisal':return (-np.log((frequency+1)/(self.training_rows+len(self.pair_counts)+1))).astype(np.float32)
        x=np.clip(self.scaler.transform(numeric_frame(frame,self.numeric_features)),-10,10).astype(np.float32)
        if self.method=='isolation_forest':return (-self.estimator.score_samples(x)).astype(np.float32)
        outside=(np.maximum(-x,0)+np.maximum(x-1,0)).max(axis=1)
        if self.method=='numeric_support':return outside
        if self.method=='endpoint_and_numeric_support':return 2*unknown+outside/10
        raise ValueError('Unknown NF-v3 support method')


def develop():
    manifest=read_json(PROCESSED/'manifest.json') or prepare();BENCHMARK.mkdir(parents=True,exist_ok=True)
    plan={'protocol':NAME,'development_seed':42,'final_partition_and_fitting_seeds':[42,2025,2026],
          'methods':['endpoint_novelty','pair_novelty','pair_surprisal','numeric_support','endpoint_and_numeric_support','isolation_forest'],
          'isolation_forest':{'n_estimators':256,'max_samples':4096,'n_jobs':4,'random_state':42},
          'preprocessing':manifest['preprocessing'],'threshold':'Exactly 500 float32 torch.linspace validation score min/max values; first maximum binary Macro-F1, score>threshold',
          'selection':'Highest validation average precision; Macro-F1 breaks ties. GraphIDS uses validation average precision for checkpoint selection.',
          'scope':'Separate topology/support ablation and CPU baselines; not a local execution of the GraphIDS architecture and not a SOTA claim',
          'model_fitting_labels':'Benign training records only. Binary validation labels select threshold/model. Test scores remain sealed.',
          'data_manifest_sha256':sha256(PROCESSED/'manifest.json'),'code_sha256':sha256(Path(__file__)),
          'declared_at':datetime.now(timezone.utc).isoformat()}
    file=RESEARCH/'nf_development_plan.json'
    if not file.exists():write_json(file,plan)
    else:
        old=read_json(file)
        if any(old.get(k)!=v for k,v in plan.items() if k!='declared_at'):raise ValueError('NF development plan changed')
    frame=pd.read_parquet(PROCESSED/'raw_rows.parquet');ix=np.load(PROCESSED/'split-42.npz');fit=frame.iloc[ix['train_benign']];validation=frame.iloc[ix['validation']]
    x=numeric_frame(fit,manifest['edge_numeric_features']);scaler=MinMaxScaler().fit(x)
    endpoints=set(fit[IPS[0]].astype(str))|set(fit[IPS[1]].astype(str));pairs=fit[IPS[0]].astype(str).str.cat(fit[IPS[1]].astype(str),sep='>').value_counts().to_dict()
    rows=[]
    for method in plan['methods']:
        id=method+'-42';dest=BENCHMARK/'runs'/id;dest.mkdir(parents=True,exist_ok=True);record_file=dest/'run.json'
        old=read_json(record_file)
        if old and old.get('status')=='complete' and old.get('plan_sha256')==sha256(file):rows.append(old);continue
        r={'id':id,'model':method,'seed':42,'evaluation':'validation','status':'running','benchmark':NAME,'task':'binary_benign_training_anomaly_detection',
           'started_at':datetime.now(timezone.utc).isoformat(),'plan_sha256':sha256(file),'train_rows':len(fit),'evaluation_rows':len(validation),'test_performance_evaluated':False}
        write_json(record_file,r);write_json(RESEARCH/'nf_development_progress.json',{'status':'fitting','method':method,'completed':len(rows),'total':6,'test_performance_evaluated':False});start=time.perf_counter()
        try:
            estimator=None
            if method=='isolation_forest':
                estimator=IsolationForest(**plan['isolation_forest'])
                with threadpool_limits(limits=4):estimator.fit(scaler.transform(x).astype(np.float32))
            model=NFSupportBundle(method,manifest['edge_numeric_features'],scaler,endpoints,pairs,len(fit),estimator)
            fit_seconds=time.perf_counter()-start;score=model.anomaly_score(validation);threshold,_=threshold_500(validation.Label.to_numpy(),score);model.threshold=threshold
            metrics=binary_metrics(validation.Label.to_numpy(),score,threshold);model.metadata={'protocol':NAME,'seed':42,'plan_sha256':sha256(file),'fitting_scope':'Benign training rows only','threshold_scope':'Validation labels only'}
            weights=dest/'model.joblib';joblib.dump(model,weights,compress=3)
            sample=validation.head(64);np.testing.assert_allclose(joblib.load(weights).anomaly_score(sample),score[:64],rtol=2e-5,atol=1e-7)
            prediction=dest/'validation_predictions.parquet';pd.DataFrame({'source_row':validation.source_row.to_numpy(),'truth':validation.Label.to_numpy(),'anomaly_score':score,'prediction':(score>threshold).astype(np.int8)}).to_parquet(prediction,index=False)
            r.update(status='complete',finished_at=datetime.now(timezone.utc).isoformat(),metrics=metrics,threshold=threshold,train_seconds=fit_seconds,
                     train_seconds_scope='Incremental estimator fit only; shared source parsing, endpoint/pair counts and scaler construction are not isolated per candidate',
                     elapsed_seconds=time.perf_counter()-start,model_path=str(weights),model_sha256=sha256(weights),prediction_path=str(prediction),prediction_sha256=sha256(prediction),
                     known_endpoint_count=len(endpoints),known_directed_pair_count=len(pairs),reproduction='python -m flowscope.nf_extension develop')
            write_json(record_file,r);rows.append(r);print({'method':method,'validation_macro_f1':metrics['macro_f1'],'validation_ap':metrics['pr_auc_average_precision']},flush=True)
        except Exception as exc:
            r.update(status='failed',error=str(exc),traceback=traceback.format_exc());write_json(record_file,r);raise
    ranking=sorted(rows,key=lambda r:(r['metrics']['pr_auc_average_precision'],r['metrics']['macro_f1']),reverse=True)
    result={'benchmark':NAME,'development_seed':42,'ranking':[{'run_id':r['id'],'macro_f1':r['metrics']['macro_f1'],'average_precision':r['metrics']['pr_auc_average_precision']} for r in ranking],
            'selected_development_run_id':ranking[0]['id'],'plan_sha256':sha256(file),'test_performance_evaluated':False,'sota_claim_allowed':False}
    write_json(RESEARCH/'nf_development.json',result);write_json(RESEARCH/'nf_development_progress.json',{'status':'complete',**result});return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','develop']);args=parser.parse_args()
    from flowscope.nf_extension import prepare,develop
    print(prepare() if args.action=='prepare' else develop())
