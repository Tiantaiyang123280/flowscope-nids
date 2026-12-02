"""Normal-only flow discrimination against independently permuted attributes."""
from dataclasses import dataclass,field
from datetime import datetime,timezone
from pathlib import Path
import time
import joblib,numpy as np,pandas as pd,psutil
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import ExtraTreesClassifier,HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
from .nf_extension import PROCESSED,BENCHMARK,NAME,numeric_frame,threshold_500,binary_metrics
from .paths import RESEARCH
from .io import read_json,write_json,sha256


@dataclass
class CopulaBundle:
    estimator:object
    numeric_features:list
    scaler:object
    threshold:float=0.
    metadata:dict=field(default_factory=dict)
    requires_whole_graph:bool=False

    def anomaly_score(self,frame):
        x=np.clip(self.scaler.transform(numeric_frame(frame,self.numeric_features)),-10,10).astype(np.float32)
        with threadpool_limits(limits=4):return np.asarray(self.estimator.predict_proba(x)[:,1],dtype=np.float32)


def develop():
    manifest=read_json(PROCESSED/'manifest.json')
    plan={'benchmark':NAME,'seed':42,'normal_sample_sizes':[50000,150000],
          'models':{'extra_trees':{'n_estimators':256,'max_depth':20,'min_samples_leaf':10,'max_features':.7,'n_jobs':4,'random_state':42},
                    'hist_gradient_boosting':{'max_iter':200,'max_leaf_nodes':31,'min_samples_leaf':30,'learning_rate':.1,'l2_regularization':1.,'early_stopping':False,'random_state':42}},
          'auxiliary_task':'Actual benign training rows target0; independently permute each of49 columns of the same benign sample for target1. Equal target sizes; no real attack training examples.',
          'representation':'49 numeric edge attributes only; no IP addresses, labels, record positions or timestamps',
          'selection':'Validation Macro-F1, AP tie break; all four fixed recipes disclosed. No official test scoring.',
          'threshold':'500float32 min/max validation thresholds, first best Macro-F1; score>threshold',
          'source_sha256':sha256(Path(__file__)),'data_manifest_sha256':sha256(PROCESSED/'manifest.json'),
          'declared_at':datetime.now(timezone.utc).isoformat(),'test_performance_evaluated':False,'sota_claim_allowed':False}
    file=RESEARCH/'nf_copula_plan.json'
    if not file.exists():write_json(file,plan)
    else:
        old=read_json(file)
        if any(old.get(k)!=v for k,v in plan.items() if k!='declared_at'):raise ValueError('Copula development plan changed')
    frame=pd.read_parquet(PROCESSED/'raw_rows.parquet');ix=np.load(PROCESSED/'split-42.npz');fit=frame.iloc[ix['train_benign']];v=frame.iloc[ix['validation']]
    before=time.perf_counter();scaler=MinMaxScaler().fit(numeric_frame(fit,manifest['edge_numeric_features']));common_seconds=time.perf_counter()-before;rows=[]
    for size in plan['normal_sample_sizes']:
        rng=np.random.default_rng(42);selected=rng.choice(len(fit),size=size,replace=False)
        normal=scaler.transform(numeric_frame(fit.iloc[selected],manifest['edge_numeric_features'])).astype(np.float32)
        synthetic=np.column_stack([rng.permutation(normal[:,i]) for i in range(normal.shape[1])]);x=np.concatenate([normal,synthetic]);y=np.r_[np.zeros(size,dtype=int),np.ones(size,dtype=int)]
        for family,params in plan['models'].items():
            id=f'normal_copula_{family}_{size}-42';dest=BENCHMARK/'runs'/id;dest.mkdir(exist_ok=True,parents=True);record=dest/'run.json';old=read_json(record)
            if old and old.get('status')=='complete' and old['plan_sha256']==sha256(file):rows.append(old);continue
            estimator=ExtraTreesClassifier(**params) if family=='extra_trees' else HistGradientBoostingClassifier(**params)
            write_json(RESEARCH/'nf_copula_progress.json',{'status':'fitting','model':family,'normal_sample_size':size,'completed':len(rows),'total':4,'test_performance_evaluated':False})
            start=time.perf_counter()
            with threadpool_limits(limits=4):estimator.fit(x,y)
            seconds=time.perf_counter()-start;model=CopulaBundle(estimator,manifest['edge_numeric_features'],scaler);score=model.anomaly_score(v)
            model.threshold,_=threshold_500(v.Label,score);metrics=binary_metrics(v.Label,score,model.threshold)
            model.metadata={'protocol':NAME,'seed':42,'plan_sha256':sha256(file),'score_semantics':'Synthetic attribute-permutation classifier score; not calibrated attack probability','training_scope':'Benign sampled rows and independently permuted benign columns only'}
            weights=dest/'model.joblib';joblib.dump(model,weights,compress=3);reload=joblib.load(weights).anomaly_score(v.iloc[:64]);np.testing.assert_allclose(reload,score[:64],rtol=2e-5,atol=1e-7)
            prediction=dest/'validation_predictions.parquet';pd.DataFrame({'source_row':v.source_row.to_numpy(),'truth':v.Label.to_numpy(),'anomaly_score':score,'prediction':(score>model.threshold).astype(np.int8)}).to_parquet(prediction,index=False)
            r={'id':id,'model':family,'family':'normal_copula_discriminator','benchmark':NAME,'status':'complete','seed':42,'evaluation':'validation','normal_sample_size':size,'auxiliary_fit_rows':2*size,
               'metrics':metrics,'threshold':model.threshold,'train_seconds':seconds,'common_normal_scaler_fit_seconds':common_seconds,'elapsed_seconds':time.perf_counter()-start,
               'peak_memory_mb':psutil.Process().memory_info().peak_wset/1024**2,'peak_memory_scope':'Windows process lifetime peak working set, including common loaded data and earlier recipes',
               'model_path':str(weights),'model_sha256':sha256(weights),'prediction_path':str(prediction),'prediction_sha256':sha256(prediction),'plan_sha256':sha256(file),
               'test_performance_evaluated':False,'sota_claim_allowed':False,'finished_at':datetime.now(timezone.utc).isoformat()}
            write_json(record,r);rows.append(r);print(id,metrics['macro_f1'],metrics['pr_auc_average_precision'],flush=True)
    ranking=sorted(rows,key=lambda r:(r['metrics']['macro_f1'],r['metrics']['pr_auc_average_precision']),reverse=True)
    result={'status':'complete','selected_run_id':ranking[0]['id'],'ranking':[{'id':r['id'],'macro_f1':r['metrics']['macro_f1'],'AP':r['metrics']['pr_auc_average_precision']} for r in ranking],
            'test_performance_evaluated':False,'sota_claim_allowed':False};write_json(RESEARCH/'nf_copula_development.json',result);write_json(RESEARCH/'nf_copula_progress.json',result);return result


if __name__=='__main__':
    from flowscope.nf_copula import develop
    print(develop())
