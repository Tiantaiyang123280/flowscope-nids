"""CPU RBF Nystroem challenger with class-balanced training-only landmarks."""
from datetime import datetime,timezone
import time
import numpy as np
import psutil
from joblib import parallel_backend
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import QuantileTransformer,OneHotEncoder
from sklearn.kernel_approximation import Nystroem
from sklearn.metrics import pairwise_distances
from sklearn.linear_model import SGDClassifier
from threadpoolctl import threadpool_limits
from .data import CLASSES,CATEGORICAL,load_development
from .paths import ARTIFACTS,RESEARCH
from .io import read_json,write_json,sha256
from .modeling import KernelBundle,features
from .ensembles import publish


def run():
    fit,val,schema=load_development();raw=schema['features'];y=fit.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy()
    plan_file=RESEARCH/'kernel_v2_plan.json'
    plan={'method':'RBF Nystroem + averaged SGD one-vs-rest logistic classifiers','numeric':'Training median and training normal quantile transform',
          'categorical':'Training one-hot vocabulary, unknown ignored, categorical block multiplied by 2',
          'landmarks_per_class':64,'landmark_seed':42,'gamma_factors':[.5,1,2],'alpha':[1e-4,1e-5],'class_weight_power':.5,
          'sgd':{'max_iter':150,'tol':1e-4,'early_stopping':True,'validation_fraction':.1,'n_iter_no_change':12,'average':True,'random_state':42},
          'mapping_precision':'float64 landmark distances, Nystroem eigensystem and transform; float32 SGD inputs',
          'revision':'v2 addresses float32 batch-size-dependent Nystroem prediction drift; v1 artifacts retained and invalidated',
          'budget_seconds':3600,'scope':'Training and independent development validation only; not included in previous frozen cohort',
          'official_test_used_for_fitting_or_selection':False,'declared_at':datetime.now(timezone.utc).isoformat()}
    if not plan_file.exists():write_json(plan_file,plan)
    else:
        old=read_json(plan_file)
        if any(old.get(k)!=v for k,v in plan.items() if k!='declared_at'):raise ValueError('Kernel challenger plan differs')
    start=time.perf_counter();numeric=[c for c in raw if c not in CATEGORICAL]
    prep=ColumnTransformer([('numeric',Pipeline([('impute',SimpleImputer(strategy='median')),('quantile',QuantileTransformer(n_quantiles=1000,output_distribution='normal',subsample=1000000000,random_state=42))]),numeric),
                            ('categorical',OneHotEncoder(handle_unknown='ignore',sparse_output=False,dtype=np.float32),CATEGORICAL)],
                           transformer_weights={'numeric':1.,'categorical':2.},sparse_threshold=0)
    with parallel_backend('threading',n_jobs=4),threadpool_limits(limits=4):x=prep.fit_transform(features(fit,raw)).astype(np.float64)
    preprocessing_seconds=time.perf_counter()-start
    rng=np.random.default_rng(42);indices=np.concatenate([rng.choice(np.flatnonzero(y==c),min(64,int((y==c).sum())),replace=False) for c in range(len(CLASSES))])
    landmarks=x[indices];distance=pairwise_distances(landmarks,metric='sqeuclidean');bandwidth=float(np.median(distance[distance>0]));base_gamma=1/max(bandwidth,1e-12)
    counts=np.bincount(y,minlength=len(CLASSES));weights=(len(y)/(len(CLASSES)*counts))**.5;sample=weights[y];sample/=sample.mean()
    existing=[read_json(p) for p in (ARTIFACTS/'runs').glob('*/run.json')];published=[]
    for factor in [.5,1,2]:
        mapping_start=time.perf_counter()
        with parallel_backend('threading',n_jobs=4),threadpool_limits(limits=4):
            mapping=Nystroem(kernel='rbf',gamma=base_gamma*factor,n_components=len(indices),random_state=42,n_jobs=4).fit(landmarks)
            representation=mapping.transform(x).astype(np.float32)
        mapping_seconds=time.perf_counter()-mapping_start
        for alpha in [1e-4,1e-5]:
            if time.perf_counter()-start>3600:break
            key=f'rbf-kernel-v2-factor{factor}-alpha{alpha}';r=next((r for r in existing if r.get('research_key')==key and r['status']=='complete'),None)
            if not r:
                write_json(RESEARCH/'kernel_progress.json',{'status':'development_fitting','gamma_factor':factor,'alpha':alpha,'completed':len(published),'total':6,'official_test_used':False})
                model=SGDClassifier(loss='log_loss',alpha=alpha,n_jobs=4,**plan['sgd']);fit_start=time.perf_counter()
                with parallel_backend('threading',n_jobs=4),threadpool_limits(limits=4):model.fit(representation,y,sample_weight=sample)
                fit_seconds=time.perf_counter()-fit_start
                bundle=KernelBundle(prep,mapping,model,raw,stable_float64_mapping=True)
                metadata={'plan_sha256':sha256(plan_file),'gamma':base_gamma*factor,'gamma_factor':factor,'bandwidth_distance_median':bandwidth,
                          'alpha':alpha,'landmark_rows':len(indices),'landmark_source_ids':fit.id.to_numpy()[indices].tolist(),
                          'fit_scope':'Development training only; SGD stopping uses an internal training holdout, never outer-validation or official-test labels',
                          'classifier_fit_seconds':fit_seconds,'oof_used':False,'official_test_used_for_fitting_or_selection':False,
                          'probability_semantics':'Normalized one-vs-rest logistic scores, calibration measured independently'}
                r=publish(bundle,'kernel_classifier',val,[],metadata,fit_seconds)
                memory=psutil.Process().memory_info()
                r.update(research_key=key,train_rows=len(fit),feature_count=len(raw),raw_feature_count=len(raw),representation_dimension=len(indices),
                         weight_power=.5,preprocessing_seconds=preprocessing_seconds,mapping_seconds=mapping_seconds,
                         train_seconds_scope='Classifier fit only; separately measured shared preprocessing and per-gamma mapping costs must also be considered',
                         peak_rss_mb=getattr(memory,'peak_wset',memory.rss)/1024**2,peak_rss_scope='Lifetime process peak including shared representations and earlier fits',
                         reproduction='python -m flowscope.kernel_challenger')
                write_json(ARTIFACTS/'runs'/r['id']/'run.json',r)
            published.append(r);print({'run':r['id'],'gamma_factor':factor,'alpha':alpha,'development_macro_f1':r['metrics']['macro_f1']},flush=True)
    result={'run_ids':[r['id'] for r in published],'completed_configurations':len(published),'predeclared_configurations':6,
            'best_development_run_id':max(published,key=lambda r:r['metrics']['macro_f1'])['id'] if published else None,
            'elapsed_seconds':time.perf_counter()-start,'official_test_evaluated_for_this_method':False,'plan_sha256':sha256(plan_file)}
    write_json(RESEARCH/'kernel_development.json',result);write_json(RESEARCH/'kernel_progress.json',{'status':'complete',**result});return result


if __name__=='__main__':print(run())
