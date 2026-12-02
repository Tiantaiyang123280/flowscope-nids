"""Training-OOF focal sample weighting; fixed-tree-count development ablation."""
from datetime import datetime,timezone
import os
import time
import numpy as np
import psutil
from threadpoolctl import threadpool_limits
from .paths import ARTIFACTS,RESEARCH
from .data import CLASSES,load_development
from .modeling import ModelBundle,load_bundle,make_estimator
from .ensembles import publish
from .io import read_json,write_json,sha256


def develop():
    source=read_json(ARTIFACTS/'runs/lightgbm-fe-42-df2dd39/run.json')
    evidence=read_json(RESEARCH/'ensemble_development.json')
    path=next(p for p in (ARTIFACTS/'predictions').glob('oof-*.npz') if sha256(p)==evidence['oof_sha256'])
    fit,val,schema=load_development();y=fit.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy()
    saved=np.load(path)
    if not np.array_equal(saved['source_id'],fit.id.to_numpy()) or not np.array_equal(saved['truth'],y):raise ValueError('OOF row/label identity differs from development training')
    q=saved['probabilities'].reshape(len(fit),len(evidence['source_run_ids']),len(CLASSES)).mean(axis=1)
    difficulty=np.clip(1-q[np.arange(len(y)),y],.05,1.)
    base=load_bundle(source['model_path']);x=base.transform(fit)
    parameters={**source['params'],'n_estimators':source['best_iteration'],'n_jobs':4}
    plan_file=RESEARCH/'hard_samples_plan.json'
    plan={'source_run_id':source['id'],'oof_sha256':sha256(path),'oof_source_ids':evidence['source_run_ids'],'gammas':[0,.5,1,2],
          'formula':'class_frequency_weight_power_0.5 * clip(1-mean_training_OOF_true_class_probability,0.05,1)^gamma; normalize mean weight to 1',
          'fixed_params':parameters,'fit_scope':'Development training only, fixed preprocessor and boosting count; no validation early stopping',
          'official_test_used_for_fitting_or_selection':False,'not_part_of_existing_frozen_cohort':True,'declared_at':datetime.now(timezone.utc).isoformat()}
    if not plan_file.exists():write_json(plan_file,plan)
    else:
        old=read_json(plan_file)
        if any(old.get(k)!=v for k,v in plan.items() if k!='declared_at'):raise ValueError('Hard-sample plan must not change')
    counts=np.bincount(y,minlength=len(CLASSES));class_weight=(len(y)/(len(CLASSES)*counts))**source['weight_power']
    records=[read_json(p) for p in (ARTIFACTS/'runs').glob('*/run.json')];published=[]
    for gamma in [0,.5,1,2]:
        key=f'training-oof-focal-v1-gamma{gamma}';r=next((r for r in records if r.get('research_key')==key and r['status']=='complete'),None)
        if not r:
            write_json(RESEARCH/'hard_samples_progress.json',{'status':'development_fitting','gamma':gamma,'pid':os.getpid(),'official_test_used':False})
            weights=class_weight[y]*(difficulty**gamma);weights/=weights.mean()
            estimator=make_estimator('lightgbm',42,parameters);start=time.perf_counter()
            with threadpool_limits(limits=4):estimator.fit(x,y,sample_weight=weights)
            seconds=time.perf_counter()-start
            bundle=ModelBundle(estimator,base.preprocessor,base.raw_features,engineered=base.engineered,selected=base.selected)
            metadata={'gamma':gamma,'fixed_params':parameters,'oof_sha256':sha256(path),'plan_sha256':sha256(plan_file),'fit_scope':plan['fit_scope'],
                      'official_test_used_for_fitting_or_selection':False,'sample_weight_min':float(weights.min()),'sample_weight_max':float(weights.max()),
                      'sample_weight_mean':float(weights.mean()),'control_gamma_zero':gamma==0,'probability_semantics':'Weighted training scores; calibration evaluated separately'}
            # This run refits the classifier, reusing the fixed training preprocessing;
            # it does not need to retain the source estimator for inference.
            r=publish(bundle,'hard_samples',val,[source],metadata,seconds)
            memory=psutil.Process().memory_info()
            r.update(source_run_ids=[source['id']],research_key=key,params=parameters,weight_power=source['weight_power'],
                     engineered=base.engineered,feature_count=x.shape[1],train_rows=len(fit),
                     best_iteration=source['best_iteration'],train_seconds=seconds,train_seconds_scope='Actual fixed-count classifier refit; reused source preprocessing and earlier OOF cost disclosed separately',
                     peak_rss_mb=getattr(memory,'peak_wset',memory.rss)/1024**2,peak_rss_scope='Process lifetime peak includes earlier fits in this ablation process',
                     reproduction='python -m flowscope.hard_samples')
            write_json(ARTIFACTS/'runs'/r['id']/'run.json',r)
        published.append(r);print({'run':r['id'],'gamma':gamma,'development_macro_f1':r['metrics']['macro_f1']},flush=True)
    result={'run_ids':[r['id'] for r in published],'best_development_run_id':max(published,key=lambda r:r['metrics']['macro_f1'])['id'],
            'plan_sha256':sha256(plan_file),'official_test_evaluated_for_this_method':False}
    write_json(RESEARCH/'hard_samples_development.json',result);write_json(RESEARCH/'hard_samples_progress.json',{'status':'complete',**result});return result


if __name__=='__main__':develop()
