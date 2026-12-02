"""Predeclared one-vs-rest development challenger; no official test evaluation."""
import argparse
from dataclasses import dataclass,field
from datetime import datetime,timezone
import os
import time
import uuid
import joblib
import numpy as np
from threadpoolctl import threadpool_limits
from .paths import ARTIFACTS,RESEARCH
from .data import CLASSES,load_development
from .modeling import load_bundle
from .ensembles import publish
from .io import read_json,write_json,sha256


@dataclass
class OvRBundle:
    base:object
    estimators:list
    positive_weights:np.ndarray
    correction_power:float
    mixture:float
    raw_features:list
    classes:list=field(default_factory=lambda:CLASSES.copy())
    engineered:bool=True
    metadata:dict=field(default_factory=dict)

    def predict_proba(self,frame):
        x=self.base.transform(frame)
        q=np.column_stack([m.predict_proba(x)[:,1] for m in self.estimators])
        q=np.clip(q,1e-9,1-1e-9)
        odds=q/(1-q)/(self.positive_weights**self.correction_power)
        probability=odds/(1+odds)
        probability/=probability.sum(axis=1,keepdims=True)
        if self.mixture:probability=(1-self.mixture)*probability+self.mixture*self.base.predict_proba(frame)
        return probability


def develop(source_id='lightgbm-fe-42-df2dd39'):
    source=read_json(ARTIFACTS/'runs'/source_id/'run.json')
    if not source or source['status']!='complete' or source['evaluation']!='validation' or source['model']!='lightgbm':raise ValueError('Completed development LightGBM source required')
    fit,val,schema=load_development()
    if source['train_rows']!=len(fit):raise ValueError('Development fitting rows differ')
    base=load_bundle(source['model_path']);assert base.raw_features==schema['features']
    parameters={'objective':'binary','n_estimators':400,'learning_rate':.05,'num_leaves':31,'min_child_samples':20,
                'max_bin':127,'reg_lambda':2,'n_jobs':4,'verbosity':-1,'random_state':42}
    key='ovr-v1-'+source_id;folder=RESEARCH/'ovr';folder.mkdir(parents=True,exist_ok=True);plan_file=folder/(key+'-plan.json')
    plan={'source_run_id':source_id,'source_model_sha256':sha256(source['model_path']),'method':'Ten independent binary LightGBM classifiers sharing a training-fitted preprocessing contract',
          'params':parameters,'positive_weight_power':.5,'correction_powers':[0,.5,1],'base_mixture_weights':[0,.5],
          'selection_role':'Fixed outer development validation only','official_test_used_for_fitting_or_selection':False,
          'earlier_official_cohort_already_opened':any((RESEARCH/'freezes').glob('*.json')),
          'evaluation_round_boundary':'Not added to any existing frozen official cohort; further official evaluation would require a separately declared round',
          'declared_at':datetime.now(timezone.utc).isoformat()}
    if not plan_file.exists():write_json(plan_file,plan)
    else:
        old=read_json(plan_file)
        if any(old.get(k)!=v for k,v in plan.items() if k!='declared_at'):raise ValueError('Predeclared OvR recipe must not be overwritten')
    cache=folder/(key+'-fit.joblib');fit_seconds=0.
    if cache.exists():
        saved=joblib.load(cache);models=saved['models'];weights=saved['weights'];fit_seconds=saved['fit_seconds']
        if saved['plan_sha256']!=sha256(plan_file):raise ValueError('Cached OvR fitting plan differs')
    else:
        from lightgbm import LGBMClassifier
        x=base.transform(fit);y=fit.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy();models=[];weights=[];start=time.perf_counter()
        for i,name in enumerate(CLASSES):
            target=(y==i).astype(int);positive=(len(target)-target.sum())/target.sum();positive=float(positive**.5)
            sample=np.where(target,positive,1.);sample/=sample.mean()
            estimator=LGBMClassifier(**parameters)
            with threadpool_limits(limits=4):estimator.fit(x,target,sample_weight=sample)
            models.append(estimator);weights.append(positive)
            write_json(RESEARCH/'ovr_progress.json',{'status':'development_fitting','source_run_id':source_id,'completed_binary_classes':i+1,'total_binary_classes':10,'latest_class':name,'official_test_used':False,'pid':os.getpid()})
        weights=np.asarray(weights);fit_seconds=time.perf_counter()-start
        joblib.dump({'models':models,'weights':weights,'fit_seconds':fit_seconds,'plan_sha256':sha256(plan_file)},cache,compress=3)
    existing=[read_json(p) for p in (ARTIFACTS/'runs').glob('*/run.json')];published=[]
    for correction in [0,.5,1]:
        for mixture in [0,.5]:
            recipe=f'{key}-correction{correction}-mixture{mixture}'
            r=next((r for r in existing if r.get('research_key')==recipe and r['status']=='complete'),None)
            if not r:
                bundle=OvRBundle(base,models,np.asarray(weights),correction,mixture,base.raw_features,engineered=base.engineered)
                metadata={'params':parameters,'correction_power':correction,'mixture':mixture,'positive_weights':list(weights),'fit_scope':'Development training only',
                          'shared_fit_id':key,'plan_sha256':sha256(plan_file),'shared_binary_fit_seconds':fit_seconds,
                          'probability_semantics':'Independently weighted binary scores, optionally prior-corrected then normalized and mixed; not independently calibrated',
                          'earlier_official_cohort_already_opened':plan['earlier_official_cohort_already_opened'],'official_test_used_for_fitting_or_selection':False}
                r=publish(bundle,'ovr',val,[source],metadata,fit_seconds);r['research_key']=recipe
                r['reproduction']='python -m flowscope.ovr --source-id '+source_id
                write_json(ARTIFACTS/'runs'/r['id']/'run.json',r)
            published.append(r);print({'run':r['id'],'correction':correction,'mixture':mixture,'development_macro_f1':r['metrics']['macro_f1']},flush=True)
    result={'run_ids':[r['id'] for r in published],'best_development_run_id':max(published,key=lambda r:r['metrics']['macro_f1'])['id'],
            'plan_path':str(plan_file),'plan_sha256':sha256(plan_file),'binary_fit_seconds':fit_seconds,'official_test_evaluated_for_this_method':False}
    write_json(RESEARCH/'ovr_development.json',result);write_json(RESEARCH/'ovr_progress.json',{'status':'complete',**result})
    return result


if __name__=='__main__':
    # Construct packages from the importable module, so pickle records the
    # stable flowscope.ovr.OvRBundle name rather than __main__.OvRBundle.
    from flowscope.ovr import develop as canonical_develop
    p=argparse.ArgumentParser();p.add_argument('--source-id',default='lightgbm-fe-42-df2dd39');a=p.parse_args();canonical_develop(a.source_id)
