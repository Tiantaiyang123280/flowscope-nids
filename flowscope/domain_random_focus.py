"""Predeclared domain randomization of host TTL and coherent flow time scales."""
from datetime import datetime,timezone
from importlib import import_module
from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd
from .confusion_focus import SOURCES
from .data import CLASSES,load_development
from .io import read_json,write_json,sha256
from .metrics import evaluate
from .modeling import features,make_preprocessor,make_estimator,ModelBundle
from .paths import ARTIFACTS,RESEARCH,resolve_record_path

PLAN=RESEARCH/'domain_random_focus_plan.json'


def augment(frame,latency,seed):
    out=frame.copy();rng=np.random.default_rng(seed);initials=np.asarray([32.,64.,128.,255.])
    for column in ['sttl','dttl']:
        value=pd.to_numeric(out[column],errors='coerce').to_numpy(dtype=float);valid=np.isfinite(value)&(value>0)&(value<=255)
        old_initial=initials[np.searchsorted(initials,np.nan_to_num(value,nan=1).clip(1,255))];hops=old_initial-value
        chosen=np.asarray([rng.choice(initials[initials>h]) if ok else 0 for h,ok in zip(hops,valid)])
        out.loc[valid,column]=chosen[valid]-hops[valid]
    scale=np.ones(len(out))
    if latency:
        valid=pd.to_numeric(out.dur,errors='coerce').fillna(0).to_numpy()>0
        scale[valid]=np.exp(rng.uniform(-np.log(128.),np.log(128.),valid.sum()))
        for c in ['dur','tcprtt','synack','ackdat','sinpkt','dinpkt','sjit','djit']:out[c]=pd.to_numeric(out[c],errors='coerce')*scale
        for c in ['rate','sload','dload']:out[c]=pd.to_numeric(out[c],errors='coerce')/scale
    return out,scale


def stage(role,variants):
    train,val,schema=load_development(role);truth=val.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy();reference=read_json(ARTIFACTS/'runs'/SOURCES[role]/'run.json');rows=[]
    for variant in variants:
        identity=f'domain_random_focus-v1-{role}-{variant}-42';dest=ARTIFACTS/'runs'/identity/'run.json';old=read_json(dest)
        if old and old.get('status')=='complete':
            if old['plan_sha256']!=sha256(PLAN):raise ValueError('Domain-randomization plan changed')
            for p,digest in [(old['model_path'],old['model_sha256']),(old['prediction_path'],old['prediction_sha256'])]:
                if sha256(resolve_record_path(p))!=digest:raise ValueError('Domain-randomization artifact changed')
            rows.append(old);continue
        stamp=datetime.now(timezone.utc).isoformat();write_json(RESEARCH/'domain_random_focus_progress.json',{'status':'domain_randomization_training','outer':role,'variant':variant})
        artificial,scale=augment(train,variant=='ttl_latency',42);mixed=pd.concat([train,artificial],ignore_index=True)
        labels=mixed.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy();counts=np.bincount(labels,minlength=10);weight=(len(labels)/(10*counts))**.5;weight=weight[labels]/weight[labels].mean()/2
        built=features(mixed,schema['features'],True).drop(columns=['ct_state_ttl']);selected=list(built);prep=make_preprocessor(built);x=prep.fit_transform(built).astype(np.float32)
        estimator=make_estimator('lightgbm',42,{**reference.get('params',{}),'n_estimators':reference['best_iteration'],'n_jobs':4})
        start=time.perf_counter();estimator.fit(x,labels,sample_weight=weight);seconds=time.perf_counter()-start
        bundle=ModelBundle(estimator,prep,schema['features'],engineered=True,selected=selected,metadata={'evaluation':role,'variant':variant,'plan_sha256':sha256(PLAN)})
        path=ARTIFACTS/'models'/(identity+'.joblib');joblib.dump(bundle,path,compress=3);start=time.perf_counter();p=bundle.predict_proba(val);inference=time.perf_counter()-start
        np.testing.assert_allclose(joblib.load(path).predict_proba(val.iloc[:131].iloc[::-1]),p[:131][::-1],atol=2e-7,rtol=0)
        pred=pd.DataFrame({'source_id':val.id.to_numpy(),'truth':truth,'prediction':p.argmax(axis=1),'confidence':p.max(axis=1)})
        for c,name in enumerate(CLASSES):pred['p_'+name]=p[:,c]
        prediction=ARTIFACTS/'predictions'/(identity+'.parquet');pred.to_parquet(prediction,index=False)
        folder=ARTIFACTS/'benchmarks/unsw-domain-random-focus-v1'/role/variant;folder.mkdir(parents=True,exist_ok=True);aug_path=folder/'training_transform.npz'
        np.savez_compressed(aug_path,source_id=train.id.to_numpy(),scale=scale,sttl=artificial.sttl.to_numpy(),dttl=artificial.dttl.to_numpy())
        r={'id':identity,'model':'domain_randomized_lightgbm','study':'unsw-domain-random-focus-v1','status':'complete','evaluation':role,'seed':42,'variant':variant,
           'metrics':evaluate(truth,p,CLASSES),'train_seconds':seconds,'inference_seconds':inference,'raw_feature_count':42,'feature_count':len(selected),'selected_features':selected,'engineered':True,
           'train_rows':len(train),'augmented_fit_rows':len(mixed),'augmentation_is_training_only':True,'evaluation_rows':len(val),
           'training_transform_path':str(aug_path),'training_transform_sha256':sha256(aug_path),'params':reference.get('params',{}),'best_iteration':reference['best_iteration'],
           'model_path':str(path),'model_sha256':sha256(path),'model_bytes':path.stat().st_size,'prediction_path':str(prediction),'prediction_sha256':sha256(prediction),
           'plan_sha256':sha256(PLAN),'source_run_ids':[reference['id']],'started_at':stamp,'finished_at':datetime.now(timezone.utc).isoformat(),
           'official_test_opened_in_this_campaign':False,'sota_status':'not_verified','reproduction':'python scripts/research_tree_guard.py unsw-domain-random'}
        write_json(dest,r);rows.append(r);print({'id':identity,'macro_f1':r['metrics']['macro_f1'],'normal_f1':r['metrics']['per_class'][0]['f1']},flush=True)
    return rows


def run():
    plan={'study':'unsw-domain-random-focus-v1','diagnosis_sha256':sha256(RESEARCH/'order_shift_diagnosis.json'),
      'variants':['ttl_only','ttl_latency'],'data_policy':'Original fitting rows plus one transformed copy; labels and payload sizes unchanged; weights halve to preserve original aggregate class mass. No validation input is augmented or fitted.',
      'ttl':'Uniform random conventional initial TTL among32,64,128,255 above the estimated hop count; preserve estimated hops and invalid TTL. Drop ct_state_ttl because new full-capture counts cannot be recovered from independent flows.',
      'latency':'For positive-duration flows, multiply dur and eight time statistics by fixed log-uniform scale1/128..128; divide rate,sload,dload by the same factor. This is a training invariance hypothesis, not generated evaluation traffic.',
      'fixed_parameters':'Original same-track LightGBM parameters and fixed tree counts; no new boosting parameter search.',
      'screening_recipes':2,'maximum_development_recipes':4,'order_gate':'>=.5878788218057896 and rare F1>=fixed order control-.01',
      'random_gate':'>=.66 and rare F1>=fixed random control-.015','group_gate':'>=.64 and rare F1>=fixed group control-.015',
      'selection':'Highest passing order configuration frozen before other splits; separate seed confirmation required before any new official-test cohort.',
      'boosting_hyperparameter_trials_added':0,'official_test_opened_in_this_campaign':False,'source_sha256':sha256(Path(__file__)),'declared_at':datetime.now(timezone.utc).isoformat()}
    if PLAN.exists():
        old=read_json(PLAN)
        if any(old.get(k)!=v for k,v in plan.items() if k!='declared_at'):raise ValueError('Domain-randomization plan changed')
    else:write_json(PLAN,plan)
    rows=stage('order_validation',plan['variants']);ref=read_json(ARTIFACTS/'runs'/SOURCES['order_validation']/'run.json');refs={c['class']:c['f1'] for c in ref['metrics']['per_class']}
    eligible=[r for r in rows if r['metrics']['macro_f1']>=.5878788218057896 and all(next(c['f1'] for c in r['metrics']['per_class'] if c['class']==label)>=refs[label]-.01 for label in ['Analysis','Backdoor'])]
    result={'status':'complete','order_screening_passed':bool(eligible),'best_order_macro_f1':max(r['metrics']['macro_f1'] for r in rows),'eligible_for_seed_confirmation':False,'plan_sha256':sha256(PLAN),'official_test_opened_in_this_campaign':False}
    if eligible:
        chosen=max(eligible,key=lambda r:r['metrics']['macro_f1']);selection={'variant':chosen['variant'],'order_id':chosen['id'],'plan_sha256':sha256(PLAN)};path=ARTIFACTS/'benchmarks/unsw-domain-random-focus-v1/selection.json'
        if path.exists():
            if read_json(path)!=selection:raise ValueError('Domain randomization selection changed')
        else:write_json(path,selection)
        for role,threshold in [('validation',.66),('group_validation',.64)]:
            r=stage(role,[chosen['variant']])[0];rows.append(r);ref=read_json(ARTIFACTS/'runs'/SOURCES[role]/'run.json');refs={c['class']:c['f1'] for c in ref['metrics']['per_class']}
            good=r['metrics']['macro_f1']>=threshold and all(next(c['f1'] for c in r['metrics']['per_class'] if c['class']==label)>=refs[label]-.015 for label in ['Analysis','Backdoor'])
            if not good:break
            if role=='group_validation':result['eligible_for_seed_confirmation']=True
        result['selection']=selection
    result['total_development_recipes']=len(rows);write_json(RESEARCH/'domain_random_focus_development.json',result);write_json(RESEARCH/'domain_random_focus_progress.json',result);return result


if __name__=='__main__':import_module('flowscope.domain_random_focus').run()
