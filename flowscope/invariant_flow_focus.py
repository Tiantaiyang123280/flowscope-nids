"""Host-TTL and latency invariant feature ablations on training-only splits."""
from dataclasses import dataclass,field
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
from .modeling import features,make_preprocessor,make_estimator
from .paths import ARTIFACTS,RESEARCH,resolve_record_path

PLAN=RESEARCH/'invariant_flow_focus_plan.json'
VARIANTS=['hops','hops_relative','hops_relative_no_sequence']


def invariant_features(frame,raw,variant):
    if variant not in VARIANTS:raise ValueError('Unknown invariant flow representation')
    built=features(frame,raw,True)
    for side,column in [('source','sttl'),('destination','dttl')]:
        value=built[column];observed=value.between(1,255);initial=np.asarray([32.,64.,128.,255.])[np.searchsorted([32,64,128,255],value.fillna(1).clip(1,255))]
        built['fe_'+side+'_hops']=pd.Series(initial-value.to_numpy(),index=built.index).where(observed,np.nan)
        built['fe_'+side+'_ttl_observed']=observed.astype(float)
    built['fe_hop_gap']=built.fe_source_hops-built.fe_destination_hops
    drop=['sttl','dttl','ct_state_ttl','fe_ttl_gap']
    if variant!='hops':drop+=['tcprtt','synack','ackdat']
    if variant=='hops_relative_no_sequence':drop+=['stcpb','dtcpb']
    return built.drop(columns=drop)


@dataclass
class InvariantFlowBundle:
    estimator:object
    preprocessor:object
    raw_features:list
    variant:str
    selected:list
    classes:list=field(default_factory=lambda:CLASSES.copy())
    engineered:bool=True
    metadata:dict=field(default_factory=dict)

    def transform(self,frame):return self.preprocessor.transform(invariant_features(frame,self.raw_features,self.variant)).astype(np.float32)
    def predict_proba(self,frame):return np.asarray(self.estimator.predict_proba(self.transform(frame)),dtype=float)
    def feature_names(self):return [str(x).split('__',1)[-1] for x in self.preprocessor.get_feature_names_out()]


def stage(role,variants):
    train,val,schema=load_development(role);y=train.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy();truth=val.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy();reference=read_json(ARTIFACTS/'runs'/SOURCES[role]/'run.json');rows=[]
    counts=np.bincount(y,minlength=10);weights=(len(y)/(10*counts))**.5;weights=weights[y]/weights[y].mean()
    for variant in variants:
        identity=f'invariant_flow_focus-v1-{role}-{variant}-42';dest=ARTIFACTS/'runs'/identity/'run.json';old=read_json(dest)
        if old and old.get('status')=='complete':
            if old['plan_sha256']!=sha256(PLAN):raise ValueError('Invariant flow plan changed')
            for p,digest in [(old['model_path'],old['model_sha256']),(old['prediction_path'],old['prediction_sha256'])]:
                if sha256(resolve_record_path(p))!=digest:raise ValueError('Invariant flow artifact changed')
            rows.append(old);continue
        stamp=datetime.now(timezone.utc).isoformat();write_json(RESEARCH/'invariant_flow_focus_progress.json',{'status':'invariant_flow_training','outer':role,'variant':variant})
        built=invariant_features(train,schema['features'],variant);prep=make_preprocessor(built);x=prep.fit_transform(built).astype(np.float32)
        estimator=make_estimator('lightgbm',42,{**reference.get('params',{}),'n_estimators':reference['best_iteration'],'n_jobs':4})
        start=time.perf_counter();estimator.fit(x,y,sample_weight=weights);seconds=time.perf_counter()-start
        bundle=InvariantFlowBundle(estimator,prep,schema['features'],variant,list(built),metadata={'evaluation':role,'plan_sha256':sha256(PLAN)})
        start=time.perf_counter();p=bundle.predict_proba(val);inference=time.perf_counter()-start;path=ARTIFACTS/'models'/(identity+'.joblib');joblib.dump(bundle,path,compress=3)
        np.testing.assert_allclose(joblib.load(path).predict_proba(val.iloc[:131].iloc[::-1]),p[:131][::-1],atol=2e-7,rtol=0)
        pred=pd.DataFrame({'source_id':val.id.to_numpy(),'truth':truth,'prediction':p.argmax(axis=1),'confidence':p.max(axis=1)})
        for c,name in enumerate(CLASSES):pred['p_'+name]=p[:,c]
        prediction=ARTIFACTS/'predictions'/(identity+'.parquet');pred.to_parquet(prediction,index=False)
        r={'id':identity,'model':'invariant_flow_lightgbm','study':'unsw-invariant-flow-focus-v1','status':'complete','evaluation':role,'seed':42,'variant':variant,
           'metrics':evaluate(truth,p,CLASSES),'train_seconds':seconds,'inference_seconds':inference,'raw_feature_count':42,'feature_count':len(built.columns),'engineered':True,'selected_features':list(built.columns),
           'params':reference.get('params',{}),'best_iteration':reference['best_iteration'],'weight_power':.5,'train_rows':len(train),'evaluation_rows':len(val),
           'model_path':str(path),'model_sha256':sha256(path),'model_bytes':path.stat().st_size,'prediction_path':str(prediction),'prediction_sha256':sha256(prediction),
           'plan_sha256':sha256(PLAN),'source_run_ids':[reference['id']],'started_at':stamp,'finished_at':datetime.now(timezone.utc).isoformat(),
           'official_test_opened_in_this_campaign':False,'sota_status':'not_verified','reproduction':'python scripts/research_tree_guard.py unsw-invariant-flow'}
        write_json(dest,r);rows.append(r);print({'id':identity,'macro_f1':r['metrics']['macro_f1'],'normal_f1':r['metrics']['per_class'][0]['f1']},flush=True)
    return rows


def run():
    plan={'study':'unsw-invariant-flow-focus-v1','hypothesis':'Normal source TTL shifts from median31 to254; both correspond to one hop below a conventional initial value. Remove host-initial-TTL and its context proxy; retain estimated hops and validity indicators.',
      'diagnosis_sha256':sha256(RESEARCH/'order_shift_diagnosis.json'),'variants':VARIANTS,
      'ttl_assumption':'Estimate initial TTL as smallest of32,64,128,255 not below observed1..255. This is a heuristic, not measured network hops. Invalid or absent TTL has missing hop and observed flag0.',
      'relative_handshake':'Keep synack/tcprtt ratio and drop raw tcprtt,synack,ackdat; optional no-transport-sequence ablation.',
      'fixed_parameters':'Same-track LightGBM control parameters, class weight power.5, fixed source best iteration and four threads; no new parameter tuning.',
      'screening_recipes':3,'maximum_development_recipes':5,
      'scientific_target':'Improve the weakest file-order split by at least .02 while allowing a predeclared bounded random/group tradeoff.',
      'order_gate':'>=.5878788218057896,Normal F1>=.543957 and Analysis/Backdoor F1>=same-track control-.01',
      'random_gate':'>=.66 and both rare F1>=same-track control-.015','group_gate':'>=.64 and both rare F1>=same-track control-.015',
      'selection':'Highest passing order configuration fixed before random/group; separate three-seed study required for any final benchmark candidate.',
      'boosting_hyperparameter_trials_added':0,'official_test_opened_in_this_campaign':False,'source_sha256':sha256(Path(__file__)),
      'declared_at':datetime.now(timezone.utc).isoformat()}
    if PLAN.exists():
        old=read_json(PLAN)
        if any(old.get(k)!=v for k,v in plan.items() if k!='declared_at'):raise ValueError('Invariant flow plan changed')
    else:write_json(PLAN,plan)
    rows=stage('order_validation',VARIANTS);reference=read_json(ARTIFACTS/'runs'/SOURCES['order_validation']/'run.json');refs={c['class']:c['f1'] for c in reference['metrics']['per_class']}
    eligible=[r for r in rows if r['metrics']['macro_f1']>=.5878788218057896 and r['metrics']['per_class'][0]['f1']>=.543957 and all(next(c['f1'] for c in r['metrics']['per_class'] if c['class']==label)>=refs[label]-.01 for label in ['Analysis','Backdoor'])]
    result={'status':'complete','order_screening_passed':bool(eligible),'best_order_macro_f1':max(r['metrics']['macro_f1'] for r in rows),'eligible_for_seed_confirmation':False,'plan_sha256':sha256(PLAN),'official_test_opened_in_this_campaign':False}
    if eligible:
        chosen=max(eligible,key=lambda r:r['metrics']['macro_f1']);selection={'variant':chosen['variant'],'order_id':chosen['id'],'plan_sha256':sha256(PLAN)};path=ARTIFACTS/'benchmarks/unsw-invariant-flow-focus-v1/selection.json'
        if path.exists():
            if read_json(path)!=selection:raise ValueError('Invariant flow selection changed')
        else:write_json(path,selection)
        for role,threshold in [('validation',.66),('group_validation',.64)]:
            r=stage(role,[chosen['variant']])[0];rows.append(r);ref=read_json(ARTIFACTS/'runs'/SOURCES[role]/'run.json');refs={c['class']:c['f1'] for c in ref['metrics']['per_class']}
            good=r['metrics']['macro_f1']>=threshold and all(next(c['f1'] for c in r['metrics']['per_class'] if c['class']==label)>=refs[label]-.015 for label in ['Analysis','Backdoor'])
            if not good:break
            if role=='group_validation':result['eligible_for_seed_confirmation']=True
        result['selection']=selection
    result['total_development_recipes']=len(rows);write_json(RESEARCH/'invariant_flow_focus_development.json',result);write_json(RESEARCH/'invariant_flow_focus_progress.json',result);return result


if __name__=='__main__':import_module('flowscope.invariant_flow_focus').run()
