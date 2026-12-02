"""OOF log-probability stacking with training-only service-shrunk calibration."""
from dataclasses import dataclass,field
from datetime import datetime,timezone
from importlib import import_module
from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from .confusion_focus import SOURCES
from .data import CLASSES,load_development
from .io import read_json,write_json,sha256
from .metrics import evaluate
from .modeling import load_bundle
from .paths import ARTIFACTS,RESEARCH,resolve_record_path

PLAN=RESEARCH/'context_stack_focus_plan.json'
STUDY=ARTIFACTS/'benchmarks/unsw-context-stack-focus-v1'


def log_bank(p):
    p=np.asarray(p,dtype=float)
    return np.log(np.clip(p,1e-8,1)).reshape(len(p),-1)


def service_values(frame):return frame.service.fillna('__MISSING__').astype(str).to_numpy()


@dataclass
class ServiceMeta:
    global_model:object
    local_models:dict
    local_weights:dict

    def predict(self,p,services):
        x=log_bank(p);out=self.global_model.predict_proba(x)
        for name,local in self.local_models.items():
            mask=services==name
            if not mask.any():continue
            conditional=np.zeros((mask.sum(),10));conditional[:,local.classes_.astype(int)]=local.predict_proba(x[mask])
            w=self.local_weights[name];out[mask]=(1-w)*out[mask]+w*conditional
        return out


def fit_meta(p,y,services,weight_power,local):
    x=log_bank(p);counts=np.bincount(y,minlength=10)
    weights=(len(y)/(10*counts))**weight_power;weights=weights[y]/weights[y].mean()
    global_model=LogisticRegression(C=1.,max_iter=1000,random_state=42)
    with threadpool_limits(limits=4):global_model.fit(x,y,sample_weight=weights)
    np.testing.assert_array_equal(global_model.classes_,np.arange(10))
    local_models={};local_weights={}
    if local:
        for name,count in pd.Series(services).value_counts().items():
            mask=services==name
            if count<1000 or len(np.unique(y[mask]))<2:continue
            labels,frequency=np.unique(y[mask],return_counts=True)
            class_weights={int(c):(int(count)/(len(labels)*n))**weight_power for c,n in zip(labels,frequency)}
            sample_weight=np.array([class_weights[int(c)] for c in y[mask]]);sample_weight/=sample_weight.mean()
            model=LogisticRegression(C=1.,max_iter=1000,random_state=42)
            with threadpool_limits(limits=4):model.fit(x[mask],y[mask],sample_weight=sample_weight)
            local_models[str(name)]=model;local_weights[str(name)]=min(.75,int(count)/(int(count)+2000))
    return ServiceMeta(global_model,local_models,local_weights)


@dataclass
class ContextStackBundle:
    paths:list
    sha256s:list
    meta:object
    reference_path:str
    reference_sha256:str
    mix:float
    raw_features:list
    classes:list=field(default_factory=lambda:CLASSES.copy())
    engineered:bool=True
    metadata:dict=field(default_factory=dict)

    def __getstate__(self):return {k:v for k,v in self.__dict__.items() if k not in ['_models','_reference']}

    def predict_proba(self,frame):
        if not hasattr(self,'_models'):
            for p,checksum in zip(self.paths+[self.reference_path],self.sha256s+[self.reference_sha256]):
                if sha256(resolve_record_path(p))!=checksum:raise ValueError('Context stack dependency changed')
            self._models=[load_bundle(p) for p in self.paths];self._reference=load_bundle(self.reference_path)
        p=np.stack([m.predict_proba(frame) for m in self._models],axis=1)
        candidate=self.meta.predict(p,service_values(frame))
        return (1-self.mix)*self._reference.predict_proba(frame)+self.mix*candidate


def get_bank(role):
    train,val,schema=load_development(role)
    y=train.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy();truth=val.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy()
    evidence=read_json(RESEARCH/'ensemble_development.json')
    if role=='validation':
        oof_path=next(p for p in (ARTIFACTS/'predictions').glob('oof-*.npz') if sha256(p)==evidence['oof_sha256'])
        saved=np.load(oof_path);np.testing.assert_array_equal(saved['source_id'],train.id);np.testing.assert_array_equal(saved['truth'],y)
        oof=saved['probabilities'].reshape(len(train),3,10).astype(float)
        records=[read_json(ARTIFACTS/'runs'/i/'run.json') for i in evidence['source_run_ids']]
        paths=[r['model_path'] for r in records];full=[]
        for r in records:
            pred=pd.read_parquet(resolve_record_path(r['prediction_path']));np.testing.assert_array_equal(pred.source_id,val.id);np.testing.assert_array_equal(pred.truth,truth)
            full.append(pred[['p_'+c for c in CLASSES]].to_numpy())
    else:
        folder=ARTIFACTS/'benchmarks/unsw-blocked-oof-focus-v1'/role
        stage=read_json(folder/'stage.json')
        if not stage or stage.get('status')!='complete':raise ValueError('A verified source OOF bank is required for '+role)
        oof=np.zeros((len(train),3,10));paths=[];full=[]
        for m in range(3):
            coverage=np.zeros(len(train),dtype=int)
            for f in range(3):
                fit_record=read_json(folder/f'source{m}/fold{f}/fit.json');path=folder/f'source{m}/fold{f}/held.npz'
                if sha256(path)!=fit_record['predictions_sha256']:raise ValueError('Cached source OOF prediction changed')
                saved=np.load(path);hold=saved['held_indices'];np.testing.assert_array_equal(saved['source_id'],train.id.to_numpy()[hold]);np.testing.assert_array_equal(saved['truth'],y[hold])
                coverage[hold]+=1;oof[hold,m]=saved['probabilities']
            np.testing.assert_array_equal(coverage,np.ones(len(train),dtype=int))
            source=folder/f'source{m}/full';record=read_json(source/'fit.json')
            if sha256(source/'model.joblib')!=record['model_sha256'] or sha256(source/'validation.npz')!=record['predictions_sha256']:
                raise ValueError('Full source model/predictions changed')
            saved=np.load(source/'validation.npz');np.testing.assert_array_equal(saved['source_id'],val.id);np.testing.assert_array_equal(saved['truth'],truth)
            paths.append(str(source/'model.joblib'));full.append(saved['probabilities'])
    return train,val,schema,y,truth,oof,np.stack(full,axis=1),paths


def stage(role,configs):
    train,val,schema,y,truth,oof,full,paths=get_bank(role)
    reference=read_json(ARTIFACTS/'runs'/SOURCES[role]/'run.json')
    saved=pd.read_parquet(resolve_record_path(reference['prediction_path']));np.testing.assert_array_equal(saved.source_id,val.id);np.testing.assert_array_equal(saved.truth,truth)
    reference_p=saved[['p_'+c for c in CLASSES]].to_numpy();digests=[sha256(resolve_record_path(p)) for p in paths];rows=[]
    for local,power in sorted(set((local,power) for local,power,mix in configs)):
        folder=STUDY/role/f'local{local}-w{power}';folder.mkdir(parents=True,exist_ok=True);meta_path=folder/'meta.joblib';state=read_json(folder/'fit.json')
        if state and state.get('status')=='complete':
            if state['plan_sha256']!=sha256(PLAN) or state['model_sha256']!=sha256(meta_path):raise ValueError('Cached contextual meta-learner changed')
            meta=joblib.load(meta_path)
        else:
            write_json(RESEARCH/'context_stack_focus_progress.json',{'status':'training_contextual_meta','outer':role,'service_conditioned':local,
                'weight_power':power,'completed_recipes':len(rows),'source_predictors':3})
            t=time.perf_counter();meta=fit_meta(oof,y,service_values(train),power,local);joblib.dump(meta,meta_path,compress=3)
            state={'status':'complete','plan_sha256':sha256(PLAN),'model_sha256':sha256(meta_path),'train_seconds':time.perf_counter()-t,
                'service_models':list(meta.local_models),'shrink_weights':meta.local_weights};write_json(folder/'fit.json',state)
        candidate=meta.predict(full,service_values(val))
        for ll,pp,mix in configs:
            if ll!=local or pp!=power:continue
            run_id=f'context_stack_focus-v1-{role}-local{local}-w{power}-m{mix}-42';destination=ARTIFACTS/'runs'/run_id/'run.json';old=read_json(destination)
            if old and old.get('status')=='complete':
                if old['plan_sha256']!=sha256(PLAN):raise ValueError('Context stack recipe plan changed')
                for p,checksum in [(old['model_path'],old['model_sha256']),(old['prediction_path'],old['prediction_sha256'])]:
                    if sha256(resolve_record_path(p))!=checksum:raise ValueError('Context stack recipe artifact changed')
                rows.append(old);continue
            model=ContextStackBundle(paths,digests,meta,reference['model_path'],sha256(resolve_record_path(reference['model_path'])),mix,schema['features'],
                metadata={'evaluation':role,'plan_sha256':sha256(PLAN)})
            model_path=ARTIFACTS/'models'/(run_id+'.joblib');joblib.dump(model,model_path,compress=3)
            expected=(1-mix)*reference_p+mix*candidate;t=time.perf_counter();actual=joblib.load(model_path).predict_proba(val);infer=time.perf_counter()-t
            np.testing.assert_allclose(actual,expected,atol=2e-7,rtol=0);np.testing.assert_array_equal(actual.argmax(axis=1),expected.argmax(axis=1))
            pred=pd.DataFrame({'source_id':val.id.to_numpy(),'truth':truth,'prediction':actual.argmax(axis=1),'confidence':actual.max(axis=1)})
            for c,name in enumerate(CLASSES):pred['p_'+name]=actual[:,c]
            prediction_path=ARTIFACTS/'predictions'/(run_id+'.parquet');pred.to_parquet(prediction_path,index=False)
            r={'id':run_id,'model':'service_conditioned_stack','study':'unsw-context-stack-focus-v1','status':'complete','evaluation':role,'seed':42,
                'service_conditioned':local,'meta_weight_power':power,'mix':mix,'metrics':evaluate(truth,actual,CLASSES),'plan_sha256':sha256(PLAN),
                'train_seconds':state['train_seconds'],'training_scope':'Shared meta fit, source OOF/full fitting costs separately recorded',
                'inference_seconds':infer,'inference_scope':'Full raw validation frame including cold model dependency loading',
                'model_path':str(model_path),'model_sha256':sha256(model_path),'model_bytes':model_path.stat().st_size,
                'prediction_path':str(prediction_path),'prediction_sha256':sha256(prediction_path),'source_run_ids':[reference['id']],
                'raw_feature_count':42,'feature_count':55,'engineered':True,'train_rows':len(train),'evaluation_rows':len(val),
                'official_test_opened_in_this_campaign':False,'sota_status':'not_verified','started_at':datetime.now(timezone.utc).isoformat(),
                'finished_at':datetime.now(timezone.utc).isoformat(),'reproduction':'python scripts/research_tree_guard.py unsw-context'}
            write_json(destination,r);rows.append(r);print({'id':run_id,'macro_f1':r['metrics']['macro_f1']},flush=True)
    return rows


def run():
    started=time.perf_counter();blocked=read_json(RESEARCH/'blocked_oof_focus_development.json')
    if not blocked or blocked.get('status')!='complete':raise ValueError('Complete the blocked OOF source bank first')
    prior=read_json(ARTIFACTS/'runs/hierarchical-42-18fd614/run.json')
    plan={'study':'unsw-context-stack-focus-v1','source_oof_bank_order_plan_sha256':blocked['plan_sha256'],
        'source_oof_bank_random_sha256':read_json(RESEARCH/'ensemble_development.json')['oof_sha256'],
        'representations':'Concatenate three base-model log probabilities,30 numeric meta inputs; service used only as a categorical expert gate',
        'meta_C':1.,'meta_max_iter':1000,'local':[False,True],'class_weight_powers':[0.,.5],'mixes':[.25,.5,1.],
        'service_minimum_training_rows':1000,'service_shrinkage':'min(.75,n/(n+2000)); global fallback for unseen/small service',
        'training_scope':'Current outer training labels and source held-out OOF predictions only',
        'screen_order_gate':prior['metrics']['macro_f1']+.005,'screen_rare_classes':'Analysis and Backdoor F1 both>=fixed order LightGBM control',
        'screening_recipes':12,'next_step':'Freeze one order-selected config before random/group confirmation; no new test before three-seed confirmation',
        'random_noninferiority_floor':.6736223676856077,'group_noninferiority_floor':.649484154584042,
        'robustness_priority':'Prospectively allow at most.005 random/group Macro-F1 loss against existing best, require at least.005 order gain over existing best',
        'new_boosting_hyperparameter_trials':0,'official_test_opened_in_this_campaign':False,'first_official_test_previously_opened':True,
        'source_sha256':sha256(Path(__file__)),'campaign_seconds_limit':3600,'process_tree_rss_gib_limit':20,
        'declared_at':datetime.now(timezone.utc).isoformat()}
    if PLAN.exists():
        old=read_json(PLAN)
        if any(old.get(k)!=v for k,v in plan.items() if k!='declared_at'):raise ValueError('Context stacking plan changed')
    else:write_json(PLAN,plan)
    configs=[(local,power,mix) for local in plan['local'] for power in plan['class_weight_powers'] for mix in plan['mixes']]
    rows=stage('order_validation',configs);control=read_json(ARTIFACTS/'runs'/SOURCES['order_validation']/'run.json')
    before={r['class']:r['f1'] for r in control['metrics']['per_class']};eligible=[]
    for r in rows:
        after={c['class']:c['f1'] for c in r['metrics']['per_class']}
        if r['metrics']['macro_f1']>=plan['screen_order_gate'] and all(after[c]>=before[c] for c in ['Analysis','Backdoor']):eligible.append(r)
    result={'status':'complete','screening_passed':bool(eligible),'order_screening_recipes':len(rows),
        'best_order_macro_f1':max(r['metrics']['macro_f1'] for r in rows),'plan_sha256':sha256(PLAN),
        'official_test_opened_in_this_campaign':False,'eligible_for_seed_confirmation':False}
    if eligible:
        chosen=max(eligible,key=lambda r:r['metrics']['macro_f1']);config=(chosen['service_conditioned'],chosen['meta_weight_power'],chosen['mix'])
        selection={'service_conditioned':config[0],'weight_power':config[1],'mix':config[2],'order_source_id':chosen['id'],'plan_sha256':sha256(PLAN)}
        path=STUDY/'selection.json'
        if path.exists():
            if read_json(path)!=selection:raise ValueError('Frozen contextual selection changed')
        else:write_json(path,selection)
        random=stage('validation',[config])[0]
        # Group-source fitting is intentionally a separate confirmation campaign;
        # do not borrow models that saw group-held labels or create a test round here.
        result.update(selection=selection,random_macro_f1=random['metrics']['macro_f1'],
            eligible_for_group_confirmation=random['metrics']['macro_f1']>=plan['random_noninferiority_floor'],total_development_recipes=13)
    else:result['total_development_recipes']=12
    result['elapsed_seconds']=time.perf_counter()-started
    write_json(RESEARCH/'context_stack_focus_development.json',result);write_json(RESEARCH/'context_stack_focus_progress.json',result)
    return result


if __name__=='__main__':import_module('flowscope.context_stack_focus').run()
