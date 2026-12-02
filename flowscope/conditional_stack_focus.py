"""Apply nonlinear OOF expertise only inside the four confused attack classes."""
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
from .modeling import load_bundle,make_estimator,ModelBundle
from .nonlinear_stack_focus import NonlinearStackBundle,meta_features
from .order_weight_focus import position_weights
from .standard_oof_bank import bank
from .paths import ARTIFACTS,RESEARCH,resolve_record_path

PLAN=RESEARCH/'conditional_stack_focus_plan.json'
STUDY=ARTIFACTS/'benchmarks/unsw-conditional-stack-focus-v1'
GROUP=[1,2,3,4]


def conditional(p,q,mix):
    result=np.asarray(p).copy();original=result[:,GROUP];probability=np.asarray(q)[:,GROUP]
    probability=probability/np.maximum(probability.sum(axis=1,keepdims=True),1e-15)
    result[:,GROUP]=(1-mix)*original+mix*original.sum(axis=1,keepdims=True)*probability
    return result


@dataclass
class ConditionalStackBundle:
    base_path:str
    base_sha256:str
    expert_path:str
    expert_sha256:str
    mix:float
    raw_features:list
    classes:list=field(default_factory=lambda:CLASSES.copy())
    engineered:bool=True
    metadata:dict=field(default_factory=dict)

    def __getstate__(self):return {k:v for k,v in self.__dict__.items() if k not in ['_base','_expert']}

    def predict_proba(self,frame):
        if not hasattr(self,'_base'):
            for p,digest in [(self.base_path,self.base_sha256),(self.expert_path,self.expert_sha256)]:
                if sha256(resolve_record_path(p))!=digest:raise ValueError('Conditional stack dependency changed')
            self._base=load_bundle(self.base_path);self._expert=load_bundle(self.expert_path)
        return conditional(self._base.predict_proba(frame),self._expert.predict_proba(frame),self.mix)


def dependencies(role):
    train,val,schema=load_development(role);reference=read_json(ARTIFACTS/'runs'/SOURCES[role]/'run.json');source=load_bundle(reference['model_path'])
    folder=STUDY/role;folder.mkdir(parents=True,exist_ok=True)
    if role=='order_validation':
        r=read_json(ARTIFACTS/'runs/order_weight_focus-v1-order_validation-recentTrue-42/run.json');base_path=resolve_record_path(r['model_path'])
        if sha256(base_path)!=r['model_sha256']:raise ValueError('Recent-weighted order reference changed')
        recent_fit_seconds=0.
    else:
        base_path=folder/'recent_base.joblib';receipt=read_json(folder/'recent_fit.json')
        if receipt and receipt.get('status')=='complete':
            if receipt['plan_sha256']!=sha256(PLAN) or receipt['model_sha256']!=sha256(base_path):raise ValueError('Recent base cache changed')
            recent_fit_seconds=receipt['train_seconds']
        else:
            write_json(RESEARCH/'conditional_stack_focus_progress.json',{'status':'recent_base_training','outer':role})
            y=train.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy();x=source.transform(train)
            estimator=make_estimator('lightgbm',42,{**reference.get('params',{}),'n_estimators':reference['best_iteration'],'n_jobs':4})
            start=time.perf_counter();estimator.fit(x,y,sample_weight=position_weights(train.id,y,True));recent_fit_seconds=time.perf_counter()-start
            model=ModelBundle(estimator,source.preprocessor,schema['features'],engineered=True,metadata={'evaluation':role,'plan_sha256':sha256(PLAN)})
            joblib.dump(model,base_path,compress=3);write_json(folder/'recent_fit.json',{'status':'complete','plan_sha256':sha256(PLAN),'model_sha256':sha256(base_path),'train_seconds':recent_fit_seconds})
    if role in ['validation','order_validation']:
        identity='nonlinear_stack_focus-v1-validation-raw_scores-m1.0-42' if role=='validation' else 'nonlinear_stack_v2_focus-v1-order_validation-m1.0-42'
        r=read_json(ARTIFACTS/'runs'/identity/'run.json');expert_path=resolve_record_path(r['model_path'])
        if sha256(expert_path)!=r['model_sha256']:raise ValueError('Nonlinear conditional reference changed')
        meta_seconds=0.
    else:
        _,_,_,y,_,oof,_,paths=bank(role);expert_path=folder/'expert.joblib';receipt=read_json(folder/'expert_fit.json')
        if receipt and receipt.get('status')=='complete':
            if receipt['plan_sha256']!=sha256(PLAN) or receipt['model_sha256']!=sha256(expert_path):raise ValueError('Group nonlinear expert cache changed')
            meta_seconds=receipt['train_seconds']
        else:
            write_json(RESEARCH/'conditional_stack_focus_progress.json',{'status':'conditional_meta_training','outer':role})
            template=read_json(ARTIFACTS/'runs'/SOURCES['validation']/'run.json');counts=np.bincount(y,minlength=10);weights=(len(y)/(10*counts))**.5;weights=weights[y]/weights[y].mean()
            estimator=make_estimator('lightgbm',42,{**template.get('params',{}),'n_estimators':template['best_iteration'],'n_jobs':4})
            start=time.perf_counter();estimator.fit(meta_features('raw_scores',source.transform(train),oof),y,sample_weight=weights);meta_seconds=time.perf_counter()-start
            expert=NonlinearStackBundle(estimator,'raw_scores',paths,[sha256(resolve_record_path(p)) for p in paths],source.preprocessor,source.selected,schema['features'],reference['model_path'],sha256(resolve_record_path(reference['model_path'])),1.,metadata={'evaluation':role,'plan_sha256':sha256(PLAN)})
            joblib.dump(expert,expert_path,compress=3);write_json(folder/'expert_fit.json',{'status':'complete','plan_sha256':sha256(PLAN),'model_sha256':sha256(expert_path),'train_seconds':meta_seconds})
    return train,val,schema,base_path,expert_path,recent_fit_seconds+meta_seconds


def stage(role,mixes):
    train,val,schema,base_path,expert_path,seconds=dependencies(role)
    base=load_bundle(base_path);expert=load_bundle(expert_path);p=base.predict_proba(val);q=expert.predict_proba(val);truth=val.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy();rows=[]
    for mix in mixes:
        run_id=f'conditional_stack_focus-v1-{role}-m{mix}-42';dest=ARTIFACTS/'runs'/run_id/'run.json';old=read_json(dest)
        if old and old.get('status')=='complete':
            if old['plan_sha256']!=sha256(PLAN):raise ValueError('Conditional stack plan changed')
            for path,digest in [(old['model_path'],old['model_sha256']),(old['prediction_path'],old['prediction_sha256'])]:
                if sha256(resolve_record_path(path))!=digest:raise ValueError('Conditional stack artifacts changed')
            rows.append(old);continue
        expected=conditional(p,q,mix);bundle=ConditionalStackBundle(str(base_path),sha256(base_path),str(expert_path),sha256(expert_path),mix,schema['features'],metadata={'evaluation':role,'plan_sha256':sha256(PLAN)})
        model_path=ARTIFACTS/'models'/(run_id+'.joblib');joblib.dump(bundle,model_path,compress=3)
        start=time.perf_counter();actual=joblib.load(model_path).predict_proba(val);inference=time.perf_counter()-start
        np.testing.assert_allclose(actual,expected,atol=2e-7,rtol=0);np.testing.assert_array_equal(actual.argmax(axis=1),expected.argmax(axis=1))
        np.testing.assert_allclose(bundle.predict_proba(val.iloc[:131].iloc[::-1]),actual[:131][::-1],atol=2e-7,rtol=0)
        pred=pd.DataFrame({'source_id':val.id.to_numpy(),'truth':truth,'prediction':actual.argmax(axis=1),'confidence':actual.max(axis=1)})
        for c,name in enumerate(CLASSES):pred['p_'+name]=actual[:,c]
        path=ARTIFACTS/'predictions'/(run_id+'.parquet');pred.to_parquet(path,index=False)
        r={'id':run_id,'model':'conditional_nonlinear_stack','study':'unsw-conditional-stack-focus-v1','status':'complete','evaluation':role,'seed':42,'mix':mix,
           'metrics':evaluate(truth,actual,CLASSES),'train_seconds':seconds,'training_cost_scope':'Shared recent base and meta fit in this campaign; reused models and source-bank fits separately recorded',
           'inference_seconds':inference,'raw_feature_count':42,'feature_count':55,'meta_feature_count':85,'engineered':True,'train_rows':len(train),'evaluation_rows':len(val),
           'model_path':str(model_path),'model_sha256':sha256(model_path),'model_bytes':model_path.stat().st_size,'prediction_path':str(path),'prediction_sha256':sha256(path),'plan_sha256':sha256(PLAN),
           'started_at':datetime.now(timezone.utc).isoformat(),'finished_at':datetime.now(timezone.utc).isoformat(),'official_test_opened_in_this_campaign':False,'sota_status':'not_verified','reproduction':'python scripts/research_tree_guard.py unsw-conditional-stack'}
        write_json(dest,r);rows.append(r);print({'id':run_id,'macro_f1':r['metrics']['macro_f1']},flush=True)
    return rows


def run():
    plan={'study':'unsw-conditional-stack-focus-v1','group':[CLASSES[c] for c in GROUP],'base':'Fixed file-order-reweighted multiclass source (last/first rank ratio4)',
      'expert':'Existing uniform-OOF nonlinear raw85 classifier; normalize only four attack probabilities; preserve base group mass and all other class probabilities',
      'mixes':[.5,1.],'screening_recipes':2,'maximum_development_recipes':4,
      'order_gate':'>.5678788218057896 and rare F1>=fixed order LightGBM control; choose highest passing score before other splits',
      'random_gate':'>=.6806223676856077 and both rare F1>=retrieval reference','group_gate':'>=.652484154584042 and rare F1>=group control-.005',
      'source_sha256':sha256(Path(__file__)),'weight_helper_sha256':sha256(Path(__file__).parent/'order_weight_focus.py'),
      'source_bank_plan_sha256':sha256(RESEARCH/'standard_oof_bank_plan.json'),'boosting_hyperparameter_trials_added':0,
      'official_test_opened_in_this_campaign':False,'declared_at':datetime.now(timezone.utc).isoformat()}
    if PLAN.exists():
        old=read_json(PLAN)
        if any(old.get(k)!=v for k,v in plan.items() if k!='declared_at'):raise ValueError('Conditional stack plan changed')
    else:write_json(PLAN,plan)
    rows=stage('order_validation',[.5,1.]);reference=read_json(ARTIFACTS/'runs'/SOURCES['order_validation']/'run.json');refs={c['class']:c['f1'] for c in reference['metrics']['per_class']}
    eligible=[r for r in rows if r['metrics']['macro_f1']>.5678788218057896 and all(next(c['f1'] for c in r['metrics']['per_class'] if c['class']==label)>=refs[label] for label in ['Analysis','Backdoor'])]
    result={'status':'complete','order_screening_passed':bool(eligible),'best_order_macro_f1':max(r['metrics']['macro_f1'] for r in rows),'eligible_for_seed_confirmation':False,'official_test_opened_in_this_campaign':False,'plan_sha256':sha256(PLAN)}
    if eligible:
        chosen=max(eligible,key=lambda r:r['metrics']['macro_f1']);selection={'mix':chosen['mix'],'order_id':chosen['id'],'plan_sha256':sha256(PLAN)};path=STUDY/'selection.json'
        if path.exists():
            if read_json(path)!=selection:raise ValueError('Conditional selection changed')
        else:write_json(path,selection)
        random=stage('validation',[chosen['mix']])[0];rows.append(random);ref=read_json(ARTIFACTS/'runs/retrieval_fusion-42-5840236/run.json');refs={c['class']:c['f1'] for c in ref['metrics']['per_class']}
        if random['metrics']['macro_f1']>=.6806223676856077 and all(next(c['f1'] for c in random['metrics']['per_class'] if c['class']==label)>=refs[label] for label in ['Analysis','Backdoor']):
            group=stage('group_validation',[chosen['mix']])[0];rows.append(group);ref=read_json(ARTIFACTS/'runs'/SOURCES['group_validation']/'run.json');refs={c['class']:c['f1'] for c in ref['metrics']['per_class']}
            result['eligible_for_seed_confirmation']=group['metrics']['macro_f1']>=.652484154584042 and all(next(c['f1'] for c in group['metrics']['per_class'] if c['class']==label)>=refs[label]-.005 for label in ['Analysis','Backdoor'])
        result['selection']=selection
    result['total_development_recipes']=len(rows);write_json(RESEARCH/'conditional_stack_focus_development.json',result);write_json(RESEARCH/'conditional_stack_focus_progress.json',result);return result


if __name__=='__main__':import_module('flowscope.conditional_stack_focus').run()
