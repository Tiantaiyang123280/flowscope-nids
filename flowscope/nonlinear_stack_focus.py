"""Fixed nonlinear OOF-feature augmentation, jointly screened on random/order."""
from dataclasses import dataclass,field
from datetime import datetime,timezone
from importlib import import_module
from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd

from .confusion_focus import SOURCES
from .context_stack_focus import get_bank,log_bank
from .data import CLASSES
from .io import read_json,write_json,sha256
from .metrics import evaluate
from .modeling import features,load_bundle,make_estimator
from .paths import ARTIFACTS,RESEARCH,resolve_record_path

PLAN=RESEARCH/'nonlinear_stack_focus_plan.json'
STUDY=ARTIFACTS/'benchmarks/unsw-nonlinear-stack-focus-v1'


def meta_features(representation,raw,probabilities):
    if representation=='raw':return np.asarray(raw,dtype=np.float32)
    scores=log_bank(probabilities).astype(np.float32)
    if representation=='scores':return scores
    if representation=='raw_scores':return np.column_stack([raw,scores]).astype(np.float32)
    raise ValueError('Unknown nonlinear meta feature representation')


@dataclass
class NonlinearStackBundle:
    estimator:object
    representation:str
    source_paths:list
    source_sha256:list
    raw_preprocessor:object
    raw_selected:object
    raw_features:list
    reference_path:str
    reference_sha256:str
    mix:float
    classes:list=field(default_factory=lambda:CLASSES.copy())
    engineered:bool=True
    metadata:dict=field(default_factory=dict)

    def __getstate__(self):return {k:v for k,v in self.__dict__.items() if k not in ['_models','_reference']}

    def predict_proba(self,frame):
        if not hasattr(self,'_reference'):
            if sha256(resolve_record_path(self.reference_path))!=self.reference_sha256:raise ValueError('Nonlinear reference model changed')
            self._reference=load_bundle(self.reference_path)
        raw=None;probabilities=None
        if self.representation!='scores':
            built=features(frame,self.raw_features,self.engineered)
            if self.raw_selected:built=built[self.raw_selected]
            raw=self.raw_preprocessor.transform(built).astype(np.float32)
        if self.representation!='raw':
            if not hasattr(self,'_models'):
                for p,checksum in zip(self.source_paths,self.source_sha256):
                    if sha256(resolve_record_path(p))!=checksum:raise ValueError('Nonlinear source model changed')
                self._models=[load_bundle(p) for p in self.source_paths]
            probabilities=np.stack([m.predict_proba(frame) for m in self._models],axis=1)
        x=meta_features(self.representation,raw,probabilities)
        candidate=self.estimator.predict_proba(x)
        return (1-self.mix)*self._reference.predict_proba(frame)+self.mix*candidate


def stage(role,template):
    train,val,schema,y,truth,oof,full,paths=get_bank(role)
    reference=read_json(ARTIFACTS/'runs'/SOURCES[role]/'run.json');base=load_bundle(reference['model_path'])
    raw_train=base.transform(train);raw_val=base.transform(val)
    reference_saved=pd.read_parquet(resolve_record_path(reference['prediction_path']))
    np.testing.assert_array_equal(reference_saved.source_id,val.id);np.testing.assert_array_equal(reference_saved.truth,truth)
    reference_p=reference_saved[['p_'+c for c in CLASSES]].to_numpy();digests=[sha256(resolve_record_path(p)) for p in paths]
    counts=np.bincount(y,minlength=10);weights=(len(y)/(10*counts))**template['weight_power'];weights=weights[y]/weights[y].mean();rows=[]
    for representation in ['raw','scores','raw_scores']:
        folder=STUDY/role/representation;folder.mkdir(parents=True,exist_ok=True);fit_path=folder/'fit.json';model_path=folder/'meta.joblib';fit=read_json(fit_path)
        if fit and fit.get('status')=='complete':
            if fit['plan_sha256']!=sha256(PLAN) or fit['model_sha256']!=sha256(model_path):raise ValueError('Nonlinear meta cache changed')
            estimator=joblib.load(model_path)
        else:
            x=meta_features(representation,raw_train,oof)
            write_json(RESEARCH/'nonlinear_stack_focus_progress.json',{'status':'training_nonlinear_meta','outer':role,'representation':representation,
                'meta_features':x.shape[1],'fixed_rounds':template['best_iteration'],'completed_stage_recipes':len(rows)})
            params={**template.get('params',{}),'n_estimators':template['best_iteration'],'n_jobs':4}
            estimator=make_estimator('lightgbm',42,params);start=time.perf_counter();estimator.fit(x,y,sample_weight=weights)
            joblib.dump(estimator,model_path,compress=3);fit={'status':'complete','plan_sha256':sha256(PLAN),'model_sha256':sha256(model_path),
                'train_seconds':time.perf_counter()-start,'meta_features':x.shape[1],'rows':len(y)};write_json(fit_path,fit)
        cached_candidate=estimator.predict_proba(meta_features(representation,raw_val,full))
        for mix in [.5,1.]:
            run_id=f'nonlinear_stack_focus-v1-{role}-{representation}-m{mix}-42';destination=ARTIFACTS/'runs'/run_id/'run.json';old=read_json(destination)
            if old and old.get('status')=='complete':
                if old['plan_sha256']!=sha256(PLAN):raise ValueError('Saved nonlinear meta plan changed')
                for p,checksum in [(old['model_path'],old['model_sha256']),(old['prediction_path'],old['prediction_sha256'])]:
                    if sha256(resolve_record_path(p))!=checksum:raise ValueError('Saved nonlinear artifact changed')
                rows.append(old);continue
            expected=(1-mix)*reference_p+mix*cached_candidate
            bundle=NonlinearStackBundle(estimator,representation,paths,digests,base.preprocessor,base.selected,schema['features'],
                reference['model_path'],sha256(resolve_record_path(reference['model_path'])),mix,
                metadata={'evaluation':role,'plan_sha256':sha256(PLAN)})
            bundle_path=ARTIFACTS/'models'/(run_id+'.joblib');joblib.dump(bundle,bundle_path,compress=3)
            restored=joblib.load(bundle_path);start=time.perf_counter();actual=restored.predict_proba(val);seconds=time.perf_counter()-start
            np.testing.assert_allclose(actual,expected,atol=2e-7,rtol=0);np.testing.assert_array_equal(actual.argmax(axis=1),expected.argmax(axis=1))
            np.testing.assert_allclose(restored.predict_proba(val.iloc[:131].iloc[::-1]),actual[:131][::-1],atol=2e-7,rtol=0)
            pred=pd.DataFrame({'source_id':val.id.to_numpy(),'truth':truth,'prediction':actual.argmax(axis=1),'confidence':actual.max(axis=1)})
            for c,name in enumerate(CLASSES):pred['p_'+name]=actual[:,c]
            pred_path=ARTIFACTS/'predictions'/(run_id+'.parquet');pred.to_parquet(pred_path,index=False)
            r={'id':run_id,'model':'nonlinear_oof_stack','study':'unsw-nonlinear-stack-focus-v1','status':'complete','evaluation':role,'seed':42,
                'representation':representation,'mix':mix,'metrics':evaluate(truth,actual,CLASSES),'train_seconds':fit['train_seconds'],
                'training_cost_scope':'Shared meta classifier per representation; base OOF/full costs recorded in source banks',
                'inference_seconds':seconds,'inference_cost_scope':'Cold complete raw-frame composite including source dependency loading',
                'model_path':str(bundle_path),'model_sha256':sha256(bundle_path),'model_bytes':bundle_path.stat().st_size,
                'prediction_path':str(pred_path),'prediction_sha256':sha256(pred_path),'plan_sha256':sha256(PLAN),'meta_feature_count':fit['meta_features'],
                'raw_feature_count':42,'feature_count':55,'engineered':True,'source_run_ids':[reference['id']],
                'train_rows':len(train),'evaluation_rows':len(val),'official_test_opened_in_this_campaign':False,'sota_status':'not_verified',
                'started_at':datetime.now(timezone.utc).isoformat(),'finished_at':datetime.now(timezone.utc).isoformat(),
                'reproduction':'python scripts/research_tree_guard.py unsw-nonlinear'}
            write_json(destination,r);rows.append(r);print({'id':run_id,'macro_f1':r['metrics']['macro_f1']},flush=True)
    return rows


def run():
    start=time.perf_counter();template=read_json(ARTIFACTS/'runs'/SOURCES['validation']/'run.json')
    plan={'study':'unsw-nonlinear-stack-focus-v1','template_id':template['id'],'template_model_sha256':sha256(resolve_record_path(template['model_path'])),
        'parameters':'Exactly existing strongest random-development LightGBM configuration, weight power and fixed best iteration; no new tuning',
        'representations':['raw55 control','log OOF class scores30','raw55 plus log OOF class scores30'],
        'outer_tracks':['validation','order_validation'],'mixes':[.5,1.],'meta_classifier_fits':6,'development_recipes':12,
        'source_oof_bank_random_sha256':read_json(RESEARCH/'ensemble_development.json')['oof_sha256'],
        'source_oof_bank_order_plan_sha256':read_json(RESEARCH/'blocked_oof_focus_development.json')['plan_sha256'],
        'training_scope':'Current outer training features and held-out source OOF predictions only; fixed rounds, no outer validation stopping',
        'promotion':'Same config random Macro-F1>=.6806223676856077, order>.5678788218057896, and both Analysis/Backdoor F1>=fixed references in each track; then new grouped confirmation',
        'boosting_hyperparameter_trials_added':0,'official_test_opened_in_this_campaign':False,'first_official_test_previously_opened':True,
        'source_sha256':sha256(Path(__file__)),'campaign_seconds_limit':3600,'process_tree_rss_gib_limit':20,
        'declared_at':datetime.now(timezone.utc).isoformat()}
    if PLAN.exists():
        old=read_json(PLAN)
        if any(old.get(k)!=v for k,v in plan.items() if k!='declared_at'):raise ValueError('Nonlinear stack plan changed')
    else:write_json(PLAN,plan)
    rows=stage('validation',template)+stage('order_validation',template)
    random_ref=read_json(ARTIFACTS/'runs/retrieval_fusion-42-5840236/run.json');order_ref=read_json(ARTIFACTS/'runs'/SOURCES['order_validation']/'run.json')
    refs={'validation':{c['class']:c['f1'] for c in random_ref['metrics']['per_class']},'order_validation':{c['class']:c['f1'] for c in order_ref['metrics']['per_class']}}
    eligible=[]
    for representation in ['scores','raw_scores']:
        for mix in [.5,1.]:
            tracks={r['evaluation']:r for r in rows if r['representation']==representation and r['mix']==mix}
            rare_ok=all(next(c['f1'] for c in r['metrics']['per_class'] if c['class']==label)>=refs[t][label] for t,r in tracks.items() for label in ['Analysis','Backdoor'])
            if tracks['validation']['metrics']['macro_f1']>=.6806223676856077 and tracks['order_validation']['metrics']['macro_f1']>.5678788218057896 and rare_ok:
                eligible.append({'representation':representation,'mix':mix,'random':tracks['validation']['metrics']['macro_f1'],'order':tracks['order_validation']['metrics']['macro_f1']})
    result={'status':'complete','development_recipes':len(rows),'best_random_macro_f1':max(r['metrics']['macro_f1'] for r in rows if r['evaluation']=='validation'),
        'best_order_macro_f1':max(r['metrics']['macro_f1'] for r in rows if r['evaluation']=='order_validation'),
        'eligible_for_group_confirmation':eligible,'plan_sha256':sha256(PLAN),'elapsed_seconds':time.perf_counter()-start,'official_test_opened_in_this_campaign':False}
    write_json(RESEARCH/'nonlinear_stack_focus_development.json',result);write_json(RESEARCH/'nonlinear_stack_focus_progress.json',result)
    return result


if __name__=='__main__':import_module('flowscope.nonlinear_stack_focus').run()
