"""Keep source training size consistent between OOF meta-training and inference."""
from dataclasses import dataclass,field
from datetime import datetime,timezone
from importlib import import_module
from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from .blocked_oof_focus import fit_source
from .confusion_focus import SOURCES
from .data import CLASSES
from .io import read_json,write_json,sha256
from .modeling import load_bundle,features
from .metrics import evaluate
from .nonlinear_stack_focus import meta_features
from .standard_oof_bank import bank,STUDY as SOURCE_BANK
from .paths import ARTIFACTS,RESEARCH,resolve_record_path

PLAN=RESEARCH/'fold_consistent_focus_plan.json'
STUDY=ARTIFACTS/'benchmarks/unsw-fold-consistent-focus-v1'


def pool_predictions(estimator,raw,fold_probabilities,pooling):
    if pooling=='base_mean':return estimator.predict_proba(meta_features('raw_scores',raw,np.mean(fold_probabilities,axis=0)))
    if pooling=='meta_mean':return np.mean([estimator.predict_proba(meta_features('raw_scores',raw,p)) for p in fold_probabilities],axis=0)
    raise ValueError('Unknown fold pooling')


@dataclass
class FoldConsistentBundle:
    estimator:object
    source_paths:list
    source_sha256:list
    raw_preprocessor:object
    raw_selected:object
    raw_features:list
    reference_path:str
    reference_sha256:str
    pooling:str
    mix:float
    classes:list=field(default_factory=lambda:CLASSES.copy())
    engineered:bool=True
    metadata:dict=field(default_factory=dict)

    def __getstate__(self):return {k:v for k,v in self.__dict__.items() if k not in ['_models','_reference']}

    def predict_proba(self,frame):
        if not hasattr(self,'_models'):
            for paths,digests in zip(self.source_paths,self.source_sha256):
                for p,digest in zip(paths,digests):
                    if sha256(resolve_record_path(p))!=digest:raise ValueError('Fold source model changed')
            if sha256(resolve_record_path(self.reference_path))!=self.reference_sha256:raise ValueError('Fold reference model changed')
            self._models=[[load_bundle(p) for p in paths] for paths in self.source_paths];self._reference=load_bundle(self.reference_path)
        raw=features(frame,self.raw_features,True)
        if self.raw_selected:raw=raw[self.raw_selected]
        raw=self.raw_preprocessor.transform(raw).astype(np.float32)
        fold_probabilities=[np.stack([m.predict_proba(frame) for m in models],axis=1) for models in self._models]
        candidate=pool_predictions(self.estimator,raw,fold_probabilities,self.pooling)
        return (1-self.mix)*self._reference.predict_proba(frame)+self.mix*candidate


def stage(role,recipes):
    train,val,schema,y,truth,oof,_,_=bank(role)
    template=read_json(ARTIFACTS/'runs'/SOURCES['validation']/'run.json')
    if role=='order_validation':
        meta_folder=ARTIFACTS/'benchmarks/unsw-nonlinear-stack-v2-focus'/role
        expected_plan=sha256(RESEARCH/'nonlinear_stack_v2_focus_plan.json')
    elif role=='validation':
        meta_folder=ARTIFACTS/'benchmarks/unsw-nonlinear-stack-focus-v1'/role/'raw_scores'
        expected_plan=sha256(RESEARCH/'nonlinear_stack_focus_plan.json')
    else:
        from .nonlinear_stack_v2_focus import stage as fixed_meta_stage
        fixed_meta_stage(role,[1.],template)
        meta_folder=ARTIFACTS/'benchmarks/unsw-nonlinear-stack-v2-focus'/role
        expected_plan=sha256(RESEARCH/'nonlinear_stack_v2_focus_plan.json')
    meta_record=read_json(meta_folder/'fit.json');meta_path=meta_folder/'meta.joblib'
    if meta_record['plan_sha256']!=expected_plan or meta_record['model_sha256']!=sha256(meta_path):raise ValueError('Fixed nonlinear estimator changed')
    estimator=joblib.load(meta_path);reference=read_json(ARTIFACTS/'runs'/SOURCES[role]/'run.json');base=load_bundle(reference['model_path'])
    parents=[read_json(ARTIFACTS/'runs'/i/'run.json') for i in read_json(RESEARCH/'ensemble_development.json')['source_run_ids']]
    folds=list(StratifiedKFold(n_splits=3,shuffle=True,random_state=42).split(train,y));source_paths=[];source_sha=[];fold_p=[]
    for f,(fit,hold) in enumerate(folds):
        paths=[];digests=[];probabilities=[]
        for m,parent in enumerate(parents):
            write_json(RESEARCH/'fold_consistent_focus_progress.json',{'status':'fold_consistent_source','outer':role,'fold':f+1,'source_model':parent['model']})
            folder=(STUDY if role=='validation' else SOURCE_BANK)/role/f'source{m}/fold{f}'
            if role=='validation':
                held,record=fit_source(parent,train,y,fit,hold,folder,sha256(PLAN))
                np.testing.assert_allclose(held,oof[hold,m],atol=2e-7,rtol=0)
            else:
                record=read_json(folder/'fit.json');saved=np.load(folder/'held.npz')
                if record['plan_sha256']!=sha256(RESEARCH/'standard_oof_bank_plan.json') or record['predictions_sha256']!=sha256(folder/'held.npz'):raise ValueError('Uniform fold prediction changed')
                np.testing.assert_array_equal(saved['fit_indices'],fit);np.testing.assert_array_equal(saved['held_indices'],hold)
            path=folder/'model.joblib'
            if record['model_sha256']!=sha256(path):raise ValueError('Uniform fold model changed')
            paths.append(str(path));digests.append(sha256(path));probabilities.append(load_bundle(path).predict_proba(val))
        source_paths.append(paths);source_sha.append(digests);fold_p.append(np.stack(probabilities,axis=1))
    raw=base.transform(val);saved=pd.read_parquet(resolve_record_path(reference['prediction_path']));np.testing.assert_array_equal(saved.source_id,val.id);np.testing.assert_array_equal(saved.truth,truth)
    reference_p=saved[['p_'+c for c in CLASSES]].to_numpy();rows=[]
    for pooling,mix in recipes:
        run_id=f'fold_consistent_focus-v1-{role}-{pooling}-m{mix}-42';dest=ARTIFACTS/'runs'/run_id/'run.json';old=read_json(dest)
        if old and old.get('status')=='complete':
            if old['plan_sha256']!=sha256(PLAN):raise ValueError('Fold-consistent plan changed')
            for p,digest in [(old['model_path'],old['model_sha256']),(old['prediction_path'],old['prediction_sha256'])]:
                if sha256(resolve_record_path(p))!=digest:raise ValueError('Fold-consistent artifact changed')
            rows.append(old);continue
        expected=(1-mix)*reference_p+mix*pool_predictions(estimator,raw,fold_p,pooling)
        bundle=FoldConsistentBundle(estimator,source_paths,source_sha,base.preprocessor,base.selected,schema['features'],reference['model_path'],sha256(resolve_record_path(reference['model_path'])),pooling,mix,
            metadata={'evaluation':role,'plan_sha256':sha256(PLAN)})
        path=ARTIFACTS/'models'/(run_id+'.joblib');joblib.dump(bundle,path,compress=3)
        start=time.perf_counter();actual=joblib.load(path).predict_proba(val);seconds=time.perf_counter()-start
        np.testing.assert_allclose(actual,expected,atol=2e-7,rtol=0);np.testing.assert_array_equal(actual.argmax(axis=1),expected.argmax(axis=1))
        np.testing.assert_allclose(bundle.predict_proba(val.iloc[:131].iloc[::-1]),actual[:131][::-1],atol=2e-7,rtol=0)
        pred=pd.DataFrame({'source_id':val.id.to_numpy(),'truth':truth,'prediction':actual.argmax(axis=1),'confidence':actual.max(axis=1)})
        for c,name in enumerate(CLASSES):pred['p_'+name]=actual[:,c]
        pred_path=ARTIFACTS/'predictions'/(run_id+'.parquet');pred.to_parquet(pred_path,index=False)
        r={'id':run_id,'model':'fold_consistent_stack','study':'unsw-fold-consistent-focus-v1','status':'complete','evaluation':role,'seed':42,
           'pooling':pooling,'mix':mix,'metrics':evaluate(truth,actual,CLASSES),'train_seconds':0,
           'training_cost_scope':'Fixed meta estimator reused; nine source models and their actual fit costs recorded in fold receipts',
           'inference_seconds':seconds,'source_paths':source_paths,'meta_estimator_sha256':sha256(meta_path),
           'model_path':str(path),'model_sha256':sha256(path),'model_bytes':path.stat().st_size,'prediction_path':str(pred_path),'prediction_sha256':sha256(pred_path),
           'plan_sha256':sha256(PLAN),'raw_feature_count':42,'feature_count':55,'meta_feature_count':85,'engineered':True,'train_rows':len(train),'evaluation_rows':len(val),
           'started_at':datetime.now(timezone.utc).isoformat(),'finished_at':datetime.now(timezone.utc).isoformat(),
           'official_test_opened_in_this_campaign':False,'sota_status':'not_verified','reproduction':'python scripts/research_tree_guard.py unsw-fold-consistent'}
        write_json(dest,r);rows.append(r);print({'id':run_id,'macro_f1':r['metrics']['macro_f1']},flush=True)
    return rows


def run():
    plan={'study':'unsw-fold-consistent-focus-v1','hypothesis':'Full-training source models have a different fit-size distribution from two-thirds-fit OOF meta inputs. Use three existing fold source triplets at inference.',
      'pooling':['base_mean','meta_mean'],'mixes':[.5,1.],
      'meta_estimator':'Reuse fixed raw85-feature estimator from uniform-OOF v2 for order; v1 random estimator; identical fixed configuration for group.',
      'order_meta_sha256':sha256(ARTIFACTS/'benchmarks/unsw-nonlinear-stack-v2-focus/order_validation/meta.joblib'),
      'random_meta_sha256':sha256(ARTIFACTS/'benchmarks/unsw-nonlinear-stack-focus-v1/validation/raw_scores/meta.joblib'),
      'source_bank_plan_sha256':sha256(RESEARCH/'standard_oof_bank_plan.json'),
      'order_gate':'>.5678788218057896 and Analysis/Backdoor F1>=fixed order LightGBM control',
      'selection':'Highest passing order recipe fixed before random/group; random>=.6806223676856077 and rare F1>=retrieval reference; group>=.652484154584042 and rare F1>=group control-.005',
      'screening_recipes':4,'maximum_development_recipes':6,'maximum_new_source_fits':21,
      'boosting_hyperparameter_trials_added':0,'official_test_opened_in_this_campaign':False,
      'source_sha256':sha256(Path(__file__)),'declared_at':datetime.now(timezone.utc).isoformat()}
    if PLAN.exists():
        old=read_json(PLAN)
        if any(old.get(k)!=v for k,v in plan.items() if k!='declared_at'):raise ValueError('Fold-consistent plan changed')
    else:write_json(PLAN,plan)
    rows=stage('order_validation',[(p,m) for p in plan['pooling'] for m in plan['mixes']]);control=read_json(ARTIFACTS/'runs'/SOURCES['order_validation']/'run.json')
    ref={c['class']:c['f1'] for c in control['metrics']['per_class']};eligible=[]
    for r in rows:
        values={c['class']:c['f1'] for c in r['metrics']['per_class']}
        if r['metrics']['macro_f1']>.5678788218057896 and all(values[c]>=ref[c] for c in ['Analysis','Backdoor']):eligible.append(r)
    result={'status':'complete','order_screening_passed':bool(eligible),'best_order_macro_f1':max(r['metrics']['macro_f1'] for r in rows),'eligible_for_seed_confirmation':False,'official_test_opened_in_this_campaign':False,'plan_sha256':sha256(PLAN)}
    if eligible:
        chosen=max(eligible,key=lambda r:r['metrics']['macro_f1']);selection={'pooling':chosen['pooling'],'mix':chosen['mix'],'order_id':chosen['id'],'plan_sha256':sha256(PLAN)}
        selection_path=STUDY/'selection.json'
        if selection_path.exists():
            if read_json(selection_path)!=selection:raise ValueError('Fold-consistent selection changed')
        else:write_json(selection_path,selection)
        random=stage('validation',[(chosen['pooling'],chosen['mix'])])[0];rows.append(random)
        ref=read_json(ARTIFACTS/'runs/retrieval_fusion-42-5840236/run.json');a={c['class']:c['f1'] for c in random['metrics']['per_class']};b={c['class']:c['f1'] for c in ref['metrics']['per_class']}
        if random['metrics']['macro_f1']>=.6806223676856077 and all(a[c]>=b[c] for c in ['Analysis','Backdoor']):
            group=stage('group_validation',[(chosen['pooling'],chosen['mix'])])[0];rows.append(group)
            ref=read_json(ARTIFACTS/'runs'/SOURCES['group_validation']/'run.json');a={c['class']:c['f1'] for c in group['metrics']['per_class']};b={c['class']:c['f1'] for c in ref['metrics']['per_class']}
            result['eligible_for_seed_confirmation']=group['metrics']['macro_f1']>=.652484154584042 and all(a[c]>=b[c]-.005 for c in ['Analysis','Backdoor'])
        result['selection']=selection
    result['total_development_recipes']=len(rows);write_json(RESEARCH/'fold_consistent_focus_development.json',result);write_json(RESEARCH/'fold_consistent_focus_progress.json',result);return result


if __name__=='__main__':import_module('flowscope.fold_consistent_focus').run()
