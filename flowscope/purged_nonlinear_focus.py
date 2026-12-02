"""Nonlinear stacking with duplicate groups excluded inside every source fold."""
from datetime import datetime,timezone
from importlib import import_module
from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from .blocked_oof_focus import fit_source
from .confusion_focus import SOURCES,canonical
from .data import CLASSES
from .io import read_json,write_json,sha256
from .metrics import evaluate
from .modeling import load_bundle,make_estimator
from .nonlinear_stack_focus import NonlinearStackBundle,meta_features
from .standard_oof_bank import bank
from .paths import ARTIFACTS,RESEARCH,resolve_record_path

PLAN=RESEARCH/'purged_nonlinear_focus_plan.json'
STUDY=ARTIFACTS/'benchmarks/unsw-purged-nonlinear-focus-v1'


def grouped_bank(role):
    train,val,schema,y,truth,_,full,paths=bank(role);built=canonical(train,schema['features']);groups=pd.util.hash_pandas_object(built,index=False).to_numpy()
    if built.assign(_key=groups).drop_duplicates()._key.duplicated().any():raise ValueError('Feature-group hash collision')
    folds=list(StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=42).split(train,y,groups));folder=STUDY/role;folder.mkdir(parents=True,exist_ok=True)
    split_path=folder/'folds.npz';values={'source_id':train.id.to_numpy(),'truth':y,'groups':groups}
    for f,(fit,hold) in enumerate(folds):
        if np.intersect1d(groups[fit],groups[hold]).size:raise ValueError('Duplicate group crossed inner fitting/held partition')
        if len(np.unique(y[fit]))!=10 or len(np.unique(y[hold]))!=10:raise ValueError('Missing class in purged fold')
        values[f'fit{f}']=fit;values[f'hold{f}']=hold
    if split_path.exists():
        saved=np.load(split_path)
        for key,value in values.items():np.testing.assert_array_equal(saved[key],value)
    else:np.savez_compressed(split_path,**values)
    parents=[read_json(ARTIFACTS/'runs'/i/'run.json') for i in read_json(RESEARCH/'ensemble_development.json')['source_run_ids']]
    oof=np.zeros((len(train),3,10));receipts=[]
    for m,parent in enumerate(parents):
        coverage=np.zeros(len(train),dtype=int)
        for f,(fit,hold) in enumerate(folds):
            write_json(RESEARCH/'purged_nonlinear_focus_progress.json',{'status':'purged_nonlinear_source_training','outer':role,'source_model':parent['model'],'fold':f+1,'completed_oof_fits':m*3+f,'oof_fits':9})
            legacy=ARTIFACTS/'benchmarks/unsw-group-oof-focus-v1'/f'{m}-{parent["model"]}-fold{f}'
            if role=='validation' and (legacy/'fit.json').is_file():
                receipt=read_json(legacy/'fit.json');saved=np.load(legacy/'held_predictions.npz')
                if receipt['plan_sha256']!=sha256(RESEARCH/'group_oof_focus_plan.json') or receipt['source_run_id']!=parent['id']:raise ValueError('Legacy grouped source provenance changed')
                if receipt['model_sha256']!=sha256(legacy/'model.joblib') or receipt['predictions_sha256']!=sha256(legacy/'held_predictions.npz'):raise ValueError('Legacy grouped artifacts changed')
                np.testing.assert_array_equal(saved['training_indices'],fit);np.testing.assert_array_equal(saved['held_indices'],hold);np.testing.assert_array_equal(saved['source_id'],train.id.to_numpy()[hold]);np.testing.assert_array_equal(saved['truth'],y[hold]);p=saved['probabilities']
                receipts.append({'source':m,'fold':f,'legacy_fit':str(legacy/'fit.json'),'legacy_fit_sha256':sha256(legacy/'fit.json')})
            else:
                p,receipt=fit_source(parent,train,y,fit,hold,folder/f'source{m}/fold{f}',sha256(PLAN));receipts.append({'source':m,'fold':f,'fit':receipt})
            oof[hold,m]=p;coverage[hold]+=1
        np.testing.assert_array_equal(coverage,np.ones(len(train),dtype=int));print('Purged nonlinear source complete',role,parent['model'],flush=True)
    write_json(folder/'bank.json',{'status':'complete','plan_sha256':sha256(PLAN),'split_sha256':sha256(split_path),'source_full_paths':paths,'fold_receipts':receipts})
    return train,val,schema,y,truth,oof,full,paths


def stage(role,mixes):
    train,val,schema,y,truth,oof,full,paths=grouped_bank(role);reference=read_json(ARTIFACTS/'runs'/SOURCES[role]/'run.json');base=load_bundle(reference['model_path'])
    template=read_json(ARTIFACTS/'runs'/SOURCES['validation']/'run.json');folder=STUDY/role;meta_path=folder/'meta.joblib';receipt=read_json(folder/'meta_fit.json')
    if receipt and receipt.get('status')=='complete':
        if receipt['plan_sha256']!=sha256(PLAN) or receipt['model_sha256']!=sha256(meta_path):raise ValueError('Purged nonlinear meta cache changed')
        estimator=joblib.load(meta_path);seconds=receipt['train_seconds']
    else:
        write_json(RESEARCH/'purged_nonlinear_focus_progress.json',{'status':'purged_nonlinear_meta_training','outer':role})
        counts=np.bincount(y,minlength=10);weight=(len(y)/(10*counts))**.5;weight=weight[y]/weight[y].mean()
        estimator=make_estimator('lightgbm',42,{**template.get('params',{}),'n_estimators':template['best_iteration'],'n_jobs':4})
        start=time.perf_counter();estimator.fit(meta_features('raw_scores',base.transform(train),oof),y,sample_weight=weight);seconds=time.perf_counter()-start;joblib.dump(estimator,meta_path,compress=3)
        write_json(folder/'meta_fit.json',{'status':'complete','plan_sha256':sha256(PLAN),'model_sha256':sha256(meta_path),'train_seconds':seconds})
    q=estimator.predict_proba(meta_features('raw_scores',base.transform(val),full));saved=pd.read_parquet(resolve_record_path(reference['prediction_path']));np.testing.assert_array_equal(saved.source_id,val.id);np.testing.assert_array_equal(saved.truth,truth);rp=saved[['p_'+c for c in CLASSES]].to_numpy();rows=[]
    for mix in mixes:
        identity=f'purged_nonlinear_focus-v1-{role}-m{mix}-42';dest=ARTIFACTS/'runs'/identity/'run.json';old=read_json(dest)
        if old and old.get('status')=='complete':
            if old['plan_sha256']!=sha256(PLAN):raise ValueError('Purged nonlinear recipe plan changed')
            for p,digest in [(old['model_path'],old['model_sha256']),(old['prediction_path'],old['prediction_sha256'])]:
                if sha256(resolve_record_path(p))!=digest:raise ValueError('Purged nonlinear recipe artifact changed')
            rows.append(old);continue
        model=NonlinearStackBundle(estimator,'raw_scores',paths,[sha256(resolve_record_path(p)) for p in paths],base.preprocessor,base.selected,schema['features'],reference['model_path'],sha256(resolve_record_path(reference['model_path'])),mix,metadata={'evaluation':role,'plan_sha256':sha256(PLAN),'inner_duplicate_groups_isolated':True})
        path=ARTIFACTS/'models'/(identity+'.joblib');joblib.dump(model,path,compress=3);start=time.perf_counter();actual=joblib.load(path).predict_proba(val);inference=time.perf_counter()-start;expected=(1-mix)*rp+mix*q
        np.testing.assert_allclose(actual,expected,atol=2e-7,rtol=0);np.testing.assert_array_equal(actual.argmax(axis=1),expected.argmax(axis=1));np.testing.assert_allclose(model.predict_proba(val.iloc[:131].iloc[::-1]),actual[:131][::-1],atol=2e-7,rtol=0)
        pred=pd.DataFrame({'source_id':val.id.to_numpy(),'truth':truth,'prediction':actual.argmax(axis=1),'confidence':actual.max(axis=1)})
        for c,name in enumerate(CLASSES):pred['p_'+name]=actual[:,c]
        prediction=ARTIFACTS/'predictions'/(identity+'.parquet');pred.to_parquet(prediction,index=False)
        r={'id':identity,'model':'nonlinear_oof_stack','study':'unsw-purged-nonlinear-focus-v1','status':'complete','evaluation':role,'seed':42,'mix':mix,'inner_duplicate_groups_isolated':True,
           'metrics':evaluate(truth,actual,CLASSES),'train_seconds':seconds,'training_cost_scope':'Shared meta estimator; all source costs/provenance in fold receipts','inference_seconds':inference,
           'raw_feature_count':42,'feature_count':55,'meta_feature_count':85,'engineered':True,'train_rows':len(train),'evaluation_rows':len(val),
           'model_path':str(path),'model_sha256':sha256(path),'model_bytes':path.stat().st_size,'prediction_path':str(prediction),'prediction_sha256':sha256(prediction),'plan_sha256':sha256(PLAN),
           'started_at':datetime.now(timezone.utc).isoformat(),'finished_at':datetime.now(timezone.utc).isoformat(),'official_test_opened_in_this_campaign':False,'sota_status':'not_verified','reproduction':'python scripts/research_tree_guard.py unsw-purged-nonlinear'}
        write_json(dest,r);rows.append(r);print({'id':identity,'macro_f1':r['metrics']['macro_f1']},flush=True)
    return rows


def run():
    plan={'study':'unsw-purged-nonlinear-focus-v1','motivation':'Standard-inner-OOF nonlinear stack has random three-seed mean.69690 but grouped seed42.63716 below its.65024 baseline. Replace source folds with raw42-feature-group-disjoint folds.',
      'group_probe_sha256':sha256(RESEARCH/'nonlinear_group_probe_development.json'),'source_bank_plan_sha256':sha256(RESEARCH/'standard_oof_bank_plan.json'),
      'inner_folds':'StratifiedGroupKFold3shuffle42; canonical raw42 feature hash, actual-value collision check; fitting and held groups disjoint; each row held exactly once.',
      'full_sources':'Reuse checksum/row-verified same-role full source models from uniform bank; random role reuses the exact previous grouped training source models when their indices and provenance match.',
      'meta':'Same fixed233-tree LightGBM raw55+logOOF30, weight power.5; no additional architecture or parameter search.',
      'mixes':[.5,1.],'screening_outer':'group_validation','screening_recipes':2,'maximum_development_recipes':4,'maximum_new_source_oof_fits':27,
      'group_gate':'>=.656484154584042 and both rare F1>=fixed group control-.005; choose highest passing mixture before random evaluation',
      'random_gate':'>=.68 and rare F1>=registered retrieval reference-.005','order_gate':'>=.5598830205516998 and rare F1>=fixed order control-.01',
      'next_step':'Separate three-seed confirmation required after all gates; no official test in this campaign.',
      'boosting_hyperparameter_trials_added':0,'official_test_opened_in_this_campaign':False,'source_sha256':sha256(Path(__file__)),
      'helper_sha256':sha256(Path(__file__).parent/'blocked_oof_focus.py'),'declared_at':datetime.now(timezone.utc).isoformat()}
    if PLAN.exists():
        old=read_json(PLAN)
        if any(old.get(k)!=v for k,v in plan.items() if k!='declared_at'):raise ValueError('Purged nonlinear plan changed')
    else:write_json(PLAN,plan)
    rows=stage('group_validation',[.5,1.]);ref=read_json(ARTIFACTS/'runs'/SOURCES['group_validation']/'run.json');refs={c['class']:c['f1'] for c in ref['metrics']['per_class']}
    eligible=[r for r in rows if r['metrics']['macro_f1']>=.656484154584042 and all(next(c['f1'] for c in r['metrics']['per_class'] if c['class']==label)>=refs[label]-.005 for label in ['Analysis','Backdoor'])]
    result={'status':'complete','group_screening_passed':bool(eligible),'best_group_macro_f1':max(r['metrics']['macro_f1'] for r in rows),'eligible_for_seed_confirmation':False,'plan_sha256':sha256(PLAN),'official_test_opened_in_this_campaign':False}
    if eligible:
        chosen=max(eligible,key=lambda r:r['metrics']['macro_f1']);selection={'mix':chosen['mix'],'group_id':chosen['id'],'plan_sha256':sha256(PLAN)};path=STUDY/'selection.json'
        if path.exists():
            if read_json(path)!=selection:raise ValueError('Purged nonlinear selection changed')
        else:write_json(path,selection)
        for role,threshold in [('validation',.68),('order_validation',.5598830205516998)]:
            r=stage(role,[chosen['mix']])[0];rows.append(r);reference='retrieval_fusion-42-5840236' if role=='validation' else SOURCES[role];ref=read_json(ARTIFACTS/'runs'/reference/'run.json');refs={c['class']:c['f1'] for c in ref['metrics']['per_class']};margin=.005 if role=='validation' else .01
            good=r['metrics']['macro_f1']>=threshold and all(next(c['f1'] for c in r['metrics']['per_class'] if c['class']==label)>=refs[label]-margin for label in ['Analysis','Backdoor'])
            if not good:break
            if role=='order_validation':result['eligible_for_seed_confirmation']=True
        result['selection']=selection
    result['total_development_recipes']=len(rows);write_json(RESEARCH/'purged_nonlinear_focus_development.json',result);write_json(RESEARCH/'purged_nonlinear_focus_progress.json',result);return result


if __name__=='__main__':import_module('flowscope.purged_nonlinear_focus').run()
