"""Prospective file-order confirmation for the fixed feature-membership router."""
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
from .membership_router_focus import FeatureMembership,MembershipRouterBundle
from .nonlinear_stack_focus import NonlinearStackBundle,meta_features
from .standard_oof_bank import bank
from .paths import ARTIFACTS,RESEARCH,resolve_record_path

PLAN=RESEARCH/'membership_order_confirm_plan.json'
STUDY=ARTIFACTS/'benchmarks/unsw-membership-order-confirm-v1'


def run():
    previous=read_json(RESEARCH/'membership_router_focus_development.json');assert previous['eligible_for_separate_order_confirmation']
    standard=read_json(ARTIFACTS/'runs/nonlinear_stack_v2_focus-v1-order_validation-m1.0-42/run.json')
    plan={'study':'unsw-membership-order-confirm-v1','router_phase1_sha256':sha256(RESEARCH/'membership_router_focus_development.json'),
      'standard_branch_id':standard['id'],'standard_model_sha256':standard['model_sha256'],
      'novel_branch':'Raw55+log grouped-source-OOF30; fixed233-tree meta at seed42, weight power.5, mixed.5 with same-track full-feature control.',
      'inner_folds':'StratifiedGroupKFold3shuffle42, canonical raw42 groups fully isolated inside fitting partition; original full source models reused after provenance checks.',
      'membership':'Train-only unlabeled exact feature index; identical existing router rule; no gate threshold fitting.',
      'maximum_new_source_fits':9,'maximum_new_meta_fits':1,'maximum_development_recipes':1,
      'order_gate':'>=.5598830205516998 and Analysis/Backdoor F1>=fixed order control-.01',
      'next_step':'Only if all three fixed development criteria pass, declare independent full three-seed confirmation. No official-test evaluation here.',
      'boosting_hyperparameter_trials_added':0,'official_test_opened_in_this_campaign':False,'source_sha256':sha256(Path(__file__)),
      'model_class_sha256':sha256(Path(__file__).parent/'membership_router_focus.py'),'declared_at':datetime.now(timezone.utc).isoformat()}
    if PLAN.exists():
        old=read_json(PLAN)
        if any(old.get(k)!=v for k,v in plan.items() if k!='declared_at'):raise ValueError('Router order confirmation plan changed')
    else:write_json(PLAN,plan)
    identity='membership_order_confirm-v1-order_validation-42';destination=ARTIFACTS/'runs'/identity/'run.json'
    existing=read_json(destination)
    if existing and existing.get('status')=='complete':
        if existing['plan_sha256']!=sha256(PLAN):raise ValueError('Saved order confirmation plan changed')
        for p,digest in [(existing['model_path'],existing['model_sha256']),(existing['prediction_path'],existing['prediction_sha256'])]:
            if sha256(resolve_record_path(p))!=digest:raise ValueError('Saved router order artifacts changed')
        return read_json(RESEARCH/'membership_order_confirm_development.json')
    train,val,schema,y,truth,_,full,paths=bank('order_validation');STUDY.mkdir(parents=True,exist_ok=True)
    built=canonical(train,schema['features']);groups=pd.util.hash_pandas_object(built,index=False).to_numpy()
    if built.assign(_key=groups).drop_duplicates()._key.duplicated().any():raise ValueError('Order feature hash collision')
    folds=list(StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=42).split(train,y,groups));values={'source_id':train.id.to_numpy(),'truth':y,'groups':groups}
    for f,(fit,hold) in enumerate(folds):
        if np.intersect1d(groups[fit],groups[hold]).size:raise ValueError('Order duplicate group crossed an inner fold')
        if len(np.unique(y[fit]))!=10 or len(np.unique(y[hold]))!=10:raise ValueError('Missing order inner-fold class')
        values[f'fit{f}']=fit;values[f'hold{f}']=hold
    split_path=STUDY/'folds.npz'
    if split_path.exists():
        saved=np.load(split_path)
        for key,value in values.items():np.testing.assert_array_equal(saved[key],value)
    else:np.savez_compressed(split_path,**values)
    parents=[read_json(ARTIFACTS/'runs'/i/'run.json') for i in read_json(RESEARCH/'ensemble_development.json')['source_run_ids']];oof=np.zeros((len(train),3,10));fit_seconds=0.
    for m,parent in enumerate(parents):
        coverage=np.zeros(len(train),dtype=int)
        for f,(fit,hold) in enumerate(folds):
            write_json(RESEARCH/'membership_order_confirm_progress.json',{'status':'router_order_grouped_sources','source_model':parent['model'],'fold':f+1,'completed_oof_fits':m*3+f,'oof_fits':9})
            p,receipt=fit_source(parent,train,y,fit,hold,STUDY/f'source{m}/fold{f}',sha256(PLAN));oof[hold,m]=p;coverage[hold]+=1;fit_seconds+=receipt['fit_and_score_seconds']
        np.testing.assert_array_equal(coverage,np.ones(len(train),dtype=int))
    reference=read_json(ARTIFACTS/'runs'/SOURCES['order_validation']/'run.json');base=load_bundle(reference['model_path']);template=read_json(ARTIFACTS/'runs'/SOURCES['validation']/'run.json');meta_path=STUDY/'meta.joblib';receipt=read_json(STUDY/'meta_fit.json')
    if receipt and receipt.get('status')=='complete':
        if receipt['plan_sha256']!=sha256(PLAN) or receipt['model_sha256']!=sha256(meta_path):raise ValueError('Order meta cache changed')
        estimator=joblib.load(meta_path);meta_seconds=receipt['train_seconds']
    else:
        write_json(RESEARCH/'membership_order_confirm_progress.json',{'status':'router_order_meta_training'})
        counts=np.bincount(y,minlength=10);weight=(len(y)/(10*counts))**.5;weight=weight[y]/weight[y].mean()
        estimator=make_estimator('lightgbm',42,{**template.get('params',{}),'n_estimators':template['best_iteration'],'n_jobs':4});start=time.perf_counter();estimator.fit(meta_features('raw_scores',base.transform(train),oof),y,sample_weight=weight);meta_seconds=time.perf_counter()-start;joblib.dump(estimator,meta_path,compress=3)
        write_json(STUDY/'meta_fit.json',{'status':'complete','plan_sha256':sha256(PLAN),'model_sha256':sha256(meta_path),'train_seconds':meta_seconds})
    novel=NonlinearStackBundle(estimator,'raw_scores',paths,[sha256(resolve_record_path(p)) for p in paths],base.preprocessor,base.selected,schema['features'],reference['model_path'],sha256(resolve_record_path(reference['model_path'])),.5,metadata={'evaluation':'order_validation','plan_sha256':sha256(PLAN)})
    novel_path=STUDY/'novel_head.joblib';joblib.dump(novel,novel_path,compress=3);index=FeatureMembership.fit(train,schema['features']);index_path=STUDY/'unlabeled_feature_membership.joblib';joblib.dump(index,index_path,compress=3);known=index.query(val)
    if sha256(resolve_record_path(standard['model_path']))!=standard['model_sha256']:raise ValueError('Standard order branch changed')
    model=MembershipRouterBundle(standard['model_path'],standard['model_sha256'],str(novel_path),sha256(novel_path),str(index_path),sha256(index_path),schema['features'],metadata={'evaluation':'order_validation','plan_sha256':sha256(PLAN)})
    model_path=ARTIFACTS/'models'/(identity+'.joblib');joblib.dump(model,model_path,compress=3);start=time.perf_counter();p=joblib.load(model_path).predict_proba(val);inference=time.perf_counter()-start
    cached=pd.read_parquet(resolve_record_path(standard['prediction_path']));np.testing.assert_array_equal(cached.source_id,val.id)
    q=.5*base.predict_proba(val)+.5*estimator.predict_proba(meta_features('raw_scores',base.transform(val),full));expected=np.where(known[:,None],cached[['p_'+c for c in CLASSES]],q)
    np.testing.assert_allclose(p,expected,atol=2e-7,rtol=0);np.testing.assert_array_equal(p.argmax(axis=1),expected.argmax(axis=1));np.testing.assert_allclose(model.predict_proba(val.iloc[:131].iloc[::-1]),p[:131][::-1],atol=2e-7,rtol=0)
    pred=pd.DataFrame({'source_id':val.id.to_numpy(),'truth':truth,'prediction':p.argmax(axis=1),'confidence':p.max(axis=1),'training_feature_group_seen':known})
    for c,label in enumerate(CLASSES):pred['p_'+label]=p[:,c]
    prediction=ARTIFACTS/'predictions'/(identity+'.parquet');pred.to_parquet(prediction,index=False);metrics=evaluate(truth,p,CLASSES)
    record={'id':identity,'model':'feature_membership_router','study':'unsw-membership-order-confirm-v1','status':'complete','evaluation':'order_validation','seed':42,'metrics':metrics,
      'train_seconds':fit_seconds+meta_seconds,'training_cost_scope':'Own nine source OOF fits plus meta; full source and standard head reused','inference_seconds':inference,
      'raw_feature_count':42,'feature_count':55,'meta_feature_count':85,'engineered':True,'train_rows':len(train),'evaluation_rows':len(val),'seen_training_group_rows':int(known.sum()),'membership_has_labels':False,
      'model_path':str(model_path),'model_sha256':sha256(model_path),'model_bytes':model_path.stat().st_size,'prediction_path':str(prediction),'prediction_sha256':sha256(prediction),'plan_sha256':sha256(PLAN),
      'started_at':datetime.now(timezone.utc).isoformat(),'finished_at':datetime.now(timezone.utc).isoformat(),'official_test_opened_in_this_campaign':False,'sota_status':'not_verified','reproduction':'python scripts/research_tree_guard.py unsw-membership-order'}
    write_json(destination,record);refs={c['class']:c['f1'] for c in reference['metrics']['per_class']};good=metrics['macro_f1']>=.5598830205516998 and all(next(c['f1'] for c in metrics['per_class'] if c['class']==label)>=refs[label]-.01 for label in ['Analysis','Backdoor'])
    result={'status':'complete','total_development_recipes':1,'random_macro_f1':previous['random_macro_f1'],'group_macro_f1':previous['group_macro_f1'],'order_macro_f1':metrics['macro_f1'],
      'eligible_for_full_three_seed_confirmation':good,'plan_sha256':sha256(PLAN),'official_test_opened_in_this_campaign':False,'eligible_for_official_test':False}
    write_json(RESEARCH/'membership_order_confirm_development.json',result);write_json(RESEARCH/'membership_order_confirm_progress.json',result);print(result,flush=True);return result


if __name__=='__main__':import_module('flowscope.membership_order_confirm').run()
