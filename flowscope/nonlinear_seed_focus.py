"""Prospective three-seed stability study of the fixed nonlinear development model."""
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
from .data import CLASSES,load_development
from .ensembles import fixed_fold_fit
from .io import read_json,write_json,sha256
from .metrics import evaluate,paired_bootstrap,paired_feature_group_bootstrap
from .modeling import load_bundle,make_estimator,VotingBundle
from .nonlinear_stack_focus import NonlinearStackBundle,meta_features
from .paths import ARTIFACTS,RESEARCH,resolve_record_path

PLAN=RESEARCH/'nonlinear_seed_focus_plan.json'
STUDY=ARTIFACTS/'benchmarks/unsw-nonlinear-seed-focus-v1'
REUSED_STACK='nonlinear_stack_focus-v1-validation-raw_scores-m1.0-42'


def publish(model,identity,model_name,seed,train,val,fit_seconds,metadata,expected=None):
    dest=ARTIFACTS/'runs'/identity/'run.json';old=read_json(dest)
    if old and old.get('status')=='complete':
        if old['plan_sha256']!=sha256(PLAN):raise ValueError('Nonlinear seed plan changed')
        for p,digest in [(old['model_path'],old['model_sha256']),(old['prediction_path'],old['prediction_sha256'])]:
            if sha256(resolve_record_path(p))!=digest:raise ValueError('Nonlinear seed artifact changed')
        return old
    model_path=ARTIFACTS/'models'/(identity+'.joblib');joblib.dump(model,model_path,compress=3)
    start=time.perf_counter();restored=joblib.load(model_path);p=restored.predict_proba(val);seconds=time.perf_counter()-start
    if expected is not None:
        np.testing.assert_allclose(p,expected,atol=2e-7,rtol=0);np.testing.assert_array_equal(p.argmax(axis=1),expected.argmax(axis=1))
    np.testing.assert_allclose(restored.predict_proba(val.iloc[:131].iloc[::-1]),p[:131][::-1],atol=2e-7,rtol=0)
    truth=val.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy();pred=pd.DataFrame({'source_id':val.id.to_numpy(),'truth':truth,'prediction':p.argmax(axis=1),'confidence':p.max(axis=1)})
    for c,name in enumerate(CLASSES):pred['p_'+name]=p[:,c]
    path=ARTIFACTS/'predictions'/(identity+'.parquet');pred.to_parquet(path,index=False)
    r={'id':identity,'model':model_name,'study':'unsw-nonlinear-seed-focus-v1','status':'complete','evaluation':'validation','seed':seed,
       'metrics':evaluate(truth,p,CLASSES),'train_seconds':fit_seconds,'training_cost_scope':'This candidate own meta fit; shared base fits have separate fold/full receipts',
       'inference_seconds':seconds,'inference_cost_scope':'Cold raw-frame complete composite including dependency loading','raw_feature_count':42,'feature_count':55,'meta_feature_count':85,'engineered':True,
       'train_rows':len(train),'evaluation_rows':len(val),'model_path':str(model_path),'model_sha256':sha256(model_path),'model_bytes':model_path.stat().st_size,
       'prediction_path':str(path),'prediction_sha256':sha256(path),'plan_sha256':sha256(PLAN),'ensemble_metadata':metadata,
       'started_at':datetime.now(timezone.utc).isoformat(),'finished_at':datetime.now(timezone.utc).isoformat(),'official_test_opened_in_this_campaign':False,
       'sota_status':'not_verified','reproduction':'python scripts/research_tree_guard.py unsw-nonlinear-seeds'}
    write_json(dest,r);print({'id':identity,'macro_f1':r['metrics']['macro_f1']},flush=True);return r


def new_seed(seed,parents,template):
    train,val,schema=load_development();y=train.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy();truth=val.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy()
    folds=list(StratifiedKFold(n_splits=3,shuffle=True,random_state=seed).split(train,y));folder=STUDY/str(seed);folder.mkdir(parents=True,exist_ok=True)
    split_path=folder/'folds.npz';values={'source_id':train.id.to_numpy(),'truth':y}
    for f,(fit,hold) in enumerate(folds):values[f'fit{f}']=fit;values[f'hold{f}']=hold
    if split_path.exists():
        saved=np.load(split_path)
        for key,value in values.items():np.testing.assert_array_equal(saved[key],value)
    else:np.savez_compressed(split_path,**values)
    oof=np.zeros((len(train),3,10));full=[];paths=[]
    for m,parent in enumerate(parents):
        config={**parent,'seed':seed,'id':parent['id']+'-seed'+str(seed)}
        for f,(fit,hold) in enumerate(folds):
            write_json(RESEARCH/'nonlinear_seed_focus_progress.json',{'status':'nonlinear_seed_source_oof','seed':seed,'source_model':parent['model'],'fold':f+1,'completed_source_fits':m*4+f,'source_fits_per_seed':12})
            p,_=fit_source(config,train,y,fit,hold,folder/f'source{m}/fold{f}',sha256(PLAN));oof[hold,m]=p
        current=folder/f'source{m}/full';current.mkdir(parents=True,exist_ok=True);receipt=read_json(current/'fit.json');model_path=current/'model.joblib';pred_path=current/'validation.npz'
        if receipt and receipt.get('status')=='complete':
            if receipt['plan_sha256']!=sha256(PLAN) or receipt['model_sha256']!=sha256(model_path) or receipt['predictions_sha256']!=sha256(pred_path):raise ValueError('Seed full source cache changed')
            saved=np.load(pred_path);np.testing.assert_array_equal(saved['source_id'],val.id);np.testing.assert_array_equal(saved['truth'],truth);p=saved['probabilities']
        else:
            write_json(RESEARCH/'nonlinear_seed_focus_progress.json',{'status':'nonlinear_seed_source_full','seed':seed,'source_model':parent['model'],'completed_source_fits':m*4+3,'source_fits_per_seed':12})
            start=time.perf_counter();bundle=fixed_fold_fit(config,train,y,schema['features']);p=bundle.predict_proba(val);joblib.dump(bundle,model_path,compress=3)
            np.savez_compressed(pred_path,source_id=val.id.to_numpy(),truth=truth,probabilities=p)
            write_json(current/'fit.json',{'status':'complete','plan_sha256':sha256(PLAN),'template_run_id':parent['id'],'seed':seed,'fit_rows':len(train),
                'model_sha256':sha256(model_path),'predictions_sha256':sha256(pred_path),'fit_and_score_seconds':time.perf_counter()-start})
        full.append(p);paths.append(str(model_path));print('Seed source complete',seed,parent['model'],flush=True)
    baseline_id=f'nonlinear_seed_focus-v1-validation-baseline-{seed}';baseline_old=read_json(ARTIFACTS/'runs'/baseline_id/'run.json')
    if baseline_old and baseline_old.get('status')=='complete':
        if baseline_old['plan_sha256']!=sha256(PLAN):raise ValueError('Seed baseline plan changed')
        baseline=load_bundle(baseline_old['model_path']);baseline_record=baseline_old
    else:
        write_json(RESEARCH/'nonlinear_seed_focus_progress.json',{'status':'nonlinear_seed_baseline','seed':seed})
        start=time.perf_counter();baseline=fixed_fold_fit({**template,'seed':seed},train,y,schema['features']);seconds=time.perf_counter()-start
        baseline_record=publish(baseline,baseline_id,'lightgbm',seed,train,val,seconds,{'seed_stability_control':True})
    meta_path=folder/'meta.joblib';receipt=read_json(folder/'meta_fit.json')
    if receipt and receipt.get('status')=='complete':
        if receipt['plan_sha256']!=sha256(PLAN) or receipt['model_sha256']!=sha256(meta_path):raise ValueError('Seed meta estimator changed')
        estimator=joblib.load(meta_path);seconds=receipt['train_seconds']
    else:
        write_json(RESEARCH/'nonlinear_seed_focus_progress.json',{'status':'nonlinear_seed_meta','seed':seed})
        counts=np.bincount(y,minlength=10);weight=(len(y)/(10*counts))**.5;weight=weight[y]/weight[y].mean()
        estimator=make_estimator('lightgbm',seed,{**template.get('params',{}),'n_estimators':template['best_iteration'],'n_jobs':4})
        start=time.perf_counter();estimator.fit(meta_features('raw_scores',baseline.transform(train),oof),y,sample_weight=weight);seconds=time.perf_counter()-start
        joblib.dump(estimator,meta_path,compress=3);write_json(folder/'meta_fit.json',{'status':'complete','plan_sha256':sha256(PLAN),'model_sha256':sha256(meta_path),'train_seconds':seconds})
    model=NonlinearStackBundle(estimator,'raw_scores',paths,[sha256(resolve_record_path(p)) for p in paths],baseline.preprocessor,baseline.selected,schema['features'],baseline_record['model_path'],baseline_record['model_sha256'],1.,metadata={'seed':seed,'evaluation':'validation','plan_sha256':sha256(PLAN)})
    expected=estimator.predict_proba(meta_features('raw_scores',baseline.transform(val),np.stack(full,axis=1)))
    record=publish(model,f'nonlinear_seed_focus-v1-validation-stack-{seed}','nonlinear_oof_stack',seed,train,val,seconds,{'seed_stability_candidate':True},expected)
    return record,baseline_record


def run():
    parents=[read_json(ARTIFACTS/'runs'/i/'run.json') for i in read_json(RESEARCH/'ensemble_development.json')['source_run_ids']]
    template=read_json(ARTIFACTS/'runs'/SOURCES['validation']/'run.json');reused=read_json(ARTIFACTS/'runs'/REUSED_STACK/'run.json')
    plan={'study':'unsw-nonlinear-seed-focus-v1','seeds':[42,2025,2026],'reused_seed42_stack':REUSED_STACK,'reused_seed42_baseline':template['id'],
       'seed42_stack_model_sha256':reused['model_sha256'],'seed42_prediction_sha256':reused['prediction_sha256'],
       'source_template_ids':[r['id'] for r in parents],'source_template_record_sha256':[sha256(ARTIFACTS/'runs'/r['id']/'run.json') for r in parents],
       'configuration':'Freeze selected raw55+three-model logOOF30 nonlinear stack, mix1; same base/meta architecture, training weight powers and fixed tree counts. Change only model and inner-fold seed.',
       'outer_split':'Existing random development split fixed across seeds. Inner StratifiedKFold3 shuffle uses the corresponding training seed.',
       'primary_aggregate':'Equal probability mean of all three seeds, fixed before new seed fits; report each seed and mean/sample standard deviation.',
       'baseline':'Same full55-feature selected LightGBM control at each seed and equal seed mean.',
       'maximum_new_source_fits':24,'maximum_new_baseline_and_meta_fits':4,'maximum_development_recipes':6,'reused_development_records':2,
       'scope':'Random-development stability study only; does not bypass the failed order/group promotion gate or authorize an official-test evaluation.',
       'boosting_hyperparameter_trials_added':0,'official_test_opened_in_this_campaign':False,
       'source_sha256':sha256(Path(__file__)),'helper_sha256':sha256(Path(__file__).parent/'blocked_oof_focus.py'),
       'model_class_sha256':sha256(Path(__file__).parent/'nonlinear_stack_focus.py'),'declared_at':datetime.now(timezone.utc).isoformat()}
    if PLAN.exists():
        old=read_json(PLAN)
        if any(old.get(k)!=v for k,v in plan.items() if k!='declared_at'):raise ValueError('Nonlinear seed stability plan changed')
    else:write_json(PLAN,plan)
    if sha256(resolve_record_path(reused['model_path']))!=reused['model_sha256'] or sha256(resolve_record_path(reused['prediction_path']))!=reused['prediction_sha256']:raise ValueError('Reused seed42 result changed')
    candidates=[reused];baselines=[template]
    for seed in [2025,2026]:
        a,b=new_seed(seed,parents,template);candidates.append(a);baselines.append(b)
    train,val,schema=load_development();published=[]
    for name,records in [('stack',candidates),('baseline',baselines)]:
        model=VotingBundle([load_bundle(r['model_path']) for r in records],schema['features'],metadata={'seed_ensemble':[42,2025,2026],'evaluation':'validation'},engineered=True)
        expected=np.mean([pd.read_parquet(resolve_record_path(r['prediction_path']))[['p_'+c for c in CLASSES]].to_numpy() for r in records],axis=0)
        published.append(publish(model,f'nonlinear_seed_focus-v1-validation-{name}-voting','nonlinear_seed_voting' if name=='stack' else 'baseline_seed_voting',42,train,val,0.,{'seed_ensemble':[42,2025,2026],'source_run_ids':[r['id'] for r in records],'predeclared_primary':name=='stack'},expected))
    first=pd.read_parquet(resolve_record_path(published[0]['prediction_path']));second=pd.read_parquet(resolve_record_path(published[1]['prediction_path']));groups=pd.util.hash_pandas_object(val[schema['features']],index=False).to_numpy()
    scores=[r['metrics']['macro_f1'] for r in candidates];control_scores=[r['metrics']['macro_f1'] for r in baselines]
    result={'status':'complete','total_development_recipes':6,'reused_development_records':2,'plan_sha256':sha256(PLAN),
       'candidate_records':[r['id'] for r in candidates],'baseline_records':[r['id'] for r in baselines],
       'seed_macro_f1':scores,'mean_macro_f1':float(np.mean(scores)),'sample_std_macro_f1':float(np.std(scores,ddof=1)),
       'baseline_seed_macro_f1':control_scores,'baseline_mean_macro_f1':float(np.mean(control_scores)),
       'primary_id':published[0]['id'],'primary_macro_f1':published[0]['metrics']['macro_f1'],'reference_ensemble_id':published[1]['id'],
       'development_paired_intervals':{'iid':paired_bootstrap(first.truth.to_numpy(),first.prediction.to_numpy(),second.prediction.to_numpy(),CLASSES,repeats=2000),
          'feature_group':paired_feature_group_bootstrap(first.truth.to_numpy(),first.prediction.to_numpy(),second.prediction.to_numpy(),groups,CLASSES,repeats=2000)},
       'confidence_scope':'Development-only after configuration selection; same fixed outer split, not independent benchmark confirmation.',
       'official_test_opened_in_this_campaign':False,'eligible_for_official_test':False}
    write_json(RESEARCH/'nonlinear_seed_focus_development.json',result);write_json(RESEARCH/'nonlinear_seed_focus_progress.json',result);return result


if __name__=='__main__':import_module('flowscope.nonlinear_seed_focus').run()
