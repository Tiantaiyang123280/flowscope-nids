"""Confirm fixed nonlinear fusion with the same inner OOF protocol in all splits."""
from datetime import datetime,timezone
from importlib import import_module
from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd

from .confusion_focus import SOURCES
from .data import CLASSES
from .io import read_json,write_json,sha256
from .metrics import evaluate
from .modeling import load_bundle,make_estimator
from .nonlinear_stack_focus import NonlinearStackBundle,meta_features
from .paths import ARTIFACTS,RESEARCH,resolve_record_path
from .standard_oof_bank import bank,establish

PLAN=RESEARCH/'nonlinear_stack_v2_focus_plan.json'
STUDY=ARTIFACTS/'benchmarks/unsw-nonlinear-stack-v2-focus'
RANDOM_IDS={.5:'nonlinear_stack_focus-v1-validation-raw_scores-m0.5-42',1.:'nonlinear_stack_focus-v1-validation-raw_scores-m1.0-42'}


def stage(role,mixes,template):
    train,val,schema,y,truth,oof,full,paths=bank(role)
    reference=read_json(ARTIFACTS/'runs'/SOURCES[role]/'run.json');base=load_bundle(reference['model_path'])
    raw_train=base.transform(train);raw_val=base.transform(val)
    x=meta_features('raw_scores',raw_train,oof);digests=[sha256(resolve_record_path(p)) for p in paths]
    folder=STUDY/role;folder.mkdir(parents=True,exist_ok=True);meta_path=folder/'meta.joblib';fit=read_json(folder/'fit.json')
    if fit and fit.get('status')=='complete':
        if fit['plan_sha256']!=sha256(PLAN) or fit['model_sha256']!=sha256(meta_path):raise ValueError('Uniform nonlinear meta cache changed')
        estimator=joblib.load(meta_path)
    else:
        write_json(RESEARCH/'nonlinear_stack_v2_focus_progress.json',{'status':'uniform_oof_meta_training','outer':role,'meta_features':x.shape[1]})
        counts=np.bincount(y,minlength=10);weight=(len(y)/(10*counts))**template['weight_power'];weight=weight[y]/weight[y].mean()
        estimator=make_estimator('lightgbm',42,{**template.get('params',{}),'n_estimators':template['best_iteration'],'n_jobs':4})
        start=time.perf_counter();estimator.fit(x,y,sample_weight=weight);joblib.dump(estimator,meta_path,compress=3)
        fit={'status':'complete','plan_sha256':sha256(PLAN),'model_sha256':sha256(meta_path),'train_seconds':time.perf_counter()-start,
            'meta_features':x.shape[1],'inner_oof':'StratifiedKFold3shuffle42','rows':len(y)};write_json(folder/'fit.json',fit)
    candidate=estimator.predict_proba(meta_features('raw_scores',raw_val,full))
    saved=pd.read_parquet(resolve_record_path(reference['prediction_path']));np.testing.assert_array_equal(saved.source_id,val.id);np.testing.assert_array_equal(saved.truth,truth)
    reference_p=saved[['p_'+c for c in CLASSES]].to_numpy();rows=[]
    for mix in mixes:
        run_id=f'nonlinear_stack_v2_focus-v1-{role}-m{mix}-42';destination=ARTIFACTS/'runs'/run_id/'run.json';old=read_json(destination)
        if old and old.get('status')=='complete':
            if old['plan_sha256']!=sha256(PLAN):raise ValueError('Uniform nonlinear recipe plan changed')
            for p,checksum in [(old['model_path'],old['model_sha256']),(old['prediction_path'],old['prediction_sha256'])]:
                if sha256(resolve_record_path(p))!=checksum:raise ValueError('Uniform nonlinear artifact changed')
            rows.append(old);continue
        model=NonlinearStackBundle(estimator,'raw_scores',paths,digests,base.preprocessor,base.selected,schema['features'],
            reference['model_path'],sha256(resolve_record_path(reference['model_path'])),mix,
            metadata={'evaluation':role,'plan_sha256':sha256(PLAN),'uniform_inner_oof':True})
        model_path=ARTIFACTS/'models'/(run_id+'.joblib');joblib.dump(model,model_path,compress=3)
        expected=(1-mix)*reference_p+mix*candidate;start=time.perf_counter();restored=joblib.load(model_path);actual=restored.predict_proba(val);seconds=time.perf_counter()-start
        np.testing.assert_allclose(actual,expected,atol=2e-7,rtol=0);np.testing.assert_array_equal(actual.argmax(axis=1),expected.argmax(axis=1))
        np.testing.assert_allclose(restored.predict_proba(val.iloc[:131].iloc[::-1]),actual[:131][::-1],atol=2e-7,rtol=0)
        pred=pd.DataFrame({'source_id':val.id.to_numpy(),'truth':truth,'prediction':actual.argmax(axis=1),'confidence':actual.max(axis=1)})
        for c,name in enumerate(CLASSES):pred['p_'+name]=actual[:,c]
        prediction_path=ARTIFACTS/'predictions'/(run_id+'.parquet');pred.to_parquet(prediction_path,index=False)
        r={'id':run_id,'model':'nonlinear_oof_stack_v2','study':'unsw-nonlinear-stack-v2-focus','status':'complete','evaluation':role,'seed':42,
            'representation':'raw_scores','mix':mix,'uniform_inner_oof':True,'metrics':evaluate(truth,actual,CLASSES),'train_seconds':fit['train_seconds'],
            'training_cost_scope':'Meta fit only; source folds/full fits in uniform OOF bank','inference_seconds':seconds,
            'model_path':str(model_path),'model_sha256':sha256(model_path),'model_bytes':model_path.stat().st_size,
            'prediction_path':str(prediction_path),'prediction_sha256':sha256(prediction_path),'plan_sha256':sha256(PLAN),
            'raw_feature_count':42,'feature_count':55,'meta_feature_count':x.shape[1],'engineered':True,
            'source_run_ids':[reference['id']],'train_rows':len(train),'evaluation_rows':len(val),'official_test_opened_in_this_campaign':False,
            'sota_status':'not_verified','started_at':datetime.now(timezone.utc).isoformat(),'finished_at':datetime.now(timezone.utc).isoformat(),
            'reproduction':'python scripts/research_tree_guard.py unsw-nonlinear-v2'}
        write_json(destination,r);rows.append(r);print({'id':run_id,'macro_f1':r['metrics']['macro_f1']},flush=True)
    return rows


def run():
    start=time.perf_counter();establish()
    template=read_json(ARTIFACTS/'runs'/SOURCES['validation']/'run.json')
    random_records={mix:read_json(ARTIFACTS/'runs'/i/'run.json') for mix,i in RANDOM_IDS.items()}
    plan={'study':'unsw-nonlinear-stack-v2-focus','selection_before_new_order_evaluation':RANDOM_IDS,
        'random_model_sha256':{str(k):v['model_sha256'] for k,v in random_records.items()},
        'random_prediction_sha256':{str(k):v['prediction_sha256'] for k,v in random_records.items()},
        'uniform_source_bank_plan_sha256':sha256(RESEARCH/'standard_oof_bank_plan.json'),
        'representation':'raw55 plus three-model log-probability OOF30','mixes':[.5,1.],
        'meta_parameters':'Exactly v1 selected template; only source inner OOF split is standardized',
        'order_gate':'>.5678788218057896 and both Analysis/Backdoor F1>=fixed order LightGBM control',
        'random_gate':'>=.6806223676856077 and both rare F1>=registered retrieval reference; existing measurements reused, no repeat validation',
        'group_gate':'>=.652484154584042 and both rare F1>=fixed group control-.005',
        'maximum_development_recipes':3,'random_reused_records':2,
        'next_step':'Freeze one mixture after order screen, fit grouped outer confirmation, then separate three-seed study before any new official test',
        'boosting_hyperparameter_trials_added':0,'official_test_opened_in_this_campaign':False,'first_official_test_previously_opened':True,
        'source_sha256':sha256(Path(__file__)),'model_class_sha256':sha256(Path(__file__).parent/'nonlinear_stack_focus.py'),
        'campaign_seconds_limit':3600,'process_tree_rss_gib_limit':20,'declared_at':datetime.now(timezone.utc).isoformat()}
    if PLAN.exists():
        old=read_json(PLAN)
        if any(old.get(k)!=v for k,v in plan.items() if k!='declared_at'):raise ValueError('Uniform nonlinear confirmation plan changed')
    else:write_json(PLAN,plan)
    rows=stage('order_validation',[.5,1.],template);order_control=read_json(ARTIFACTS/'runs'/SOURCES['order_validation']/'run.json')
    random_control=read_json(ARTIFACTS/'runs/retrieval_fusion-42-5840236/run.json')
    previous_order={c['class']:c['f1'] for c in order_control['metrics']['per_class']};previous_random={c['class']:c['f1'] for c in random_control['metrics']['per_class']}
    eligible=[]
    for r in rows:
        random=random_records[r['mix']];new_order={c['class']:c['f1'] for c in r['metrics']['per_class']};new_random={c['class']:c['f1'] for c in random['metrics']['per_class']}
        if (r['metrics']['macro_f1']>.5678788218057896 and random['metrics']['macro_f1']>=.6806223676856077
            and all(new_order[c]>=previous_order[c] and new_random[c]>=previous_random[c] for c in ['Analysis','Backdoor'])):eligible.append(r)
    result={'status':'complete','order_screening_passed':bool(eligible),'best_order_macro_f1':max(r['metrics']['macro_f1'] for r in rows),
        'plan_sha256':sha256(PLAN),'total_development_recipes':len(rows),'eligible_for_seed_confirmation':False,
        'official_test_opened_in_this_campaign':False}
    if eligible:
        chosen=max(eligible,key=lambda r:r['metrics']['macro_f1']);selection={'mix':chosen['mix'],'order_id':chosen['id'],'random_reused_id':RANDOM_IDS[chosen['mix']],'plan_sha256':sha256(PLAN)}
        path=STUDY/'selection.json'
        if path.exists():
            if read_json(path)!=selection:raise ValueError('Uniform nonlinear mixture selection changed')
        else:write_json(path,selection)
        group=stage('group_validation',[chosen['mix']],template)[0]
        previous=read_json(ARTIFACTS/'runs'/SOURCES['group_validation']/'run.json')
        old_f1={c['class']:c['f1'] for c in previous['metrics']['per_class']};new_f1={c['class']:c['f1'] for c in group['metrics']['per_class']}
        good=group['metrics']['macro_f1']>=.652484154584042 and all(new_f1[c]>=old_f1[c]-.005 for c in ['Analysis','Backdoor'])
        result.update(selection=selection,group_id=group['id'],group_macro_f1=group['metrics']['macro_f1'],
            random_macro_f1=random_records[chosen['mix']]['metrics']['macro_f1'],eligible_for_seed_confirmation=good,total_development_recipes=3)
    result['elapsed_seconds']=time.perf_counter()-start
    write_json(RESEARCH/'nonlinear_stack_v2_focus_development.json',result);write_json(RESEARCH/'nonlinear_stack_v2_focus_progress.json',result)
    return result


if __name__=='__main__':import_module('flowscope.nonlinear_stack_v2_focus').run()
