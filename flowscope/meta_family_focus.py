"""Fixed source-tuned architectures as OOF nonlinear meta learners, order first."""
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
from .standard_oof_bank import bank
from .paths import ARTIFACTS,RESEARCH,resolve_record_path

PLAN=RESEARCH/'meta_family_focus_plan.json'
STUDY=ARTIFACTS/'benchmarks/unsw-meta-family-focus-v1'


def stage(role,recipes,templates):
    train,val,schema,y,truth,oof,full,paths=bank(role);reference=read_json(ARTIFACTS/'runs'/SOURCES[role]/'run.json');base=load_bundle(reference['model_path'])
    x=meta_features('raw_scores',base.transform(train),oof);xx=meta_features('raw_scores',base.transform(val),full)
    counts=np.bincount(y,minlength=10);weight=(len(y)/(10*counts))**.5;weight=weight[y]/weight[y].mean()
    saved=pd.read_parquet(resolve_record_path(reference['prediction_path']));np.testing.assert_array_equal(saved.source_id,val.id);np.testing.assert_array_equal(saved.truth,truth);rp=saved[['p_'+c for c in CLASSES]].to_numpy();rows=[]
    for family,mixes in recipes:
        folder=STUDY/role/family;folder.mkdir(parents=True,exist_ok=True);meta_path=folder/'meta.joblib';receipt=read_json(folder/'fit.json')
        if receipt and receipt.get('status')=='complete':
            if receipt['plan_sha256']!=sha256(PLAN) or receipt['model_sha256']!=sha256(meta_path):raise ValueError('Cross-family meta cache changed')
            estimator=joblib.load(meta_path);seconds=receipt['train_seconds']
        else:
            write_json(RESEARCH/'meta_family_focus_progress.json',{'status':'cross_family_meta_training','outer':role,'family':family,'features':85})
            template=templates[family];params=dict(template.get('params') or {})
            if family=='catboost':params['thread_count']=4
            else:params['n_jobs']=4
            if template.get('best_iteration'):params['iterations' if family=='catboost' else 'n_estimators']=template['best_iteration']
            estimator=make_estimator(family,42,params);start=time.perf_counter();estimator.fit(x,y,sample_weight=weight);seconds=time.perf_counter()-start
            joblib.dump(estimator,meta_path,compress=3);write_json(folder/'fit.json',{'status':'complete','plan_sha256':sha256(PLAN),'model_sha256':sha256(meta_path),'train_seconds':seconds,'template_run_id':template['id'],'params':params})
        np.testing.assert_array_equal(np.asarray(estimator.classes_).astype(int),np.arange(10));q=estimator.predict_proba(xx)
        for mix in mixes:
            run_id=f'meta_family_focus-v1-{role}-{family}-m{mix}-42';dest=ARTIFACTS/'runs'/run_id/'run.json';old=read_json(dest)
            if old and old.get('status')=='complete':
                if old['plan_sha256']!=sha256(PLAN):raise ValueError('Cross-family recipe plan changed')
                for p,digest in [(old['model_path'],old['model_sha256']),(old['prediction_path'],old['prediction_sha256'])]:
                    if sha256(resolve_record_path(p))!=digest:raise ValueError('Cross-family recipe artifact changed')
                rows.append(old);continue
            model=NonlinearStackBundle(estimator,'raw_scores',paths,[sha256(resolve_record_path(p)) for p in paths],base.preprocessor,base.selected,schema['features'],reference['model_path'],sha256(resolve_record_path(reference['model_path'])),mix,metadata={'evaluation':role,'meta_family':family,'plan_sha256':sha256(PLAN)})
            model_path=ARTIFACTS/'models'/(run_id+'.joblib');joblib.dump(model,model_path,compress=3);expected=(1-mix)*rp+mix*q
            start=time.perf_counter();actual=joblib.load(model_path).predict_proba(val);inference=time.perf_counter()-start
            np.testing.assert_allclose(actual,expected,atol=2e-7,rtol=0);np.testing.assert_array_equal(actual.argmax(axis=1),expected.argmax(axis=1));np.testing.assert_allclose(model.predict_proba(val.iloc[:131].iloc[::-1]),actual[:131][::-1],atol=2e-7,rtol=0)
            pred=pd.DataFrame({'source_id':val.id.to_numpy(),'truth':truth,'prediction':actual.argmax(axis=1),'confidence':actual.max(axis=1)})
            for c,name in enumerate(CLASSES):pred['p_'+name]=actual[:,c]
            path=ARTIFACTS/'predictions'/(run_id+'.parquet');pred.to_parquet(path,index=False)
            r={'id':run_id,'model':'nonlinear_oof_stack','study':'unsw-meta-family-focus-v1','status':'complete','evaluation':role,'seed':42,'meta_family':family,'mix':mix,
               'metrics':evaluate(truth,actual,CLASSES),'train_seconds':seconds,'training_cost_scope':'Shared meta estimator per family; source-bank fit costs separate','inference_seconds':inference,
               'raw_feature_count':42,'feature_count':55,'meta_feature_count':85,'engineered':True,'train_rows':len(train),'evaluation_rows':len(val),
               'model_path':str(model_path),'model_sha256':sha256(model_path),'model_bytes':model_path.stat().st_size,'prediction_path':str(path),'prediction_sha256':sha256(path),'plan_sha256':sha256(PLAN),
               'started_at':datetime.now(timezone.utc).isoformat(),'finished_at':datetime.now(timezone.utc).isoformat(),'official_test_opened_in_this_campaign':False,'sota_status':'not_verified','reproduction':'python scripts/research_tree_guard.py unsw-meta-family'}
            write_json(dest,r);rows.append(r);print({'id':run_id,'macro_f1':r['metrics']['macro_f1']},flush=True)
    return rows


def run():
    families=['random_forest','extra_trees','catboost','xgboost']
    if PLAN.exists():
        plan=read_json(PLAN)
        if plan['source_sha256']!=sha256(Path(__file__)):raise ValueError('Cross-family study source changed')
        templates={family:read_json(ARTIFACTS/'runs'/identity/'run.json') for family,identity in plan['source_template_ids'].items()}
    else:
        rows=[read_json(p) for p in (ARTIFACTS/'runs').glob('*/run.json')]
        templates={family:max((r for r in rows if r.get('status')=='complete' and r.get('evaluation')=='validation' and r.get('model')==family and r.get('seed')==42 and not r.get('study')),key=lambda r:r['metrics']['macro_f1']) for family in families}
        plan={'study':'unsw-meta-family-focus-v1','families':families,'source_template_ids':{family:r['id'] for family,r in templates.items()},
          'source_template_record_sha256':{family:sha256(ARTIFACTS/'runs'/r['id']/'run.json') for family,r in templates.items()},
          'architecture_policy':'Reuse each selected random-development source architecture and fixed best iteration without any new tuning; input becomes raw55+uniform-OOF30, weight power .5, seed42,four threads.',
          'mixes':[.5,1.],'screening_recipes':8,'maximum_development_recipes':10,
          'order_gate':'>=.5698788218057896 and rare F1>=fixed order control-.005; freeze highest passing family/mix before random/group',
          'random_gate':'>=.6738266717224057 and rare F1>=fixed random control-.005','group_gate':'>=.6491016071673437 and rare F1>=fixed group control-.005',
          'scientific_target':'Worst-track generalization improvement with random/group noninferiority; separate from the random-score seed-stability study.',
          'boosting_hyperparameter_trials_added':0,'official_test_opened_in_this_campaign':False,'source_bank_plan_sha256':sha256(RESEARCH/'standard_oof_bank_plan.json'),
          'source_sha256':sha256(Path(__file__)),'declared_at':datetime.now(timezone.utc).isoformat()};write_json(PLAN,plan)
    for family,r in templates.items():
        if sha256(ARTIFACTS/'runs'/r['id']/'run.json')!=plan['source_template_record_sha256'][family]:raise ValueError('Meta-family architecture template changed')
    rows=stage('order_validation',[(family,[.5,1.]) for family in families],templates);reference=read_json(ARTIFACTS/'runs'/SOURCES['order_validation']/'run.json');refs={c['class']:c['f1'] for c in reference['metrics']['per_class']}
    eligible=[r for r in rows if r['metrics']['macro_f1']>=.5698788218057896 and all(next(c['f1'] for c in r['metrics']['per_class'] if c['class']==label)>=refs[label]-.005 for label in ['Analysis','Backdoor'])]
    result={'status':'complete','order_screening_passed':bool(eligible),'best_order_macro_f1':max(r['metrics']['macro_f1'] for r in rows),'eligible_for_seed_confirmation':False,'plan_sha256':sha256(PLAN),'official_test_opened_in_this_campaign':False}
    if eligible:
        chosen=max(eligible,key=lambda r:r['metrics']['macro_f1']);selection={'family':chosen['meta_family'],'mix':chosen['mix'],'order_id':chosen['id'],'plan_sha256':sha256(PLAN)};path=STUDY/'selection.json'
        if path.exists():
            if read_json(path)!=selection:raise ValueError('Cross-family selection changed')
        else:write_json(path,selection)
        for role,threshold in [('validation',.6738266717224057),('group_validation',.6491016071673437)]:
            r=stage(role,[(chosen['meta_family'],[chosen['mix']])],templates)[0];rows.append(r);ref=read_json(ARTIFACTS/'runs'/SOURCES[role]/'run.json');refs={c['class']:c['f1'] for c in ref['metrics']['per_class']}
            good=r['metrics']['macro_f1']>=threshold and all(next(c['f1'] for c in r['metrics']['per_class'] if c['class']==label)>=refs[label]-.005 for label in ['Analysis','Backdoor'])
            if not good:break
            if role=='group_validation':result['eligible_for_seed_confirmation']=True
        result['selection']=selection
    result['total_development_recipes']=len(rows);write_json(RESEARCH/'meta_family_focus_development.json',result);write_json(RESEARCH/'meta_family_focus_progress.json',result);return result


if __name__=='__main__':import_module('flowscope.meta_family_focus').run()
