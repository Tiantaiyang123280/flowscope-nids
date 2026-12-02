"""A fixed grouped-split diagnosis, separate from failed promotion campaigns."""
from datetime import datetime,timezone
from importlib import import_module
from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd
from .confusion_focus import SOURCES
from .data import CLASSES
from .ensembles import fixed_fold_fit
from .io import read_json,write_json,sha256
from .metrics import evaluate
from .modeling import make_estimator
from .nonlinear_stack_focus import NonlinearStackBundle,meta_features
from .standard_oof_bank import bank
from .paths import ARTIFACTS,RESEARCH,resolve_record_path

PLAN=RESEARCH/'nonlinear_group_probe_plan.json'
STUDY=ARTIFACTS/'benchmarks/unsw-nonlinear-group-probe-v1'


def save(model,name,train,val,truth,seconds,expected=None):
    identity='nonlinear_group_probe-v1-group_validation-'+name+'-42';dest=ARTIFACTS/'runs'/identity/'run.json';old=read_json(dest)
    if old and old.get('status')=='complete':
        if old['plan_sha256']!=sha256(PLAN):raise ValueError('Grouped diagnosis plan changed')
        for p,digest in [(old['model_path'],old['model_sha256']),(old['prediction_path'],old['prediction_sha256'])]:
            if sha256(resolve_record_path(p))!=digest:raise ValueError('Grouped diagnosis artifact changed')
        return old
    path=ARTIFACTS/'models'/(identity+'.joblib');joblib.dump(model,path,compress=3);start=time.perf_counter();restored=joblib.load(path);p=restored.predict_proba(val);inference=time.perf_counter()-start
    if expected is not None:
        np.testing.assert_allclose(p,expected,atol=2e-7,rtol=0);np.testing.assert_array_equal(p.argmax(axis=1),expected.argmax(axis=1))
    np.testing.assert_allclose(restored.predict_proba(val.iloc[:131].iloc[::-1]),p[:131][::-1],atol=2e-7,rtol=0)
    pred=pd.DataFrame({'source_id':val.id.to_numpy(),'truth':truth,'prediction':p.argmax(axis=1),'confidence':p.max(axis=1)})
    for c,label in enumerate(CLASSES):pred['p_'+label]=p[:,c]
    prediction=ARTIFACTS/'predictions'/(identity+'.parquet');pred.to_parquet(prediction,index=False)
    r={'id':identity,'model':'nonlinear_oof_stack' if name=='stack' else 'lightgbm','study':'unsw-nonlinear-group-probe-v1','status':'complete','evaluation':'group_validation','seed':42,
       'role_in_study':name,'metrics':evaluate(truth,p,CLASSES),'train_seconds':seconds,'training_cost_scope':'Own baseline or meta fit; twelve source fits in the standard OOF bank separately recorded',
       'inference_seconds':inference,'raw_feature_count':42,'feature_count':55,'meta_feature_count':85 if name=='stack' else None,'engineered':True,'train_rows':len(train),'evaluation_rows':len(val),
       'model_path':str(path),'model_sha256':sha256(path),'model_bytes':path.stat().st_size,'prediction_path':str(prediction),'prediction_sha256':sha256(prediction),'plan_sha256':sha256(PLAN),
       'started_at':datetime.now(timezone.utc).isoformat(),'finished_at':datetime.now(timezone.utc).isoformat(),'official_test_opened_in_this_campaign':False,'sota_status':'not_verified','reproduction':'python scripts/research_tree_guard.py unsw-nonlinear-group-probe'}
    write_json(dest,r);print({'id':identity,'macro_f1':r['metrics']['macro_f1']},flush=True);return r


def run():
    template=read_json(ARTIFACTS/'runs'/SOURCES['validation']/'run.json')
    plan={'study':'unsw-nonlinear-group-probe-v1','fixed_candidate':'Same raw55+logOOF30 nonlinear model confirmed on random seeds42/2025/2026; fixed233-tree meta, weight power.5, seed42.',
      'source_bank_plan_sha256':sha256(RESEARCH/'standard_oof_bank_plan.json'),'template_record_sha256':sha256(ARTIFACTS/'runs'/template['id']/'run.json'),
      'outer_role':'group_validation','inner_source_folds':'Same StratifiedKFold3shuffle42 training-only source protocol as the random model; outer42-feature groups fully isolated.',
      'purpose':'Complete a missing diagnostic measurement: distinguish exact-duplicate dependence from file-order distribution shift. Earlier failed screening gates remain failed; this probe does not override or assert those promotions.',
      'control':'Same selected full55 LightGBM architecture and fixed233 rounds at seed42, refit only this group training partition; distinct from the earlier185-round group reference.',
      'development_recipes':2,'maximum_development_recipes':2,'prospective_probe_signal':'Stack Macro-F1>=new same-track baseline+.002 and both Analysis/Backdoor F1>=that baseline-.005; if true, consider a separately declared three-seed grouped study.',
      'next_official_test_authorized_by_this_plan':False,'boosting_hyperparameter_trials_added':0,'official_test_opened_in_this_campaign':False,
      'source_sha256':sha256(Path(__file__)),'declared_at':datetime.now(timezone.utc).isoformat()}
    if PLAN.exists():
        old=read_json(PLAN)
        if any(old.get(k)!=v for k,v in plan.items() if k!='declared_at'):raise ValueError('Grouped nonlinear probe plan changed')
    else:write_json(PLAN,plan)
    write_json(RESEARCH/'nonlinear_group_probe_progress.json',{'status':'grouped_source_bank_training','outer':'group_validation'})
    train,val,schema,y,truth,oof,full,paths=bank('group_validation');STUDY.mkdir(parents=True,exist_ok=True)
    base_path=STUDY/'baseline.joblib';receipt=read_json(STUDY/'baseline_fit.json')
    if receipt and receipt.get('status')=='complete':
        if receipt['plan_sha256']!=sha256(PLAN) or receipt['model_sha256']!=sha256(base_path):raise ValueError('Grouped baseline changed')
        baseline=joblib.load(base_path);seconds=receipt['train_seconds']
    else:
        write_json(RESEARCH/'nonlinear_group_probe_progress.json',{'status':'grouped_fixed_baseline_training'})
        start=time.perf_counter();baseline=fixed_fold_fit(template,train,y,schema['features']);seconds=time.perf_counter()-start;joblib.dump(baseline,base_path,compress=3)
        write_json(STUDY/'baseline_fit.json',{'status':'complete','plan_sha256':sha256(PLAN),'model_sha256':sha256(base_path),'train_seconds':seconds})
    control=save(baseline,'baseline',train,val,truth,seconds)
    meta_path=STUDY/'meta.joblib';receipt=read_json(STUDY/'meta_fit.json')
    if receipt and receipt.get('status')=='complete':
        if receipt['plan_sha256']!=sha256(PLAN) or receipt['model_sha256']!=sha256(meta_path):raise ValueError('Grouped meta changed')
        estimator=joblib.load(meta_path);seconds=receipt['train_seconds']
    else:
        write_json(RESEARCH/'nonlinear_group_probe_progress.json',{'status':'grouped_fixed_meta_training'})
        counts=np.bincount(y,minlength=10);weight=(len(y)/(10*counts))**.5;weight=weight[y]/weight[y].mean()
        estimator=make_estimator('lightgbm',42,{**template.get('params',{}),'n_estimators':template['best_iteration'],'n_jobs':4})
        start=time.perf_counter();estimator.fit(meta_features('raw_scores',baseline.transform(train),oof),y,sample_weight=weight);seconds=time.perf_counter()-start;joblib.dump(estimator,meta_path,compress=3)
        write_json(STUDY/'meta_fit.json',{'status':'complete','plan_sha256':sha256(PLAN),'model_sha256':sha256(meta_path),'train_seconds':seconds})
    model=NonlinearStackBundle(estimator,'raw_scores',paths,[sha256(resolve_record_path(p)) for p in paths],baseline.preprocessor,baseline.selected,schema['features'],control['model_path'],control['model_sha256'],1.,metadata={'evaluation':'group_validation','plan_sha256':sha256(PLAN)})
    expected=estimator.predict_proba(meta_features('raw_scores',baseline.transform(val),full));candidate=save(model,'stack',train,val,truth,seconds,expected)
    a={c['class']:c['f1'] for c in candidate['metrics']['per_class']};b={c['class']:c['f1'] for c in control['metrics']['per_class']};signal=candidate['metrics']['macro_f1']>=control['metrics']['macro_f1']+.002 and all(a[c]>=b[c]-.005 for c in ['Analysis','Backdoor'])
    result={'status':'complete','total_development_recipes':2,'candidate_id':candidate['id'],'control_id':control['id'],'macro_f1':candidate['metrics']['macro_f1'],'control_macro_f1':control['metrics']['macro_f1'],
      'group_probe_signal':signal,'plan_sha256':sha256(PLAN),'official_test_opened_in_this_campaign':False,'eligible_for_official_test':False}
    write_json(RESEARCH/'nonlinear_group_probe_development.json',result);write_json(RESEARCH/'nonlinear_group_probe_progress.json',result);return result


if __name__=='__main__':import_module('flowscope.nonlinear_group_probe').run()
